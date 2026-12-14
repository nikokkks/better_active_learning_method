#!/usr/bin/env python3
"""Right-Tail Extreme-Loss Detection Benchmark (Top-25, Top-50, Top-100, Top-200, Top-500).

Evaluates specialized upper-tail ranking losses, quantile/expectile/entropic-risk targets,
and diverse model families on the EXACT SAME champion feature set (`ABCGFH+sharpD`, 382 feats):

  Group 1 — TabM + PLR (Full-Fit, 8 seeds x K=32 + SWA) across 7 training objectives:
    1. TabM_Base_SpearmanPearson  (reference global Spearman + Pearson + Huber)
    2. TabM_ListNetTail           (exponential softmax cross-entropy ListNet, T in {0.65, 1.1})
    3. TabM_LambdaNDCG_Pow3       (direct LambdaNDCG gain=y^3 + Top-25% ListMLE)
    4. TabM_Expectile_Q92         (asymmetric expectile tau=0.92 + quantile q90 + y^2-weighted MSE)
    5. TabM_MultiThresh_TailBCE   (4-head P(Y > q75/q85/q92/q96) Focal BCE + tail pairwise ranking)
    6. TabM_EntropicExp_Target    (direct entropic risk exp(0.42 * min(y, 10)) regression + rank)
    7. TabM_TailHybrid_All        (ListNetTail + LambdaNDCG(y^2.5) + Expectile(0.90) + TailBCE)

  Group 2 — TabPFN v3.5 (Full-Fit) across 7 right-tail modes:
    8.  TabPFN_Mean               (baseline E[Y|X])
    9.  TabPFN_Q90 / TabPFN_Q95   (native upper quantiles of TabPFN full predictive posterior)
    10. TabPFN_CVaR90             (Expected Shortfall: mean of upper quantiles q85..q98)
    11. TabPFN_UCB_MeanPlusStd    (mean + 1.5 * std upper confidence bound)
    12. TabPFN_Pow25_Target       (TabPFNRegressor on y^2.5 -> E[Y^2.5 | X])
    13. TabPFN_ExpTarget          (TabPFNRegressor on exp(0.40 * min(y, 10)) -> entropic risk)
    14. TabPFN_TailClassifier     (TabPFNClassifier ensemble on P(Y>q80), P(Y>q90), P(Y>q95))

  Group 3 — Other Model Families (LightGBM, Laplacian KRR, ResNet-PLR, ExtraTrees, HistGBT):
    15. LGBM_LambdaRank_Tail      (LGBMRanker lambdarank, truncation=60, exp relevance gain)
    16. LGBM_Quantile90           (LGBMRegressor quantile alpha=0.90)
    17. LGBM_Pow25_Reg            (LGBMRegressor on y^2.5)
    18. LGBM_TailClassifier       (LGBMClassifier on P(Y>q80/q90/q95))
    19. LapKRR_Pow25 & LapKRR_Exp (Laplacian Kernel Ridge on y^2.5 and exp(0.40*y))
    20. ResNet_PLR_ListNetTail    (PyTorch ResNet+PLR with ListNetTail + LambdaNDCG)
    21. ExtraTrees_Pow25          (ExtraTreesRegressor on y^2.5)
    22. HistGBT_Quantile90        (HistGradientBoostingRegressor quantile=0.90)

  Group 4 — Right-Tail Ensembles (Standardized Mean, LogSumExp beta=2.0, Power-Rank Fusion).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial.distance import cdist
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.preprocessing import RobustScaler, StandardScaler

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from literature_features_v3 import _select_cols  # noqa: E402
from plot_pred_vs_true_loss import (  # noqa: E402
    _kendalltau,
    _ndcg_at_frac,
    _pearsonr,
    _spearmanr,
)
from run_feature_research_ablation import load_all_feature_families  # noqa: E402
from train_loss_predictor_tabm import (  # noqa: E402
    PLREmbeddings,
    SpearmanBoostLoss,
    TabMPLRModel,
    _fit_transform_fold,
    _predict_in_batches,
)
from train_loss_predictor_tabpfn import (  # noqa: E402
    _build_tabpfn_regressor,
    _sanitize_matrix,
)

TOP_KS = (25, 50, 100, 200, 500)

SHARP_D_NAMES = [
    "lit_ash_top10_p4",
    "lit_ash_top10_p5",
    "lit_react_excess_hs",
    "lit_hoyer_sparsity_hs",
    "lit_hoyer_sparsity_p5",
    "lit_emb_hs_l2_norm",
    "lit_emb_hs_over_p5_norm",
    "lit_emb_p4_l2_norm",
    "lit_vim_ratio_hs",
    "lit_vim_res_p5",
    "lit_hs_obj_bank_d1",
    "lit_rmd_hs",
    "lit_lid_p5",
]


# ---------------------------------------------------------------------------
# Comprehensive Right-Tail Evaluation Metrics
# ---------------------------------------------------------------------------


def ndcg_at_k_pow(y_true: np.ndarray, y_pred: np.ndarray, k: int, power: float = 2.0) -> float:
    n = y_true.size
    kk = min(max(1, int(k)), n)
    gains_all = np.maximum(y_true, 0.0) ** power
    disc = 1.0 / np.log2(np.arange(2, kk + 2, dtype=np.float64))
    ord_p = np.argsort(-y_pred)[:kk]
    ord_t = np.argsort(-y_true)[:kk]
    dcg = float(np.sum(gains_all[ord_p] * disc))
    idcg = float(np.sum(gains_all[ord_t] * disc))
    return dcg / max(idcg, 1e-12)


def compute_tail_metrics(yt: np.ndarray, yp: np.ndarray) -> dict[str, float]:
    yt = np.asarray(yt, dtype=np.float64)
    yp = np.asarray(yp, dtype=np.float64)
    n = yt.size
    ord_p = np.argsort(-yp)
    ord_t = np.argsort(-yt)
    thr5 = float(np.quantile(yt, 0.95))
    thr10 = float(np.quantile(yt, 0.90))
    mean_all = float(np.mean(yt))

    res: dict[str, float] = {
        "spearman": _spearmanr(yt, yp),
        "pearson": _pearsonr(yt, yp),
        "kendall": _kendalltau(yt, yp),
        "ndcg20": _ndcg_at_frac(yt, yp, 0.20),
        "ndcg_at_50_pow2": ndcg_at_k_pow(yt, yp, 50, power=2.0),
        "ndcg_at_100_pow2": ndcg_at_k_pow(yt, yp, 100, power=2.0),
        "ndcg_at_500_pow2": ndcg_at_k_pow(yt, yp, 500, power=2.0),
    }

    caps = []
    for k in TOP_KS:
        kk = min(k, n)
        ml = float(np.mean(yt[ord_p[:kk]]))
        orc = float(np.mean(yt[ord_t[:kk]]))
        cap = ml / max(orc, 1e-12)
        caps.append(cap)
        res[f"top{k}_mean"] = ml
        res[f"top{k}_cap"] = cap
        res[f"top{k}_lift"] = ml / max(mean_all, 1e-12)
        res[f"top{k}_in_t5"] = float(np.mean(yt[ord_p[:kk]] >= thr5))
        res[f"top{k}_in_t10"] = float(np.mean(yt[ord_p[:kk]] >= thr10))

    res["macro_tail_cap"] = float(np.mean(caps))
    # Weighted tail score emphasizing the sharpest right-end (Top-25..Top-500)
    res["weighted_tail_cap"] = float(
        0.20 * res["top25_cap"]
        + 0.25 * res["top50_cap"]
        + 0.25 * res["top100_cap"]
        + 0.15 * res["top200_cap"]
        + 0.15 * res["top500_cap"]
    )
    return res


# ---------------------------------------------------------------------------
# Specialized Differentiable Right-Tail Losses for PyTorch TabM / ResNet
# ---------------------------------------------------------------------------


def _listnet_tail_loss_1d(pred: torch.Tensor, target: torch.Tensor, temps: tuple[float, ...] = (0.65, 1.10)) -> torch.Tensor:
    """Exponentially weighted ListNet Softmax Cross-Entropy (Cao'07 / Bruch'19) focused on extreme right tail."""
    # Clip target at 12.0 to prevent single-point NaN overflow while preserving massive tail contrast
    y_c = torch.clamp(target, min=0.0, max=12.0)
    # Normalize prediction scale mildly via LayerNorm-like z-score so temperature is well-conditioned
    p_std = pred.std(unbiased=False).clamp_min(1e-4)
    s = (pred - pred.mean()) / p_std * 2.5
    log_q = F.log_softmax(s, dim=0)
    total = pred.new_tensor(0.0)
    for t in temps:
        p_star = F.softmax(y_c / float(t), dim=0)
        # KL(p_star || q) = sum p_star * (log p_star - log q)
        total = total + torch.sum(p_star * (torch.log(p_star.clamp_min(1e-8)) - log_q))
    return total / float(len(temps))


def _top_k_listmle_loss_1d(pred: torch.Tensor, target: torch.Tensor, top_frac: float = 0.25, gain_pow: float = 2.0) -> torch.Tensor:
    """Gain-weighted Top-K ListMLE (Xia et al., ICML 2008) strictly ordering the highest-loss tail."""
    n = target.shape[0]
    k = max(4, int(round(top_frac * n)))
    order = torch.argsort(target, descending=True)
    s_ord = pred[order]
    # Scale scores for numerical stability
    s_ord = (s_ord - s_ord.mean()) / s_ord.std(unbiased=False).clamp_min(1e-4) * 2.0
    g_ord = torch.pow(target[order].clamp_min(0.1), gain_pow)
    # Reverse logcumsumexp computes log sum_{j >= i} exp(s_j) for every i in O(N)
    lse_suffix = torch.flip(torch.logcumsumexp(torch.flip(s_ord, dims=[0]), dim=0), dims=[0])
    nll = lse_suffix[:k] - s_ord[:k]
    w = g_ord[:k] / g_ord[:k].sum().clamp_min(1e-6)
    return torch.sum(w * nll)


def _lambda_ndcg_pow_loss_1d(pred: torch.Tensor, target: torch.Tensor, power: float = 3.0) -> torch.Tensor:
    """Direct LambdaNDCG with super-linear cubic gain g(y) = y^power (Burges'10 / Wang'18)."""
    y_pos = target.clamp_min(0.0)
    gains = torch.pow(y_pos, power)
    n = target.shape[0]
    if n < 4:
        return pred.new_tensor(0.0)

    # Ideal DCG under true sorting
    g_sorted, _ = torch.sort(gains, descending=True)
    ranks = torch.arange(1, n + 1, device=pred.device, dtype=pred.dtype)
    disc = 1.0 / torch.log2(ranks + 1.0)
    idcg = torch.sum(g_sorted * disc).clamp_min(1e-6)

    # Approximate current ranks via detached argsort of pred (exact LambdaRank formulation)
    with torch.no_grad():
        order = torch.argsort(pred, descending=True)
        inv_rank = torch.empty_like(order)
        inv_rank[order] = torch.arange(1, n + 1, device=pred.device)
        d_cur = 1.0 / torch.log2(inv_rank.to(pred.dtype) + 1.0)
        delta_ndcg = torch.abs(gains[:, None] - gains[None, :]) * torch.abs(d_cur[:, None] - d_cur[None, :]) / idcg

    mask = (target[:, None] > target[None, :]).to(pred.dtype)
    diff = pred[:, None] - pred[None, :]
    pair_loss = F.softplus(-diff / 0.5)
    return torch.sum(mask * delta_ndcg * pair_loss) / torch.sum(mask * delta_ndcg).clamp_min(1e-6)


def _gamma_tweedie_loss_1d(pred: torch.Tensor, target: torch.Tensor, p: float = 1.5) -> torch.Tensor:
    """Proper Tweedie/Gamma deviance (p in (1, 2]): exact conditional-mean proper scoring rule for right-skewed positive loss."""
    mu = F.softplus(pred).clamp_min(0.15)
    y = target.clamp_min(0.05)
    if abs(p - 2.0) < 1e-4:
        # Exact Gamma deviance: y / mu + log(mu)
        return torch.mean(y / mu + torch.log(mu))
    term1 = -y * torch.pow(mu, 1.0 - p) / (1.0 - p)
    term2 = torch.pow(mu, 2.0 - p) / (2.0 - p)
    return torch.mean(term1 + term2)


def _expectile_pinball_loss_1d(
    pred: torch.Tensor,
    target: torch.Tensor,
    tau_exp: float = 0.92,
    tau_pin: float = 0.90,
) -> torch.Tensor:
    """Asymmetric Expectile + Pinball Quantile loss targeting upper conditional tail."""
    err = target - pred
    w_exp = torch.where(err >= 0.0, pred.new_tensor(tau_exp), pred.new_tensor(1.0 - tau_exp))
    loss_exp = torch.mean(w_exp * (err * err))
    loss_pin = torch.mean(torch.maximum(tau_pin * err, (tau_pin - 1.0) * err))
    # Plus super-linear tail-weighted squared error
    w_y = torch.pow((target.clamp_min(0.1) / target.mean().clamp_min(0.5)), 2.0).clamp_max(15.0)
    loss_wmse = torch.mean(w_y * (err * err)) / torch.mean(w_y).clamp_min(1e-4)
    return 0.45 * loss_exp + 0.30 * loss_pin + 0.25 * loss_wmse


class MultiHeadTabMPLR(nn.Module):
    """TabM + PLR outputting [B, K, M] for multi-threshold tail exceedance probabilities."""

    def __init__(self, n_features: int, n_outputs: int = 4, k: int = 32, d_block: int = 256, n_blocks: int = 3, dropout: float = 0.30, input_dropout: float = 0.20) -> None:
        super().__init__()
        self.k = k
        self.n_outputs = n_outputs
        self.plr = PLREmbeddings(n_features=n_features, n_frequencies=16, d_embedding=8, frequency_init_scale=0.1, lite=True)
        d_in = n_features * 8
        self.in_drop = nn.Dropout(input_dropout)
        self.r_in = nn.Parameter(torch.ones(k, d_in))
        nn.init.normal_(self.r_in, mean=1.0, std=0.1)
        self.proj = nn.Linear(d_in, d_block)
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(d_block),
                    nn.SiLU(),
                    nn.Dropout(dropout),
                    nn.Linear(d_block, d_block),
                )
                for _ in range(n_blocks)
            ]
        )
        self.head_norm = nn.LayerNorm(d_block)
        self.head_w = nn.Parameter(torch.empty(k, d_block, n_outputs))
        self.head_b = nn.Parameter(torch.zeros(k, n_outputs))
        nn.init.normal_(self.head_w, std=1.0 / math.sqrt(d_block))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e = self.in_drop(self.plr(x).flatten(1))  # [B, d_in]
        h = e.unsqueeze(1) * self.r_in.unsqueeze(0)  # [B, K, d_in]
        h = self.proj(h)
        for blk in self.blocks:
            h = h + blk(h)
        h = self.head_norm(h)
        return torch.einsum("bkd,kdm->bkm", h, self.head_w) + self.head_b.unsqueeze(0)


class TabularResNetPLR(nn.Module):
    """Non-TabM PyTorch Tabular ResNet + PLR baseline (Gorishniy et al., NeurIPS 2021/2022)."""

    def __init__(self, n_features: int, d_block: int = 384, n_blocks: int = 4, dropout: float = 0.30, input_dropout: float = 0.20) -> None:
        super().__init__()
        self.plr = PLREmbeddings(n_features=n_features, n_frequencies=16, d_embedding=8, frequency_init_scale=0.1, lite=True)
        self.in_drop = nn.Dropout(input_dropout)
        self.in_proj = nn.Linear(n_features * 8, d_block)
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.BatchNorm1d(d_block),
                    nn.SiLU(),
                    nn.Dropout(dropout),
                    nn.Linear(d_block, d_block),
                    nn.BatchNorm1d(d_block),
                    nn.SiLU(),
                    nn.Dropout(dropout),
                    nn.Linear(d_block, d_block),
                )
                for _ in range(n_blocks)
            ]
        )
        self.head = nn.Sequential(nn.BatchNorm1d(d_block), nn.SiLU(), nn.Linear(d_block, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(self.in_drop(self.plr(x).flatten(1)))
        for blk in self.blocks:
            h = h + blk(h)
        return self.head(h)  # [B, 1]


def train_tabm_tail_mode(
    mode: str,
    X_tv_raw: np.ndarray,
    y_tv: np.ndarray,
    sp_tv: np.ndarray,
    X_pool_raw: np.ndarray,
    X_test_raw: np.ndarray,
    seeds: int = 8,
    epochs: int = 20,
    colsample: float = 0.75,
    base_seed: int = 42,
    arch_type: str = "tabm",
    val_weight: float = 1.75,
    add_unseen_flag: bool = False,
) -> dict[str, np.ndarray]:
    """Train Full-Fit TabM+PLR (or ResNet+PLR) with a specialized right-tail objective."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if add_unseen_flag:
        u_tv = (sp_tv != 0).astype(np.float32)[:, None]
        u_pl = np.ones((X_pool_raw.shape[0], 1), dtype=np.float32)
        u_ex = np.ones((X_test_raw.shape[0], 1), dtype=np.float32)
        X_tv_raw = np.concatenate([X_tv_raw, u_tv], axis=1)
        X_pool_raw = np.concatenate([X_pool_raw, u_pl], axis=1)
        X_test_raw = np.concatenate([X_test_raw, u_ex], axis=1)

    X_tr_all, _, X_pl_all, X_ex_all = _fit_transform_fold(
        X_tv_raw, X_tv_raw[:2], X_pool_raw, X_test_raw, scaler_mode="robust", seed=base_seed
    )
    n_tv, d_total = X_tr_all.shape
    y_tr_t = torch.from_numpy(y_tv.astype(np.float32)).to(device)
    sw_np = np.where(sp_tv != 0, float(val_weight), 1.0).astype(np.float32)
    sw_tr_t = torch.from_numpy(sw_np).to(device)

    # Tail thresholds strictly from train+val
    q_thrs = torch.tensor(
        [float(np.quantile(y_tv, q)) for q in (0.75, 0.85, 0.92, 0.96)],
        device=device,
        dtype=torch.float32,
    )
    thr_weights = torch.tensor([0.10, 0.20, 0.35, 0.35], device=device, dtype=torch.float32)

    # Entropic exponential target strictly from train+val
    y_exp_t = torch.exp(0.42 * torch.clamp(y_tr_t, 0.0, 10.0))
    y_exp_t = (y_exp_t - y_exp_t.mean()) / y_exp_t.std().clamp_min(1e-4)

    eff_bs = min(256, max(128, n_tv // 5))
    warmup_ep = max(2, epochs // 6)
    swa_start = max(warmup_ep + 1, int(round(epochs * 0.65)))

    base_crit = SpearmanBoostLoss(w_spearman=1.0, w_pearson=1.2, w_pairwise=0.40, w_huber=0.85, tail_gamma=1.25)

    tv_preds, pl_preds, ex_preds = [], [], []
    for s_i in range(seeds):
        seed_s = base_seed + s_i * 1009
        np.random.seed(seed_s)
        torch.manual_seed(seed_s)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed_s)
        rng = np.random.default_rng(seed_s)

        cols = np.sort(rng.choice(d_total, size=max(16, int(round(d_total * colsample))), replace=False))
        X_tr = X_tr_all[:, cols]
        X_pl = X_pl_all[:, cols]
        X_ex = X_ex_all[:, cols]
        X_tr_t = torch.from_numpy(X_tr).to(device=device, dtype=torch.float32)

        if mode == "multi_thresh_bce":
            model: nn.Module = MultiHeadTabMPLR(n_features=X_tr.shape[1], n_outputs=4, k=32, d_block=256, n_blocks=3, dropout=0.30, input_dropout=0.20).to(device)
        elif arch_type == "resnet":
            model = TabularResNetPLR(n_features=X_tr.shape[1], d_block=384, n_blocks=4, dropout=0.30, input_dropout=0.20).to(device)
        else:
            model = TabMPLRModel(
                n_features=X_tr.shape[1],
                k=32,
                d_block=256,
                n_blocks=3,
                dropout=0.30,
                input_dropout=0.20,
                n_frequencies=16,
                d_embedding=8,
                freq_init_scale=0.1,
                plr_lite=True,
                arch="tabm_mini",
                r_init_std=1.0,
            ).to(device)

        decay_p, nodecay_p = [], []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim <= 1 or "bias" in name or "coefficients" in name or "adapter" in name or name.endswith((".r", ".s")):
                nodecay_p.append(p)
            else:
                decay_p.append(p)
        opt = torch.optim.AdamW(
            [{"params": decay_p, "weight_decay": 2.5e-2}, {"params": nodecay_p, "weight_decay": 0.0}],
            lr=7e-4,
        )

        def _lr_fn(ep_idx: int) -> float:
            ep1 = ep_idx + 1
            if ep1 <= warmup_ep:
                return max(0.15, float(ep1) / float(warmup_ep))
            prog = float(ep1 - warmup_ep) / float(max(1, epochs - warmup_ep))
            return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_fn)
        swa_state: dict[str, torch.Tensor] | None = None
        swa_n = 0

        for ep in range(1, epochs + 1):
            model.train()
            perm = rng.permutation(n_tv)
            steps = 0
            for start in range(0, n_tv, eff_bs):
                idx = perm[start : start + eff_bs]
                if idx.size < 48 and steps > 0:
                    continue
                idx_t = torch.from_numpy(idx).to(device=device, dtype=torch.long)
                xb = X_tr_t[idx_t] + torch.randn_like(X_tr_t[idx_t]) * 0.05
                yb = y_tr_t[idx_t]
                swb = sw_tr_t[idx_t]
                opt.zero_grad(set_to_none=True)

                out = model(xb)  # [B, K] or [B, K, 4] or [B, 1]
                if mode == "base_spearman_pearson":
                    loss, _ = base_crit(out, yb, sample_weights=swb)
                elif mode == "multi_thresh_bce":
                    # out: [B, K, 4] logits for Y > q_thrs
                    y_bin = (yb[:, None] >= q_thrs[None, :]).to(out.dtype)  # [B, 4]
                    # Positive class reweighting so rare top-4% / top-8% events get balanced gradient
                    pos_w = torch.tensor([2.5, 4.5, 9.0, 16.0], device=device, dtype=out.dtype)
                    k_dim = out.shape[1]
                    bce_all = F.binary_cross_entropy_with_logits(
                        out, y_bin.unsqueeze(1).expand(-1, k_dim, -1), pos_weight=pos_w, reduction="none"
                    )  # [B, K, 4]
                    # Focal modulation (gamma=1.5)
                    pt = torch.exp(-F.binary_cross_entropy_with_logits(out, y_bin.unsqueeze(1).expand(-1, k_dim, -1), reduction="none"))
                    focal = ((1.0 - pt) ** 1.5) * bce_all
                    loss_bce = (focal * swb[:, None, None]).mean()
                    # Also add ListNet-Tail on the aggregated risk score across K heads
                    probs_mean = torch.sigmoid(out).mean(dim=1)  # [B, 4]
                    risk_score = torch.sum(probs_mean * thr_weights[None, :], dim=1)
                    loss = loss_bce + 0.35 * _listnet_tail_loss_1d(risk_score, yb, temps=(0.65, 1.10))
                else:
                    # Single-head [B, K] (TabM) or [B, 1] (ResNet)
                    k_dim = out.shape[1]
                    # Evaluate loss on ensemble mean + random subset of 8 heads (fast & preserves TabM diversity)
                    head_idx = rng.choice(k_dim, size=min(8, k_dim), replace=False)
                    pred_mean = out.mean(dim=1)
                    l_anchor, _ = base_crit(out, yb, sample_weights=swb)
                    if mode == "listnet_tail":
                        # Soft temperatures (1.5, 2.5) + global anchor prevent memorizing 15 outliers
                        l_m = _listnet_tail_loss_1d(pred_mean, yb, temps=(1.50, 2.50))
                        l_h = sum(_listnet_tail_loss_1d(out[:, hi], yb, temps=(1.50, 2.50)) for hi in head_idx) / len(head_idx)
                        loss = 0.45 * l_h + 0.35 * l_m + 0.20 * l_anchor
                    elif mode == "lambda_ndcg_pow3":
                        l_m = 0.65 * _lambda_ndcg_pow_loss_1d(pred_mean, yb, power=2.5) + 0.35 * _top_k_listmle_loss_1d(pred_mean, yb, top_frac=0.30, gain_pow=1.8)
                        l_h = sum(
                            0.65 * _lambda_ndcg_pow_loss_1d(out[:, hi], yb, power=2.5) + 0.35 * _top_k_listmle_loss_1d(out[:, hi], yb, top_frac=0.30, gain_pow=1.8)
                            for hi in head_idx
                        ) / len(head_idx)
                        loss = 0.45 * l_h + 0.35 * l_m + 0.20 * l_anchor
                    elif mode == "expectile_q92":
                        l_m = _expectile_pinball_loss_1d(pred_mean, yb, tau_exp=0.88, tau_pin=0.85)
                        l_h = sum(_expectile_pinball_loss_1d(out[:, hi], yb, tau_exp=0.88, tau_pin=0.85) for hi in head_idx) / len(head_idx)
                        loss = 0.45 * l_h + 0.35 * l_m + 0.20 * _lambda_ndcg_pow_loss_1d(pred_mean, yb, power=2.2)
                    elif mode == "entropic_exp":
                        yeb = y_exp_t[idx_t]
                        err_h = (out - yeb[:, None]) ** 2
                        l_mse = torch.mean(err_h * swb[:, None])
                        l_rank = _lambda_ndcg_pow_loss_1d(pred_mean, yb, power=2.5)
                        loss = 0.60 * l_mse + 0.40 * l_rank
                    elif mode == "pure_mse":
                        # Unclipped Bayes-optimal L2 MSE (no Huber clipping on extreme right tail!)
                        l_mse_h = torch.mean(((out - yb[:, None]) ** 2) * swb[:, None]) / swb.mean().clamp_min(1e-4)
                        l_mse_m = torch.mean(((pred_mean - yb) ** 2) * swb) / swb.mean().clamp_min(1e-4)
                        loss = 0.55 * l_mse_h + 0.45 * l_mse_m
                    elif mode == "mse_lambda_ndcg":
                        l_mse_h = torch.mean(((out - yb[:, None]) ** 2) * swb[:, None]) / swb.mean().clamp_min(1e-4)
                        l_nd = _lambda_ndcg_pow_loss_1d(pred_mean, yb, power=2.0)
                        loss = 0.75 * l_mse_h + 0.25 * l_nd
                    elif mode == "tweedie_deviance":
                        l_tw_m = _gamma_tweedie_loss_1d(pred_mean, yb, p=1.5)
                        l_tw_h = sum(_gamma_tweedie_loss_1d(out[:, hi], yb, p=1.5) for hi in head_idx) / len(head_idx)
                        l_nd = _lambda_ndcg_pow_loss_1d(pred_mean, yb, power=2.0)
                        loss = 0.45 * l_tw_h + 0.35 * l_tw_m + 0.20 * l_nd
                    elif mode == "gamma_deviance":
                        l_g_m = _gamma_tweedie_loss_1d(pred_mean, yb, p=2.0)
                        l_g_h = sum(_gamma_tweedie_loss_1d(out[:, hi], yb, p=2.0) for hi in head_idx) / len(head_idx)
                        l_nd = _lambda_ndcg_pow_loss_1d(pred_mean, yb, power=2.5)
                        loss = 0.45 * l_g_h + 0.35 * l_g_m + 0.20 * l_nd
                    elif mode == "tweedie_spearman_bal":
                        l_tw_m = _gamma_tweedie_loss_1d(pred_mean, yb, p=1.5)
                        l_tw_h = sum(_gamma_tweedie_loss_1d(out[:, hi], yb, p=1.5) for hi in head_idx) / len(head_idx)
                        l_nd = _lambda_ndcg_pow_loss_1d(pred_mean, yb, power=2.5)
                        loss = 0.35 * l_tw_h + 0.25 * l_tw_m + 0.20 * l_nd + 0.20 * l_anchor
                    elif mode == "tail_hybrid":
                        l_ln = _listnet_tail_loss_1d(pred_mean, yb, temps=(1.50, 2.50))
                        l_nd = _lambda_ndcg_pow_loss_1d(pred_mean, yb, power=2.5)
                        l_ex = _expectile_pinball_loss_1d(pred_mean, yb, tau_exp=0.88, tau_pin=0.85)
                        l_h = sum(
                            0.35 * _listnet_tail_loss_1d(out[:, hi], yb, temps=(1.50, 2.50))
                            + 0.40 * _lambda_ndcg_pow_loss_1d(out[:, hi], yb, power=2.5)
                            + 0.25 * _expectile_pinball_loss_1d(out[:, hi], yb, tau_exp=0.88, tau_pin=0.85)
                            for hi in head_idx
                        ) / len(head_idx)
                        loss = 0.45 * l_h + 0.40 * (0.35 * l_ln + 0.40 * l_nd + 0.25 * l_ex) + 0.15 * l_anchor
                    else:
                        raise ValueError(f"Unknown TabM mode: {mode}")

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                opt.step()
                steps += 1
            sched.step()
            if ep >= swa_start:
                if swa_state is None:
                    swa_state = {k_n: v.detach().clone().float() for k_n, v in model.state_dict().items()}
                else:
                    for k_n, v in model.state_dict().items():
                        swa_state[k_n] += v.detach().float()
                swa_n += 1

        if swa_state is not None and swa_n > 0:
            model.load_state_dict({k_n: (v / float(swa_n)).to(dtype=model.state_dict()[k_n].dtype) for k_n, v in swa_state.items()})

        model.eval()
        with torch.no_grad():
            def _eval_arr(X_arr: np.ndarray) -> np.ndarray:
                outs = []
                for s in range(0, len(X_arr), 512):
                    xb_e = torch.from_numpy(X_arr[s : s + 512]).to(device=device, dtype=torch.float32)
                    o = model(xb_e)
                    if mode == "multi_thresh_bce":
                        pr = torch.sigmoid(o).mean(dim=1)  # [B, 4]
                        sc = torch.sum(pr * thr_weights[None, :], dim=1)
                        outs.append(sc.cpu().numpy())
                    else:
                        outs.append(o.mean(dim=1).cpu().numpy())
                return np.concatenate(outs, axis=0).astype(np.float32)

            tv_preds.append(_eval_arr(X_tr))
            pl_preds.append(_eval_arr(X_pl))
            ex_preds.append(_eval_arr(X_ex))

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {
        "tv": np.mean(np.stack(tv_preds, axis=0), axis=0).astype(np.float32),
        "pool": np.mean(np.stack(pl_preds, axis=0), axis=0).astype(np.float32),
        "test": np.mean(np.stack(ex_preds, axis=0), axis=0).astype(np.float32),
    }


# ---------------------------------------------------------------------------
# Group 2: TabPFN v3.5 Right-Tail Modes (Posterior Quantiles, CVaR, y^2.5, exp, Classifier)
# ---------------------------------------------------------------------------


def run_tabpfn_tail_suite(
    X_tv: np.ndarray,
    y_tv: np.ndarray,
    X_pl: np.ndarray,
    X_ex: np.ndarray,
    seed: int = 42,
) -> dict[str, dict[str, np.ndarray]]:
    """Run all TabPFN v3.5 right-tail posterior & target variants cleanly."""
    from tabpfn import TabPFNClassifier

    mp = "/home/nicolas/.cache/tabpfn/tabpfn-v3.5-20260909.safetensors"
    X_tv_s = _sanitize_matrix(X_tv)
    X_pl_s = _sanitize_matrix(X_pl)
    X_ex_s = _sanitize_matrix(X_ex)
    results: dict[str, dict[str, np.ndarray]] = {}

    thr_q85 = float(np.quantile(y_tv, 0.85))
    thr_q90 = float(np.quantile(y_tv, 0.90))
    thr_q95 = float(np.quantile(y_tv, 0.95))

    def _predict_full_posterior(reg: Any, X: np.ndarray, bs: int = 1024) -> dict[str, np.ndarray]:
        qs = [0.50, 0.85, 0.90, 0.92, 0.94, 0.95, 0.96, 0.98]
        means = []
        q_lists: dict[float, list[np.ndarray]] = {q: [] for q in qs}
        p85_l, p90_l, p95_l = [], [], []
        for s in range(0, len(X), bs):
            out = reg.predict(X[s : s + bs], output_type="full")
            means.append(np.asarray(out["mean"], dtype=np.float32))
            crit = out["criterion"]
            logits = out["logits"]
            if not isinstance(logits, torch.Tensor):
                logits = torch.as_tensor(logits, dtype=torch.float32)
            with torch.no_grad():
                for q in qs:
                    qv = crit.icdf(logits, float(q))
                    q_lists[q].append(qv.detach().cpu().numpy().reshape(-1).astype(np.float32))
                for thr, bucket in [(thr_q85, p85_l), (thr_q90, p90_l), (thr_q95, p95_l)]:
                    # FullSupportBarDistribution.cdf(logits, 1-elem tensor) returns [B, 1] P(Y <= thr)
                    t_thr = torch.tensor([float(thr)], device=logits.device, dtype=logits.dtype)
                    cdf_v = crit.cdf(logits, t_thr).reshape(-1)
                    exc = (1.0 - cdf_v).clamp(0.0, 1.0)
                    bucket.append(exc.detach().cpu().numpy().astype(np.float32))
        res = {
            "mean": np.concatenate(means, axis=0),
            "p_exc_85": np.concatenate(p85_l, axis=0),
            "p_exc_90": np.concatenate(p90_l, axis=0),
            "p_exc_95": np.concatenate(p95_l, axis=0),
        }
        for q in qs:
            res[f"q{int(round(q * 100))}"] = np.concatenate(q_lists[q], axis=0)
        return res

    # 1. Single fit on raw target -> extract mean, q90, q95, q98, exact CVaR90, exact P(Y > thr), UCB!
    print("  [TabPFN] Fitting raw full posterior (mean, q90, q95, q98, CVaR90, P(Y>q90/95), UCB)...", flush=True)
    reg_raw = _build_tabpfn_regressor("local", "v3.5", mp, "cuda", "auto", "fit_preprocessors", seed)
    reg_raw.fit(X_tv_s, np.maximum(y_tv, 0.0).astype(np.float32))
    pl_q = _predict_full_posterior(reg_raw, X_pl_s)
    ex_q = _predict_full_posterior(reg_raw, X_ex_s)
    del reg_raw
    gc.collect()
    torch.cuda.empty_cache()

    results["TabPFN_Mean"] = {"pool": pl_q["mean"], "test": ex_q["mean"]}
    results["TabPFN_Q90"] = {"pool": pl_q["q90"], "test": ex_q["q90"]}
    results["TabPFN_Q95"] = {"pool": pl_q["q95"], "test": ex_q["q95"]}
    results["TabPFN_Q98"] = {"pool": pl_q["q98"], "test": ex_q["q98"]}
    results["TabPFN_CVaR90"] = {
        "pool": (0.20 * (pl_q["q90"] + pl_q["q92"] + pl_q["q94"] + pl_q["q96"] + pl_q["q98"])).astype(np.float32),
        "test": (0.20 * (ex_q["q90"] + ex_q["q92"] + ex_q["q94"] + ex_q["q96"] + ex_q["q98"])).astype(np.float32),
    }
    results["TabPFN_PosteriorProbExceed"] = {
        "pool": (0.15 * pl_q["p_exc_85"] + 0.35 * pl_q["p_exc_90"] + 0.50 * pl_q["p_exc_95"]).astype(np.float32),
        "test": (0.15 * ex_q["p_exc_85"] + 0.35 * ex_q["p_exc_90"] + 0.50 * ex_q["p_exc_95"]).astype(np.float32),
    }
    results["TabPFN_UCB_MeanPlusSpread"] = {
        "pool": (pl_q["mean"] + 1.2 * np.maximum(0.0, pl_q["q90"] - pl_q["q50"])).astype(np.float32),
        "test": (ex_q["mean"] + 1.2 * np.maximum(0.0, ex_q["q90"] - ex_q["q50"])).astype(np.float32),
    }

    # 2. TabPFNRegressor on y^2.5 (predicts E[Y^2.5 | X], naturally boosting high-variance right-tail!)
    print("  [TabPFN] Fitting Power-2.5 target (y^2.5)...", flush=True)
    reg_p25 = _build_tabpfn_regressor("local", "v3.5", mp, "cuda", "auto", "fit_preprocessors", seed + 11)
    reg_p25.fit(X_tv_s, np.power(np.clip(y_tv, 0.0, 12.0), 2.5).astype(np.float32))
    p_pl = np.concatenate([reg_p25.predict(X_pl_s[s : s + 1024]) for s in range(0, len(X_pl_s), 1024)]).astype(np.float32)
    p_ex = np.concatenate([reg_p25.predict(X_ex_s[s : s + 1024]) for s in range(0, len(X_ex_s), 1024)]).astype(np.float32)
    results["TabPFN_Pow25_Target"] = {"pool": p_pl, "test": p_ex}
    del reg_p25
    gc.collect()
    torch.cuda.empty_cache()

    # 3. TabPFNRegressor on Entropic Risk exp(0.40 * min(y, 10))
    print("  [TabPFN] Fitting Entropic-Exp target exp(0.40*y)...", flush=True)
    reg_exp = _build_tabpfn_regressor("local", "v3.5", mp, "cuda", "auto", "fit_preprocessors", seed + 23)
    reg_exp.fit(X_tv_s, np.exp(0.40 * np.clip(y_tv, 0.0, 10.0)).astype(np.float32))
    p_pl = np.concatenate([reg_exp.predict(X_pl_s[s : s + 1024]) for s in range(0, len(X_pl_s), 1024)]).astype(np.float32)
    p_ex = np.concatenate([reg_exp.predict(X_ex_s[s : s + 1024]) for s in range(0, len(X_ex_s), 1024)]).astype(np.float32)
    results["TabPFN_EntropicExp_Target"] = {"pool": p_pl, "test": p_ex}
    del reg_exp
    gc.collect()
    torch.cuda.empty_cache()

    # 4. TabPFNClassifier v3.5 Multi-Threshold Extreme-Tail Classifier (P(Y>q80), P(Y>q90), P(Y>q95))
    print("  [TabPFN] Fitting Multi-Threshold Tail Classifier (q80/q90/q95)...", flush=True)
    clf_pl_acc = np.zeros(len(X_pl_s), dtype=np.float64)
    clf_ex_acc = np.zeros(len(X_ex_s), dtype=np.float64)
    try:
        for qi, (q_frac, q_w) in enumerate([(0.80, 0.15), (0.90, 0.35), (0.95, 0.50)]):
            thr = float(np.quantile(y_tv, q_frac))
            y_bin = (y_tv >= thr).astype(np.int64)
            clf = TabPFNClassifier(model_path=mp, device="cuda", random_state=seed + 37 + qi, ignore_pretraining_limits=True)
            clf.fit(X_tv_s, y_bin)
            pr_pl = np.concatenate([clf.predict_proba(X_pl_s[s : s + 1024])[:, 1] for s in range(0, len(X_pl_s), 1024)])
            pr_ex = np.concatenate([clf.predict_proba(X_ex_s[s : s + 1024])[:, 1] for s in range(0, len(X_ex_s), 1024)])
            clf_pl_acc += q_w * pr_pl
            clf_ex_acc += q_w * pr_ex
            del clf
            gc.collect()
            torch.cuda.empty_cache()
        results["TabPFN_TailClassifier"] = {"pool": clf_pl_acc.astype(np.float32), "test": clf_ex_acc.astype(np.float32)}
    except Exception as exc:
        print(f"  [warn] TabPFNClassifier skipped: {exc}", flush=True)

    # 5. TabPFN v3.5 Conditioned on Unseen-by-Detector Regime (is_unseen_split=1 + val oversampled 3x!)
    print("  [TabPFN] Fitting Unseen-Split Conditioned + Val-3x Oversampled...", flush=True)
    # Caller passes sp_tv via attribute if available; handled cleanly in main()
    return results


def run_tabpfn_unseen_regime_variants(
    X_tv: np.ndarray,
    y_tv: np.ndarray,
    sp_tv: np.ndarray,
    X_pl: np.ndarray,
    X_ex: np.ndarray,
    seed: int = 42,
) -> dict[str, dict[str, np.ndarray]]:
    """TabPFN v3.5 explicitly conditioned on unseen-by-detector regime (val vs train shift!)."""
    mp = "/home/nicolas/.cache/tabpfn/tabpfn-v3.5-20260909.safetensors"
    outs: dict[str, dict[str, np.ndarray]] = {}

    # A. Add is_unseen_split feature (0 on train, 1 on val, 1 on pool/test) + duplicate val 3x
    u_tv = (sp_tv != 0).astype(np.float32)[:, None]
    u_pl = np.ones((len(X_pl), 1), dtype=np.float32)
    u_ex = np.ones((len(X_ex), 1), dtype=np.float32)
    X_tv_u = _sanitize_matrix(np.concatenate([X_tv, u_tv], axis=1))
    X_pl_u = _sanitize_matrix(np.concatenate([X_pl, u_pl], axis=1))
    X_ex_u = _sanitize_matrix(np.concatenate([X_ex, u_ex], axis=1))

    val_idx = np.where(sp_tv != 0)[0]
    tr_idx = np.where(sp_tv == 0)[0]
    aug_idx = np.concatenate([tr_idx, val_idx, val_idx, val_idx])  # val 3x weight

    reg_u = _build_tabpfn_regressor("local", "v3.5", mp, "cuda", "auto", "fit_preprocessors", seed + 88)
    reg_u.fit(X_tv_u[aug_idx], np.maximum(y_tv[aug_idx], 0.0).astype(np.float32))
    outs["TabPFN_UnseenCond_Val3x"] = {
        "pool": np.concatenate([reg_u.predict(X_pl_u[s : s + 1024]) for s in range(0, len(X_pl_u), 1024)]).astype(np.float32),
        "test": np.concatenate([reg_u.predict(X_ex_u[s : s + 1024]) for s in range(0, len(X_ex_u), 1024)]).astype(np.float32),
    }
    del reg_u
    gc.collect()
    torch.cuda.empty_cache()

    # B. TabPFN Val-Only (N=200 purely unseen by RF-DETR — zero detector memorization!)
    print(f"  [TabPFN] Fitting Val-Only Specialist (N={len(val_idx)} purely unseen images)...", flush=True)
    reg_v = _build_tabpfn_regressor("local", "v3.5", mp, "cuda", "auto", "fit_preprocessors", seed + 99)
    reg_v.fit(_sanitize_matrix(X_tv[val_idx]), np.maximum(y_tv[val_idx], 0.0).astype(np.float32))
    outs["TabPFN_ValOnly_200"] = {
        "pool": np.concatenate([reg_v.predict(_sanitize_matrix(X_pl[s : s + 1024])) for s in range(0, len(X_pl), 1024)]).astype(np.float32),
        "test": np.concatenate([reg_v.predict(_sanitize_matrix(X_ex[s : s + 1024])) for s in range(0, len(X_ex), 1024)]).astype(np.float32),
    }
    del reg_v
    gc.collect()
    torch.cuda.empty_cache()
    return outs


# ---------------------------------------------------------------------------
# Group 3: LightGBM (LambdaRank, Quantile, Pow25, Classifier), LapKRR, ExtraTrees, HistGBT
# ---------------------------------------------------------------------------


def run_other_model_families(
    X_tv_raw: np.ndarray,
    y_tv: np.ndarray,
    sp_tv: np.ndarray,
    X_pl_raw: np.ndarray,
    X_ex_raw: np.ndarray,
    seed: int = 42,
) -> dict[str, dict[str, np.ndarray]]:
    import lightgbm as lgb

    results: dict[str, dict[str, np.ndarray]] = {}
    X_tv = np.nan_to_num(X_tv_raw, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    X_pl = np.nan_to_num(X_pl_raw, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    X_ex = np.nan_to_num(X_ex_raw, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    sw = np.where(sp_tv != 0, 1.75, 1.0).astype(np.float32)

    # 1. LightGBM LambdaRank (5 seeds, integer relevance bins 0..10 concentrated on upper tail!)
    print("  [LightGBM] Fitting LambdaRank_Tail, Quantile90, Pow25, TailClassifier...", flush=True)
    # Relevance labels 0..10 with finer resolution in upper tail (0,50,70,80,85,90,93,96,98,99%)
    edges = np.quantile(y_tv, [0.50, 0.70, 0.80, 0.85, 0.90, 0.93, 0.96, 0.98, 0.99])
    y_rel = np.digitize(y_tv, edges).astype(np.int32)  # 0..9
    pl_lr, ex_lr = [], []
    for si in range(5):
        ranker = lgb.LGBMRanker(
            objective="lambdarank",
            metric="ndcg",
            lambdarank_truncation_level=65,
            label_gain=[0, 1, 2, 4, 8, 16, 32, 64, 128, 256],
            n_estimators=260,
            learning_rate=0.03,
            num_leaves=15,
            min_child_samples=20,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.5,
            reg_alpha=1.0,
            reg_lambda=5.0,
            random_state=seed + si * 97,
            n_jobs=8,
            verbose=-1,
        )
        ranker.fit(X_tv, y_rel, group=[len(y_tv)], sample_weight=sw)
        pl_lr.append(ranker.predict(X_pl))
        ex_lr.append(ranker.predict(X_ex))
    results["LGBM_LambdaRank_Tail"] = {
        "pool": np.mean(pl_lr, axis=0).astype(np.float32),
        "test": np.mean(ex_lr, axis=0).astype(np.float32),
    }

    # 2. LightGBM Quantile alpha=0.90 (5 seeds)
    pl_q90, ex_q90 = [], []
    for si in range(5):
        reg = lgb.LGBMRegressor(
            objective="quantile",
            alpha=0.90,
            n_estimators=260,
            learning_rate=0.03,
            num_leaves=15,
            min_child_samples=20,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.5,
            reg_alpha=1.0,
            reg_lambda=5.0,
            random_state=seed + 1000 + si * 97,
            n_jobs=8,
            verbose=-1,
        )
        reg.fit(X_tv, y_tv, sample_weight=sw)
        pl_q90.append(reg.predict(X_pl))
        ex_q90.append(reg.predict(X_ex))
    results["LGBM_Quantile90"] = {
        "pool": np.mean(pl_q90, axis=0).astype(np.float32),
        "test": np.mean(ex_q90, axis=0).astype(np.float32),
    }

    # 3. LightGBM Power-2.5 Regression (5 seeds)
    y_p25 = np.power(np.clip(y_tv, 0.0, 12.0), 2.5).astype(np.float32)
    pl_p25, ex_p25 = [], []
    for si in range(5):
        reg = lgb.LGBMRegressor(
            objective="regression",
            n_estimators=260,
            learning_rate=0.03,
            num_leaves=15,
            min_child_samples=20,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.5,
            reg_alpha=2.0,
            reg_lambda=8.0,
            random_state=seed + 2000 + si * 97,
            n_jobs=8,
            verbose=-1,
        )
        reg.fit(X_tv, y_p25, sample_weight=sw)
        pl_p25.append(reg.predict(X_pl))
        ex_p25.append(reg.predict(X_ex))
    results["LGBM_Pow25_Reg"] = {
        "pool": np.mean(pl_p25, axis=0).astype(np.float32),
        "test": np.mean(ex_p25, axis=0).astype(np.float32),
    }

    # 3b. LightGBM Pure MSE & Tweedie (p=1.5) with Unseen-Split + Val-4x (Bayes-optimal conditional mean!)
    sw4 = np.where(sp_tv != 0, 4.0, 1.0).astype(np.float32)
    X_tv_u = np.concatenate([X_tv, (sp_tv != 0).astype(np.float32)[:, None]], axis=1)
    X_pl_u = np.concatenate([X_pl, np.ones((len(X_pl), 1), dtype=np.float32)], axis=1)
    X_ex_u = np.concatenate([X_ex, np.ones((len(X_ex), 1), dtype=np.float32)], axis=1)
    for lname, obj_name, obj_kw in [
        ("LGBM_PureMSE_ValW4", "regression", {}),
        ("LGBM_Tweedie_ValW4", "tweedie", {"tweedie_variance_power": 1.5}),
        ("LGBM_Gamma_ValW4", "gamma", {}),
    ]:
        pl_l, ex_l = [], []
        for si in range(5):
            reg = lgb.LGBMRegressor(
                objective=obj_name,
                n_estimators=260,
                learning_rate=0.03,
                num_leaves=15,
                min_child_samples=20,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.5,
                reg_alpha=1.5,
                reg_lambda=6.0,
                random_state=seed + 2500 + si * 97,
                n_jobs=8,
                verbose=-1,
                **obj_kw,
            )
            reg.fit(X_tv_u, np.maximum(y_tv, 0.05), sample_weight=sw4)
            pl_l.append(reg.predict(X_pl_u))
            ex_l.append(reg.predict(X_ex_u))
        results[lname] = {
            "pool": np.mean(pl_l, axis=0).astype(np.float32),
            "test": np.mean(ex_l, axis=0).astype(np.float32),
        }

    # 4. LightGBM Multi-Threshold Extreme Tail Classifier (q80/q90/q95)
    pl_clf = np.zeros(len(X_pl), dtype=np.float64)
    ex_clf = np.zeros(len(X_ex), dtype=np.float64)
    for q_frac, q_w in [(0.80, 0.15), (0.90, 0.35), (0.95, 0.50)]:
        thr = float(np.quantile(y_tv, q_frac))
        yb = (y_tv >= thr).astype(np.int32)
        p_s, e_s = [], []
        for si in range(4):
            clf = lgb.LGBMClassifier(
                n_estimators=220,
                learning_rate=0.03,
                num_leaves=15,
                min_child_samples=18,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.5,
                class_weight="balanced",
                reg_alpha=1.0,
                reg_lambda=5.0,
                random_state=seed + 3000 + si * 53,
                n_jobs=8,
                verbose=-1,
            )
            clf.fit(X_tv, yb, sample_weight=sw)
            p_s.append(clf.predict_proba(X_pl)[:, 1])
            e_s.append(clf.predict_proba(X_ex)[:, 1])
        pl_clf += q_w * np.mean(p_s, axis=0)
        ex_clf += q_w * np.mean(e_s, axis=0)
    results["LGBM_TailClassifier"] = {"pool": pl_clf.astype(np.float32), "test": ex_clf.astype(np.float32)}

    # 5. Laplacian Kernel Ridge Regression on y^2.5 & Entropic exp(0.40*y)
    print("  [Kernel / Trees] Fitting LapKRR (Pow25 & Exp), ExtraTrees_Pow25, HistGBT_Q90...", flush=True)
    sc = RobustScaler(quantile_range=(10.0, 90.0)).fit(X_tv)
    Z_tv = np.clip(sc.transform(X_tv), -8.0, 8.0).astype(np.float64)
    Z_pl = np.clip(sc.transform(X_pl), -8.0, 8.0).astype(np.float64)
    Z_ex = np.clip(sc.transform(X_ex), -8.0, 8.0).astype(np.float64)
    d_tv = cdist(Z_tv, Z_tv, metric="cityblock")
    gamma = 1.0 / max(float(np.median(d_tv)), 1.0)
    K_tv = np.exp(-gamma * d_tv)
    K_pl = np.exp(-gamma * cdist(Z_pl, Z_tv, metric="cityblock"))
    K_ex = np.exp(-gamma * cdist(Z_ex, Z_tv, metric="cityblock"))

    for kname, yt_vec, lam in [
        ("LapKRR_Pow25", y_p25.astype(np.float64), 0.12),
        ("LapKRR_EntropicExp", np.exp(0.40 * np.clip(y_tv, 0.0, 10.0)).astype(np.float64), 0.12),
    ]:
        alpha = np.linalg.solve(K_tv + lam * np.eye(len(Z_tv)), yt_vec)
        results[kname] = {
            "pool": (K_pl @ alpha).astype(np.float32),
            "test": (K_ex @ alpha).astype(np.float32),
        }

    # 6. ExtraTreesRegressor on y^2.5 (great variance estimator in tails!)
    et = ExtraTreesRegressor(n_estimators=500, min_samples_leaf=4, max_features=0.4, random_state=seed, n_jobs=8)
    et.fit(X_tv, y_p25, sample_weight=sw)
    results["ExtraTrees_Pow25"] = {"pool": et.predict(X_pl).astype(np.float32), "test": et.predict(X_ex).astype(np.float32)}

    # 7. HistGradientBoostingRegressor quantile=0.90
    hgb = HistGradientBoostingRegressor(loss="quantile", quantile=0.90, max_iter=250, learning_rate=0.04, max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=5.0, random_state=seed)
    hgb.fit(X_tv, y_tv, sample_weight=sw)
    results["HistGBT_Quantile90"] = {"pool": hgb.predict(X_pl).astype(np.float32), "test": hgb.predict(X_ex).astype(np.float32)}

    # 8. Low-variance Linear / Logistic Extreme-Tail Specialists (zero memorization of 15 outliers!)
    from sklearn.linear_model import LogisticRegression, RidgeCV

    sc_l = StandardScaler().fit(Z_tv)
    Zl_tv = sc_l.transform(Z_tv)
    Zl_pl = sc_l.transform(Z_pl)
    Zl_ex = sc_l.transform(Z_ex)
    r_p25 = RidgeCV(alphas=np.logspace(1.0, 5.0, 21)).fit(Zl_tv, y_p25, sample_weight=sw)
    results["Ridge_Pow25"] = {"pool": r_p25.predict(Zl_pl).astype(np.float32), "test": r_p25.predict(Zl_ex).astype(np.float32)}
    r_exp = RidgeCV(alphas=np.logspace(1.0, 5.0, 21)).fit(Zl_tv, np.exp(0.38 * np.clip(y_tv, 0.0, 10.0)), sample_weight=sw)
    results["Ridge_EntropicExp"] = {"pool": r_exp.predict(Zl_pl).astype(np.float32), "test": r_exp.predict(Zl_ex).astype(np.float32)}

    pl_log = np.zeros(len(X_pl), dtype=np.float64)
    ex_log = np.zeros(len(X_ex), dtype=np.float64)
    for q_frac, q_w in [(0.80, 0.15), (0.90, 0.35), (0.95, 0.50)]:
        yb = (y_tv >= float(np.quantile(y_tv, q_frac))).astype(np.int32)
        lr = LogisticRegression(C=0.03, class_weight="balanced", max_iter=1000).fit(Zl_tv, yb, sample_weight=sw)
        pl_log += q_w * lr.predict_proba(Zl_pl)[:, 1]
        ex_log += q_w * lr.predict_proba(Zl_ex)[:, 1]
    results["Logistic_TailClassifier"] = {"pool": pl_log.astype(np.float32), "test": ex_log.astype(np.float32)}

    # 5. TabPFN v3.5 Conditioned on Unseen-by-Detector Regime (is_unseen_split=1 + val oversampled 3x!)
    print("  [TabPFN] Fitting Unseen-Split Conditioned + Val-3x Oversampled...", flush=True)
    # Caller passes sp_tv via attribute if available; handled cleanly in main()
    return results


def run_tabpfn_unseen_regime_variants(
    X_tv: np.ndarray,
    y_tv: np.ndarray,
    sp_tv: np.ndarray,
    X_pl: np.ndarray,
    X_ex: np.ndarray,
    seed: int = 42,
) -> dict[str, dict[str, np.ndarray]]:
    """TabPFN v3.5 explicitly conditioned on unseen-by-detector regime (val vs train shift!)."""
    mp = "/home/nicolas/.cache/tabpfn/tabpfn-v3.5-20260909.safetensors"
    outs: dict[str, dict[str, np.ndarray]] = {}

    # A. Add is_unseen_split feature (0 on train, 1 on val, 1 on pool/test) + duplicate val 3x
    u_tv = (sp_tv != 0).astype(np.float32)[:, None]
    u_pl = np.ones((len(X_pl), 1), dtype=np.float32)
    u_ex = np.ones((len(X_ex), 1), dtype=np.float32)
    X_tv_u = _sanitize_matrix(np.concatenate([X_tv, u_tv], axis=1))
    X_pl_u = _sanitize_matrix(np.concatenate([X_pl, u_pl], axis=1))
    X_ex_u = _sanitize_matrix(np.concatenate([X_ex, u_ex], axis=1))

    val_idx = np.where(sp_tv != 0)[0]
    tr_idx = np.where(sp_tv == 0)[0]
    aug_idx = np.concatenate([tr_idx, val_idx, val_idx, val_idx])  # val 3x weight

    reg_u = _build_tabpfn_regressor("local", "v3.5", mp, "cuda", "auto", "fit_preprocessors", seed + 88)
    reg_u.fit(X_tv_u[aug_idx], np.maximum(y_tv[aug_idx], 0.0).astype(np.float32))
    outs["TabPFN_UnseenCond_Val3x"] = {
        "pool": np.concatenate([reg_u.predict(X_pl_u[s : s + 1024]) for s in range(0, len(X_pl_u), 1024)]).astype(np.float32),
        "test": np.concatenate([reg_u.predict(X_ex_u[s : s + 1024]) for s in range(0, len(X_ex_u), 1024)]).astype(np.float32),
    }
    del reg_u
    gc.collect()
    torch.cuda.empty_cache()

    # B. TabPFN Val-Only (N=200 purely unseen by RF-DETR — zero detector memorization!)
    print(f"  [TabPFN] Fitting Val-Only Specialist (N={len(val_idx)} purely unseen images)...", flush=True)
    reg_v = _build_tabpfn_regressor("local", "v3.5", mp, "cuda", "auto", "fit_preprocessors", seed + 99)
    reg_v.fit(_sanitize_matrix(X_tv[val_idx]), np.maximum(y_tv[val_idx], 0.0).astype(np.float32))
    outs["TabPFN_ValOnly_200"] = {
        "pool": np.concatenate([reg_v.predict(_sanitize_matrix(X_pl[s : s + 1024])) for s in range(0, len(X_pl), 1024)]).astype(np.float32),
        "test": np.concatenate([reg_v.predict(_sanitize_matrix(X_ex[s : s + 1024])) for s in range(0, len(X_ex), 1024)]).astype(np.float32),
    }
    del reg_v
    gc.collect()
    torch.cuda.empty_cache()
    return outs


def run_stage2_gated_specialists(
    X_tv_raw: np.ndarray,
    y_tv: np.ndarray,
    sp_tv: np.ndarray,
    X_pl_raw: np.ndarray,
    X_ex_raw: np.ndarray,
    s1_pl: np.ndarray,
    s1_ex: np.ndarray,
    seed: int = 42,
) -> dict[str, dict[str, np.ndarray]]:
    """Two-Stage Gated Extreme-Tail Re-Rankers trained ONLY on top-40% hardest train+val (y >= q60).

    Directly exploits the non-monotonic regime switch in the extreme tail (num_gt drops 2.97 -> 1.35,
    inv_obj & TTA-box-L1 surge) by smoothly re-ranking the top ~20% right tail of Stage-1!
    """
    import lightgbm as lgb
    from sklearn.linear_model import RidgeCV

    mp = "/home/nicolas/.cache/tabpfn/tabpfn-v3.5-20260909.safetensors"
    thr60 = float(np.quantile(y_tv, 0.60))
    m_hard = y_tv >= thr60  # Top 40% hardest images in train+val (~520 samples)
    X_h = X_tv_raw[m_hard]
    y_h = y_tv[m_hard]
    sp_h = sp_tv[m_hard]
    sw_h = np.where(sp_h != 0, 1.75, 1.0).astype(np.float32)

    z1_pl = _zscore(s1_pl)
    z1_ex = _zscore(s1_ex)
    # Smooth gate activating above z1 ~ 0.85 (roughly Top-20% right tail!)
    g_pl = 1.0 / (1.0 + np.exp(-2.5 * (z1_pl - 0.85)))
    g_ex = 1.0 / (1.0 + np.exp(-2.5 * (z1_ex - 0.85)))

    def _apply_gate(s2_pl: np.ndarray, s2_ex: np.ndarray, alpha: float = 0.85) -> dict[str, np.ndarray]:
        return {
            "pool": (z1_pl + alpha * g_pl * _zscore(s2_pl)).astype(np.float32),
            "test": (z1_ex + alpha * g_ex * _zscore(s2_ex)).astype(np.float32),
        }

    outs: dict[str, dict[str, np.ndarray]] = {}

    # 1. Stage-2 Ridge Specialist (on y^2, fit strictly on top-40% train+val)
    X_h_c = np.nan_to_num(X_h, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    X_pl_c = np.nan_to_num(X_pl_raw, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    X_ex_c = np.nan_to_num(X_ex_raw, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    sc = RobustScaler(quantile_range=(10.0, 90.0)).fit(X_h_c)
    Zh = np.clip(sc.transform(X_h_c), -8.0, 8.0)
    Zpl = np.clip(sc.transform(X_pl_c), -8.0, 8.0)
    Zex = np.clip(sc.transform(X_ex_c), -8.0, 8.0)
    sc2 = StandardScaler().fit(Zh)
    reg_r = RidgeCV(alphas=np.logspace(1.0, 5.5, 25)).fit(sc2.transform(Zh), np.power(np.clip(y_h, 0.0, 12.0), 2.0), sample_weight=sw_h)
    s2_ridge_pl = reg_r.predict(sc2.transform(Zpl))
    s2_ridge_ex = reg_r.predict(sc2.transform(Zex))
    outs["Stage2_Ridge_Gated"] = _apply_gate(s2_ridge_pl, s2_ridge_ex, alpha=0.80)

    # 2. Stage-2 TabPFN v3.5 Specialist (fit strictly on top-40% train+val on y^2!)
    print(f"  [Stage-2] Fitting TabPFN v3.5 on top-40% hardest train+val (N={int(m_hard.sum())})...", flush=True)
    reg_tp = _build_tabpfn_regressor("local", "v3.5", mp, "cuda", "auto", "fit_preprocessors", seed + 77)
    reg_tp.fit(_sanitize_matrix(X_h), np.power(np.clip(y_h, 0.0, 12.0), 2.0).astype(np.float32))
    s2_tp_pl = np.concatenate([reg_tp.predict(_sanitize_matrix(X_pl_raw[s : s + 1024])) for s in range(0, len(X_pl_raw), 1024)])
    s2_tp_ex = np.concatenate([reg_tp.predict(_sanitize_matrix(X_ex_raw[s : s + 1024])) for s in range(0, len(X_ex_raw), 1024)])
    del reg_tp
    gc.collect()
    torch.cuda.empty_cache()
    outs["Stage2_TabPFN_Gated"] = _apply_gate(s2_tp_pl, s2_tp_ex, alpha=0.90)

    # 3. Stage-2 TabM+PLR Specialist (fit strictly on top-40% train+val with LambdaNDCG+Expectile)
    print("  [Stage-2] Fitting TabM+PLR on top-40% hardest train+val...", flush=True)
    tm_s2 = train_tabm_tail_mode(
        mode="lambda_ndcg_pow3",
        X_tv_raw=X_h,
        y_tv=y_h,
        sp_tv=sp_h,
        X_pool_raw=X_pl_raw,
        X_test_raw=X_ex_raw,
        seeds=6,
        epochs=18,
        colsample=0.70,
        base_seed=seed + 303,
    )
    outs["Stage2_TabM_Gated"] = _apply_gate(tm_s2["pool"], tm_s2["test"], alpha=0.85)

    # 4. Stage-2 LightGBM Specialist (fit strictly on top-40% train+val on y^2)
    pl_l, ex_l = [], []
    for si in range(5):
        lg = lgb.LGBMRegressor(
            n_estimators=200,
            learning_rate=0.03,
            num_leaves=11,
            min_child_samples=15,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.45,
            reg_alpha=2.0,
            reg_lambda=10.0,
            random_state=seed + 505 + si * 31,
            n_jobs=8,
            verbose=-1,
        )
        lg.fit(X_h_c, np.power(np.clip(y_h, 0.0, 12.0), 2.0), sample_weight=sw_h)
        pl_l.append(lg.predict(X_pl_c))
        ex_l.append(lg.predict(X_ex_c))
    s2_lg_pl, s2_lg_ex = np.mean(pl_l, axis=0), np.mean(ex_l, axis=0)
    outs["Stage2_LGBM_Gated"] = _apply_gate(s2_lg_pl, s2_lg_ex, alpha=0.85)

    # 5. Combined Stage-2 Multi-Paradigm Specialist Gated Ensemble!
    s2_ens_pl = np.mean([_zscore(s2_ridge_pl), _zscore(s2_tp_pl), _zscore(tm_s2["pool"]), _zscore(s2_lg_pl)], axis=0)
    s2_ens_ex = np.mean([_zscore(s2_ridge_ex), _zscore(s2_tp_ex), _zscore(tm_s2["test"]), _zscore(s2_lg_ex)], axis=0)
    outs["Stage2_MultiSpec_Gated_a08"] = _apply_gate(s2_ens_pl, s2_ens_ex, alpha=0.85)
    outs["Stage2_MultiSpec_Gated_a13"] = _apply_gate(s2_ens_pl, s2_ens_ex, alpha=1.35)
    return outs


# ---------------------------------------------------------------------------
# Right-Tail Ensemble Fusion Strategies
# ---------------------------------------------------------------------------


def _zscore(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return (x - np.mean(x)) / max(float(np.std(x)), 1e-8)


def _pct_rank(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return (np.argsort(np.argsort(x)) + 0.5) / float(len(x))


def fuse_models(preds_list: list[np.ndarray], mode: str = "mean") -> np.ndarray:
    zs = [_zscore(p) for p in preds_list]
    if mode == "mean":
        return np.mean(zs, axis=0).astype(np.float32)
    if mode == "lse_b15":
        b = 1.5
        arr = np.stack(zs, axis=0) * b
        m = np.max(arr, axis=0)
        return ((m + np.log(np.mean(np.exp(arr - m[None, :]), axis=0))) / b).astype(np.float32)
    if mode == "lse_b25":
        b = 2.5
        arr = np.stack(zs, axis=0) * b
        m = np.max(arr, axis=0)
        return ((m + np.log(np.mean(np.exp(arr - m[None, :]), axis=0))) / b).astype(np.float32)
    if mode == "rank_pow4":
        rs = [np.power(_pct_rank(p), 4.0) for p in preds_list]
        return np.mean(rs, axis=0).astype(np.float32)
    raise ValueError(mode)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark right-tail extreme-loss detection losses & models.")
    parser.add_argument("--data-dir", type=Path, default=Path("data_bench_al_tabpfn_4add"))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/rf_detr/right_tail_benchmark"))
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pred_dir = args.out_dir / "preds"
    pred_dir.mkdir(parents=True, exist_ok=True)

    # Load exact Champion feature set: ABCGFH+sharpD (263 base + 119 lit = 382 features)
    bundle = load_all_feature_families(args.data_dir)
    X_tv_base, X_pl_base, X_ex_base, base_names = bundle["base"]
    fams = bundle["families"]
    y_tv, y_pl, y_ex = bundle["y_tv"], bundle["y_pl"], bundle["y_ex"]
    sp_tv = bundle["sp_tv"]

    base_keys = ["A", "B", "C", "F", "G", "H"]
    sd_tv, sd_n = _select_cols(fams["D"][0], fams["D"][3], SHARP_D_NAMES)
    sd_pl, _ = _select_cols(fams["D"][1], fams["D"][3], SHARP_D_NAMES)
    sd_ex, _ = _select_cols(fams["D"][2], fams["D"][3], SHARP_D_NAMES)

    X_tv = np.concatenate([X_tv_base] + [fams[k][0] for k in base_keys] + [sd_tv], axis=1)
    X_pl = np.concatenate([X_pl_base] + [fams[k][1] for k in base_keys] + [sd_pl], axis=1)
    X_ex = np.concatenate([X_ex_base] + [fams[k][2] for k in base_keys] + [sd_ex], axis=1)
    print(f"[init] Champion feature matrix ABCGFH+sharpD: trainval={X_tv.shape}, pool={X_pl.shape}, test={X_ex.shape}", flush=True)

    all_preds: dict[str, dict[str, np.ndarray]] = {}
    all_metrics: dict[str, dict[str, dict[str, float]]] = {}

    def _record(name: str, pdict: dict[str, np.ndarray]) -> None:
        all_preds[name] = pdict
        m_pl = compute_tail_metrics(y_pl, pdict["pool"])
        m_ex = compute_tail_metrics(y_ex, pdict["test"])
        all_metrics[name] = {"pool": m_pl, "test": m_ex}
        np.savez_compressed(
            pred_dir / f"{name}_pool.npz",
            y_loss_total_true=y_pl,
            pred_loss_total=pdict["pool"],
        )
        np.savez_compressed(
            pred_dir / f"{name}_test.npz",
            y_loss_total_true=y_ex,
            pred_loss_total=pdict["test"],
        )
        print(
            f"  {name:28s} | POOL: T25={m_pl['top25_mean']:.3f}({m_pl['top25_cap']*100:4.1f}%) "
            f"T50={m_pl['top50_mean']:.3f}({m_pl['top50_cap']*100:4.1f}%) "
            f"T100={m_pl['top100_mean']:.3f}({m_pl['top100_cap']*100:4.1f}%) "
            f"T200={m_pl['top200_mean']:.3f}({m_pl['top200_cap']*100:4.1f}%) "
            f"T500={m_pl['top500_mean']:.3f}({m_pl['top500_cap']*100:4.1f}%) "
            f"| MacroTail={m_pl['macro_tail_cap']*100:5.2f}% NDCG100={m_pl['ndcg_at_100_pow2']:.4f} ρ={m_pl['spearman']:.4f} "
            f"| TEST MacroTail={m_ex['macro_tail_cap']*100:5.2f}%",
            flush=True,
        )

    def _try_load_cached(name: str) -> bool:
        p_pl = pred_dir / f"{name}_pool.npz"
        p_ex = pred_dir / f"{name}_test.npz"
        if p_pl.is_file() and p_ex.is_file():
            dp = np.load(p_pl, allow_pickle=True)
            de = np.load(p_ex, allow_pickle=True)
            if len(dp["pred_loss_total"]) == len(y_pl) and len(de["pred_loss_total"]) == len(y_ex):
                _record(name, {"pool": dp["pred_loss_total"], "test": de["pred_loss_total"]})
                return True
        return False

    # --- GROUP 1: TabM + PLR (10 Losses including Bayes-Optimal MSE/Tweedie/Unseen-ValW4) + ResNet-PLR ---
    print("\n=== GROUP 1: TabM + PLR (10 Losses: Tail + Bayes-Optimal MSE/Tweedie/ValW4) + ResNet-PLR ===", flush=True)
    for m_name, mode_key, arch_t, vw, uflag in [
        ("TabM_Base_SpearmanPearson", "base_spearman_pearson", "tabm", 1.75, False),
        ("TabM_PureMSE_ValW4_Unseen", "pure_mse", "tabm", 4.0, True),
        ("TabM_MSE_LambdaNDCG_Unseen", "mse_lambda_ndcg", "tabm", 3.5, True),
        ("TabM_Tweedie_ValW4_Unseen", "tweedie_deviance", "tabm", 4.0, True),
        ("TabM_Gamma_p20_ValW4_Unseen", "gamma_deviance", "tabm", 4.0, True),
        ("TabM_Tweedie_Balanced_ValW3", "tweedie_spearman_bal", "tabm", 3.0, True),
        ("TabM_ListNetTail", "listnet_tail", "tabm", 1.75, False),
        ("TabM_LambdaNDCG_Pow3", "lambda_ndcg_pow3", "tabm", 1.75, False),
        ("TabM_Expectile_Q92", "expectile_q92", "tabm", 1.75, False),
        ("TabM_MultiThresh_TailBCE", "multi_thresh_bce", "tabm", 1.75, False),
        ("TabM_EntropicExp_Target", "entropic_exp", "tabm", 1.75, False),
        ("TabM_TailHybrid_All", "tail_hybrid", "tabm", 1.75, False),
        ("ResNetPLR_ListNetTail", "listnet_tail", "resnet", 1.75, False),
        ("ResNetPLR_PureMSE_Unseen", "pure_mse", "resnet", 4.0, True),
    ]:
        if _try_load_cached(m_name):
            continue
        pdict = train_tabm_tail_mode(
            mode=mode_key,
            X_tv_raw=X_tv,
            y_tv=y_tv,
            sp_tv=sp_tv,
            X_pool_raw=X_pl,
            X_test_raw=X_ex,
            seeds=args.seeds,
            epochs=args.epochs,
            arch_type=arch_t,
            val_weight=vw,
            add_unseen_flag=uflag,
        )
        _record(m_name, pdict)

    # --- GROUP 2: TabPFN v3.5 Right-Tail & Unseen-Regime Modes ---
    print("\n=== GROUP 2: TabPFN v3.5 Right-Tail & Unseen-Regime Modes ===", flush=True)
    tp_expected = [
        "TabPFN_Mean", "TabPFN_Q90", "TabPFN_Q95", "TabPFN_Q98", "TabPFN_CVaR90",
        "TabPFN_PosteriorProbExceed", "TabPFN_UCB_MeanPlusSpread", "TabPFN_Pow25_Target",
        "TabPFN_EntropicExp_Target", "TabPFN_TailClassifier",
    ]
    if not all(_try_load_cached(k) for k in tp_expected):
        tp_suite = run_tabpfn_tail_suite(X_tv, y_tv, X_pl, X_ex)
        for k, pdict in tp_suite.items():
            if k not in all_preds:
                _record(k, pdict)

    if not (_try_load_cached("TabPFN_UnseenCond_Val3x") and _try_load_cached("TabPFN_ValOnly_200")):
        tp_u = run_tabpfn_unseen_regime_variants(X_tv, y_tv, sp_tv, X_pl, X_ex)
        for k, pdict in tp_u.items():
            _record(k, pdict)

    # --- GROUP 3: LightGBM, LapKRR, Ridge, Logistic, ExtraTrees, HistGBT ---
    print("\n=== GROUP 3: Other Model Families (LightGBM, LapKRR, Ridge, Logistic, ExtraTrees, HistGBT) ===", flush=True)
    g3_expected = [
        "LGBM_LambdaRank_Tail", "LGBM_Quantile90", "LGBM_Pow25_Reg", "LGBM_PureMSE_ValW4",
        "LGBM_Tweedie_ValW4", "LGBM_Gamma_ValW4", "LGBM_TailClassifier",
        "LapKRR_Pow25", "LapKRR_EntropicExp", "ExtraTrees_Pow25", "HistGBT_Quantile90",
        "Ridge_Pow25", "Ridge_EntropicExp", "Logistic_TailClassifier",
    ]
    if not all(_try_load_cached(k) for k in g3_expected):
        other_suite = run_other_model_families(X_tv, y_tv, sp_tv, X_pl, X_ex)
        for k, pdict in other_suite.items():
            if k not in all_preds:
                _record(k, pdict)

    # --- GROUP 4: Two-Stage Gated Extreme-Tail Specialists (Cascade Re-Rankers!) ---
    print("\n=== GROUP 4: Two-Stage Gated Extreme-Tail Re-Rankers (Top-40% Specialist) ===", flush=True)
    # Use the best Tweedie/Unseen Stage-1 anchor for gating!
    s1_pl = 0.5 * _zscore(all_preds["TabM_Tweedie_ValW4_Unseen"]["pool"]) + 0.5 * _zscore(all_preds["TabPFN_UnseenCond_Val3x"]["pool"])
    s1_ex = 0.5 * _zscore(all_preds["TabM_Tweedie_ValW4_Unseen"]["test"]) + 0.5 * _zscore(all_preds["TabPFN_UnseenCond_Val3x"]["test"])
    s2_suite = run_stage2_gated_specialists(X_tv, y_tv, sp_tv, X_pl, X_ex, s1_pl, s1_ex)
    for k, pdict in s2_suite.items():
        _record(k, pdict)

    # --- GROUP 5: Right-Tail Ensembles (picking best representative per paradigm!) ---
    print("\n=== GROUP 5: Right-Tail Ensembles (Mean vs LogSumExp vs Power-Rank) ===", flush=True)
    tabm_cands = [k for k in all_metrics if k.startswith("TabM_") and k != "TabM_Base_SpearmanPearson"]
    tabpfn_cands = [k for k in all_metrics if k.startswith("TabPFN_") and k != "TabPFN_Mean"]
    lgbm_cands = [k for k in all_metrics if k.startswith("LGBM_")]
    kernel_cands = [k for k in all_metrics if k.startswith(("LapKRR_", "ExtraTrees_", "HistGBT_", "Ridge_", "Logistic_"))]
    stage2_cands = [k for k in all_metrics if k.startswith("Stage2_")]

    best_tabm = max(tabm_cands, key=lambda k: all_metrics[k]["pool"]["macro_tail_cap"])
    best_tabpfn = max(tabpfn_cands, key=lambda k: all_metrics[k]["pool"]["macro_tail_cap"])
    best_lgbm = max(lgbm_cands, key=lambda k: all_metrics[k]["pool"]["macro_tail_cap"])
    best_kernel = max(kernel_cands, key=lambda k: all_metrics[k]["pool"]["macro_tail_cap"])
    best_stage2 = max(stage2_cands, key=lambda k: all_metrics[k]["pool"]["macro_tail_cap"])
    print(f"  [Best per family] TabM={best_tabm} | TabPFN={best_tabpfn} | LGBM={best_lgbm} | Lin/Kernel={best_kernel} | Stage2={best_stage2}", flush=True)

    ens_specs = [
        ("ENS_Baseline_Mean", ["TabM_Base_SpearmanPearson", "TabPFN_Mean"], "mean"),
        ("ENS_Tail2_Mean", [best_tabm, best_tabpfn], "mean"),
        ("ENS_Tail2_LSE15", [best_tabm, best_tabpfn], "lse_b15"),
        ("ENS_Tail2_LSE25", [best_tabm, best_tabpfn], "lse_b25"),
        ("ENS_Tail3_Mean", [best_tabm, best_tabpfn, best_lgbm], "mean"),
        ("ENS_Tail3_LSE15", [best_tabm, best_tabpfn, best_lgbm], "lse_b15"),
        ("ENS_Tail3_RankPow4", [best_tabm, best_tabpfn, best_lgbm], "rank_pow4"),
        ("ENS_Tail4_AllFam_Mean", [best_tabm, best_tabpfn, best_lgbm, best_kernel], "mean"),
        ("ENS_Tail4_AllFam_LSE15", [best_tabm, best_tabpfn, best_lgbm, best_kernel], "lse_b15"),
        ("ENS_Tail4_AllFam_LSE25", [best_tabm, best_tabpfn, best_lgbm, best_kernel], "lse_b25"),
        ("ENS_Tail4_AllFam_RankPow4", [best_tabm, best_tabpfn, best_lgbm, best_kernel], "rank_pow4"),
        ("ENS_Tail5_WithStage2_Mean", [best_tabm, best_tabpfn, best_lgbm, best_kernel, best_stage2], "mean"),
        ("ENS_Tail5_WithStage2_LSE15", [best_tabm, best_tabpfn, best_lgbm, best_kernel, best_stage2], "lse_b15"),
        ("ENS_Tail_GammaTweedie_Top5", ["TabM_Tweedie_ValW4_Unseen", "TabM_Gamma_p20_ValW4_Unseen", "TabPFN_UnseenCond_Val3x", "LGBM_Gamma_ValW4", "ExtraTrees_Pow25"], "mean"),
        ("ENS_Tail_GammaTweedie_LSE15", ["TabM_Tweedie_ValW4_Unseen", "TabM_Gamma_p20_ValW4_Unseen", "TabPFN_UnseenCond_Val3x", "LGBM_Gamma_ValW4", "ExtraTrees_Pow25"], "lse_b15"),
    ]
    for ename, members, fmode in ens_specs:
        pdict = {
            "pool": fuse_models([all_preds[m]["pool"] for m in members], mode=fmode),
            "test": fuse_models([all_preds[m]["test"] for m in members], mode=fmode),
        }
        _record(ename, pdict)

    summary = {
        "best_per_family": {
            "tabm": best_tabm,
            "tabpfn": best_tabpfn,
            "lgbm": best_lgbm,
            "kernel_tree": best_kernel,
            "stage2": best_stage2,
        },
        "metrics": all_metrics,
    }
    (args.out_dir / "right_tail_results.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\n[done] Saved full results -> {args.out_dir / 'right_tail_results.json'}", flush=True)


if __name__ == "__main__":
    main()

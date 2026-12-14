#!/usr/bin/env python3
"""Train a 5-Fold TabM + PLR Loss Predictor with a specialized Spearman-boosting ranking loss.

Implements the exact TabM + PLR architecture (Gorishniy et al., ICLR 2025 / NeurIPS 2022)
in pure PyTorch with zero external tabular dependencies:
  - Per-fold leakage-free Ultra-V2 feature construction (263 features) + QuantileTransformer (normal)
  - PLR Numerical Embeddings (Periodic sin/cos frequencies + per-feature Linear + SiLU)
  - TabM BatchEnsemble MLP (K=32 parallel heads with rank-1 adapters + independent output heads)
  - Specialized SpearmanBoostLoss computed per head (never averaged before loss):
      * Multi-temperature Differentiable Soft-Spearman Loss (1 - SoftSpearman(pred, exact_rank))
      * Gap- & Tail-Weighted Pairwise RankNet Loss (boosts Spearman rho, Kendall tau & Top-K AL)
      * Auxiliary Huber calibration loss (keeps predictions calibrated in real RF-DETR loss units)
  - Stratified 5-Fold Cross-Validation (stratified jointly by RF-DETR split_id & loss quantile),
    checkpoint selection & early stopping directly on validation Spearman rho
  - Full 5 x K = 160-head ensemble prediction on pool / extra_eval with epistemic uncertainty
    (std, q10, q50, q90) for UCB Active Learning dispatch.

Usage:
    python scripts/RF_DETR/active_learning/train_loss_predictor_tabm.py \
        --trainval-npz data_bench_al_tabpfn_4add/al_features_rf_detr_trainval.npz \
        --test-npz data_bench_al_tabpfn_4add/al_features_rf_detr_pool.npz \
        --extra-eval-npz data_bench_al_tabpfn_4add/al_features_rf_detr_test_eval.npz \
        --n-folds 5 --out-dir runs/rf_detr/lp_tabm_plr
"""

from __future__ import annotations

import argparse
import csv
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
from scipy.stats import kendalltau, rankdata, spearmanr
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import QuantileTransformer, RobustScaler

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from metrics_logger import update_or_append_predictor_metrics  # noqa: E402
from plot_pred_vs_true_loss import plot_pred_vs_true_loss_highlight  # noqa: E402
from shift_proof_models import (  # noqa: E402
    MONOTONIC_RISK_FEATURES,
    build_stateless_features,
    build_ultra_features_per_fold,
)
from train_loss_predictor_tabpfn import (  # noqa: E402
    _align_feature_columns,
    _reindex_extra_dataset,
    _save_predictions_bundle,
    compute_prediction_metrics,
    load_al_npz,
    moving_average_and_std,
    pearsonr_numpy,
    plot_all_data_moving_average,
    plot_moving_average_sorted,
    spearmanr_score,
)


# ---------------------------------------------------------------------------
# PLR Numerical Embeddings (Gorishniy et al., NeurIPS 2022) & TabM (ICLR 2025)
# ---------------------------------------------------------------------------


class PLREmbeddings(nn.Module):
    """Periodic + Linear + SiLU (PLR) embeddings for continuous tabular features.

    For each feature j:
      p_j(x_j) = [sin(2*pi * c_j * x_j), cos(2*pi * c_j * x_j)]  in R^{2 * n_freq}
      e_j(x_j) = SiLU(W_j @ p_j(x_j) + b_j)                      in R^{d_emb}
    When `lite=True` (TabM-PLR Lite), W is shared across features while frequencies c_j
    remain feature-specific, drastically reducing parameter count for high-D datasets.
    """

    def __init__(
        self,
        n_features: int,
        n_frequencies: int = 16,
        d_embedding: int = 8,
        frequency_init_scale: float = 0.1,
        lite: bool = True,
    ) -> None:
        super().__init__()
        self.n_features = n_features
        self.n_frequencies = n_frequencies
        self.d_embedding = d_embedding
        self.lite = lite

        self.coefficients = nn.Parameter(
            torch.randn(n_features, n_frequencies) * float(frequency_init_scale)
        )
        if lite:
            self.linear_weight = nn.Parameter(torch.empty(2 * n_frequencies, d_embedding))
            self.linear_bias = nn.Parameter(torch.zeros(d_embedding))
            nn.init.kaiming_uniform_(self.linear_weight, a=math.sqrt(5))
        else:
            self.linear_weight = nn.Parameter(torch.empty(n_features, 2 * n_frequencies, d_embedding))
            self.linear_bias = nn.Parameter(torch.zeros(n_features, d_embedding))
            bound = 1.0 / math.sqrt(2 * n_frequencies)
            nn.init.uniform_(self.linear_weight, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, D)
        angles = 2.0 * math.pi * x.unsqueeze(-1) * self.coefficients.unsqueeze(0)  # (B, D, F)
        periodic = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)  # (B, D, 2F)
        if self.lite:
            emb = torch.matmul(periodic, self.linear_weight) + self.linear_bias  # (B, D, E)
        else:
            emb = torch.einsum("bdm,dme->bde", periodic, self.linear_weight) + self.linear_bias
        return F.silu(emb)  # (B, D, E)


class LinearBatchEnsemble(nn.Module):
    """Parameter-efficient BatchEnsemble linear layer operating on (B, K, D_in) -> (B, K, D_out)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        k: int,
        r_init_std: float = 0.0,
        use_s: bool = True,
    ) -> None:
        super().__init__()
        self.k = k
        self.use_s = use_s
        self.linear = nn.Linear(in_features, out_features, bias=False)
        self.r = nn.Parameter(torch.ones(k, in_features))
        if r_init_std > 0.0:
            nn.init.normal_(self.r, mean=1.0, std=r_init_std)
        if use_s:
            self.s = nn.Parameter(torch.ones(k, out_features))
        else:
            self.register_parameter("s", None)
        self.bias = nn.Parameter(torch.zeros(k, out_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, K, D_in)
        h = x * self.r.unsqueeze(0)
        h = self.linear(h)
        if self.s is not None:
            h = h * self.s.unsqueeze(0)
        return h + self.bias.unsqueeze(0)


class TabMPLRModel(nn.Module):
    """TabM + PLR regression/ranking backbone outputting K=32 ensemble predictions (B, K).

    Supports both `arch='tabm'` (BatchEnsemble at every block) and `arch='tabm_mini'`
    (input rank-1 adapter + shared trunk + K independent output heads, recommended for
    small/medium tabular regimes). Includes a raw feature residual concat alongside PLR
    embeddings and optional feature-wise dropout for strong shift regularization.
    """

    def __init__(
        self,
        n_features: int,
        k: int = 32,
        d_block: int = 256,
        n_blocks: int = 3,
        dropout: float = 0.25,
        input_dropout: float = 0.12,
        n_frequencies: int = 16,
        d_embedding: int = 8,
        freq_init_scale: float = 0.1,
        plr_lite: bool = True,
        arch: str = "tabm_mini",
        r_init_std: float = 0.10,
    ) -> None:
        super().__init__()
        self.n_features = n_features
        self.k = k
        self.arch = arch
        self.input_dropout = nn.Dropout(p=input_dropout) if input_dropout > 0.0 else nn.Identity()

        self.plr = PLREmbeddings(
            n_features=n_features,
            n_frequencies=n_frequencies,
            d_embedding=d_embedding,
            frequency_init_scale=freq_init_scale,
            lite=plr_lite,
        )
        # Concatenate PLR embeddings (D * E) with raw normalized features (D) for direct linear pathways
        d_in = n_features * d_embedding + n_features
        self.in_norm = nn.LayerNorm(d_in)

        # Input-level rank-1 adapter (used in tabm_mini and first layer of tabm)
        self.input_adapter = nn.Parameter(torch.ones(k, d_in))
        nn.init.normal_(self.input_adapter, mean=1.0, std=r_init_std)

        blocks: list[nn.Module] = []
        curr_d = d_in
        for b_i in range(n_blocks):
            if arch == "tabm":
                lin: nn.Module = LinearBatchEnsemble(
                    curr_d,
                    d_block,
                    k=k,
                    r_init_std=(r_init_std if b_i == 0 else 0.0),
                    use_s=True,
                )
            else:
                lin = nn.Linear(curr_d, d_block)
            blocks.append(
                nn.Sequential(
                    lin,
                    nn.LayerNorm(d_block),
                    nn.SiLU(),
                    nn.Dropout(p=dropout),
                )
            )
            curr_d = d_block
        self.blocks = nn.ModuleList(blocks)

        # Residual projections between same-width hidden blocks
        self.use_residual = n_blocks >= 2

        # K independent output heads: (B, K, d_block) -> (B, K)
        self.head_weight = nn.Parameter(torch.empty(k, d_block))
        self.head_bias = nn.Parameter(torch.zeros(k))
        nn.init.kaiming_uniform_(self.head_weight, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, D)
        x_in = self.input_dropout(x)
        e = self.plr(x_in).reshape(x.shape[0], -1)  # (B, D * E)
        z = self.in_norm(torch.cat([e, x_in], dim=-1))  # (B, d_in)

        # Expand across K parallel ensemble heads: (B, K, d_in)
        h = z.unsqueeze(1) * self.input_adapter.unsqueeze(0)

        for b_i, block in enumerate(self.blocks):
            h_next = block(h)
            if self.use_residual and b_i > 0 and h_next.shape == h.shape:
                h = h + h_next
            else:
                h = h_next

        # Per-head linear readout -> (B, K)
        out = torch.einsum("bkd,kd->bk", h, self.head_weight) + self.head_bias.unsqueeze(0)
        return out


# ---------------------------------------------------------------------------
# Specialized Spearman-Boosting Loss (Per-Head, Vectorized Across All K Heads)
# ---------------------------------------------------------------------------


def _exact_ranks_torch(y: torch.Tensor) -> torch.Tensor:
    """Compute exact average-tie ranks in [0, 1] for 1D tensor y on its device."""
    y_np = y.detach().cpu().numpy()
    r = rankdata(y_np, method="average").astype(np.float32)
    if r.size > 1:
        r = (r - 1.0) / float(r.size - 1)
    else:
        r = np.zeros_like(r)
    return torch.from_numpy(r).to(device=y.device, dtype=y.dtype)


class SpearmanBoostLoss(nn.Module):
    """Composite loss engineered specifically to maximize Spearman rho + Top-K AL ranking.

    Evaluated independently on EACH of the K TabM heads and averaged across K (never
    averaging predictions before the loss, preserving TabM ensemble diversity):
      1. Multi-temperature Differentiable Soft-Spearman Loss:
         Directly maximizes Pearson(soft_rank(y_pred_k), exact_rank(y_true)) using
         scale-invariant z-scored predictions and sigmoid pairwise smooth ranks at
         both sharp (tau=0.15) and smooth (tau=0.50) temperatures.
      2. Gap- & Tail-Weighted Pairwise RankNet Loss:
         Penalizes inverted pairs (y_i > y_j) weighted by (y_i - y_j)^gap_power *
         (1 + tail_gamma * max(r_i, r_j)^2) * sample_pair_weight, sharpening both
         global rank order (Spearman/Kendall) and hard-tail accuracy (Top-100 / NDCG@20).
      3. Auxiliary Weighted SmoothL1 / Huber Calibration Loss:
         Anchors predicted values cleanly to the true RF-DETR loss scale without
         distorting ranking gradients.
    """

    def __init__(
        self,
        w_spearman: float = 1.0,
        w_pearson: float = 0.85,
        w_pairwise: float = 0.55,
        w_huber: float = 0.25,
        rank_taus: tuple[float, ...] = (0.15, 0.50),
        pair_tau: float = 0.25,
        gap_power: float = 0.65,
        tail_gamma: float = 1.25,
        huber_beta: float = 0.50,
    ) -> None:
        super().__init__()
        self.w_spearman = float(w_spearman)
        self.w_pearson = float(w_pearson)
        self.w_pairwise = float(w_pairwise)
        self.w_huber = float(w_huber)
        self.rank_taus = tuple(float(t) for t in rank_taus)
        self.pair_tau = float(pair_tau)
        self.gap_power = float(gap_power)
        self.tail_gamma = float(tail_gamma)
        self.huber_beta = float(huber_beta)

    def forward(
        self,
        preds: torch.Tensor,
        targets: torch.Tensor,
        sample_weights: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        # preds: (B, K), targets: (B,)
        b, k = preds.shape
        if b < 4:
            cal = F.smooth_l1_loss(preds, targets.unsqueeze(1).expand_as(preds), beta=self.huber_beta)
            return cal, {"loss_spearman": 0.0, "loss_pearson": 0.0, "loss_pair": 0.0, "loss_huber": float(cal.item())}

        # Transpose to (K, B) for clean vectorized pairwise ops across all K heads
        p_kb = preds.transpose(0, 1)  # (K, B)
        p_mean = p_kb.mean(dim=1, keepdim=True)
        p_std = p_kb.std(dim=1, unbiased=False, keepdim=True).clamp_min(1e-5)
        z_kb = (p_kb - p_mean) / p_std  # (K, B), scale-invariant

        # Exact target ranks in [0, 1]
        r_true = _exact_ranks_torch(targets)  # (B,)
        sw = (
            sample_weights.to(device=preds.device, dtype=preds.dtype)
            if sample_weights is not None
            else torch.ones(b, device=preds.device, dtype=preds.dtype)
        )
        sw = sw / sw.mean().clamp_min(1e-6)
        sw_sum = sw.sum().clamp_min(1e-6)

        # Pairwise difference matrix across all K heads: (K, B, B)
        diff_z = z_kb.unsqueeze(2) - z_kb.unsqueeze(1)  # z_i - z_j

        # 1. Multi-temperature Differentiable Soft-Spearman Loss (weighted Pearson on ranks)
        loss_sp_total = preds.new_tensor(0.0)
        if self.w_spearman > 0.0:
            rt_wmean = (sw * r_true).sum() / sw_sum
            rt_c = r_true - rt_wmean  # (B,)
            rt_norm = torch.sqrt((sw * rt_c * rt_c).sum().clamp_min(1e-8))
            for tau in self.rank_taus:
                soft_rank = torch.sigmoid(diff_z / tau).sum(dim=-1)  # (K, B)
                sr_wmean = (soft_rank * sw.unsqueeze(0)).sum(dim=1, keepdim=True) / sw_sum
                sr_c = soft_rank - sr_wmean
                sr_norm = torch.sqrt(((sr_c * sr_c) * sw.unsqueeze(0)).sum(dim=1).clamp_min(1e-8))
                rho_k = ((sr_c * rt_c.unsqueeze(0)) * sw.unsqueeze(0)).sum(dim=1) / (sr_norm * rt_norm)
                loss_sp_total = loss_sp_total + (1.0 - rho_k).mean()
            loss_sp_total = loss_sp_total / float(len(self.rank_taus))

        # 2. Direct Weighted Pearson Correlation Loss (raw y + log1p(y) for outlier resilience)
        loss_pearson = preds.new_tensor(0.0)
        if self.w_pearson > 0.0:
            pk_wmean = (p_kb * sw.unsqueeze(0)).sum(dim=1, keepdim=True) / sw_sum
            pk_c = p_kb - pk_wmean
            pk_norm = torch.sqrt(((pk_c * pk_c) * sw.unsqueeze(0)).sum(dim=1).clamp_min(1e-8))

            y_raw = targets
            y_log = torch.log1p(targets.clamp_min(0.0))
            for y_t in (y_raw, y_log):
                yt_wmean = (sw * y_t).sum() / sw_sum
                yt_c = y_t - yt_wmean
                yt_norm = torch.sqrt((sw * yt_c * yt_c).sum().clamp_min(1e-8))
                r_k = ((pk_c * yt_c.unsqueeze(0)) * sw.unsqueeze(0)).sum(dim=1) / (pk_norm * yt_norm)
                loss_pearson = loss_pearson + (1.0 - r_k).mean()
            loss_pearson = 0.5 * loss_pearson

        # 3. Gap- & Tail-Weighted Pairwise RankNet Loss
        loss_pair = preds.new_tensor(0.0)
        if self.w_pairwise > 0.0:
            dy = targets.unsqueeze(1) - targets.unsqueeze(0)  # (B, B): y_i - y_j
            pos_mask = dy > 1e-4
            if pos_mask.any():
                max_rank = torch.maximum(r_true.unsqueeze(1), r_true.unsqueeze(0))
                sw_pair = 0.5 * (sw.unsqueeze(1) + sw.unsqueeze(0))
                w_pair = (
                    dy.clamp_min(0.0).pow(self.gap_power)
                    * (1.0 + self.tail_gamma * max_rank.pow(2.0))
                    * sw_pair
                    * pos_mask.to(preds.dtype)
                )
                w_sum = w_pair.sum().clamp_min(1e-6)
                pair_mat = F.softplus(-diff_z / self.pair_tau)  # (K, B, B)
                loss_pair = (pair_mat * w_pair.unsqueeze(0)).sum(dim=(1, 2)) / w_sum
                loss_pair = loss_pair.mean()

        # 4. Auxiliary Weighted Huber Calibration Loss (in raw loss units)
        loss_huber = preds.new_tensor(0.0)
        if self.w_huber > 0.0:
            raw_huber = F.smooth_l1_loss(
                preds,
                targets.unsqueeze(1).expand_as(preds),
                beta=self.huber_beta,
                reduction="none",
            )  # (B, K)
            loss_huber = (raw_huber * sw.unsqueeze(1)).mean()

        total = (
            self.w_spearman * loss_sp_total
            + self.w_pearson * loss_pearson
            + self.w_pairwise * loss_pair
            + self.w_huber * loss_huber
        )
        return total, {
            "loss_spearman": float(loss_sp_total.item()),
            "loss_pearson": float(loss_pearson.item()),
            "loss_pair": float(loss_pair.item()),
            "loss_huber": float(loss_huber.item()),
        }


# ---------------------------------------------------------------------------
# Per-Fold Preprocessing & Feature Building (Zero Leakage)
# ---------------------------------------------------------------------------


def _build_fold_feature_matrices(
    tv: dict[str, Any],
    te: dict[str, Any] | None,
    extra: dict[str, Any] | None,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    feature_set: str,
    stateless_tv: dict[str, tuple[np.ndarray, list[str]]] | None,
    stateless_te: dict[str, tuple[np.ndarray, list[str]]] | None,
    stateless_ex: dict[str, tuple[np.ndarray, list[str]]] | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, list[str]]:
    """Build leakage-free raw feature matrices for (train_fold, val_fold, pool, extra_eval)."""
    if feature_set in ("ultra", "mono42"):
        assert stateless_tv is not None
        X_tr_u, X_va_u, X_te_u, u_names = build_ultra_features_per_fold(
            tv, te, tr_idx, va_idx, stateless_tv, stateless_te
        )
        X_ex_u = None
        if extra is not None and stateless_ex is not None:
            _, _, X_ex_u, _ = build_ultra_features_per_fold(
                tv, extra, tr_idx, va_idx, stateless_tv, stateless_ex
            )
        if feature_set == "mono42":
            mono_idx = [u_names.index(f) for f in MONOTONIC_RISK_FEATURES if f in u_names]
            if len(mono_idx) < 3:
                mono_idx = list(range(X_tr_u.shape[1]))
            X_tr = X_tr_u[:, mono_idx]
            X_va = X_va_u[:, mono_idx]
            X_te = X_te_u[:, mono_idx] if X_te_u is not None else None
            X_ex = X_ex_u[:, mono_idx] if X_ex_u is not None else None
            names = [u_names[i] for i in mono_idx]
        else:
            cls_names = [f"cls_max_conf_{c}" for c in range(tv["class_max_conf"].shape[1])]
            X_tr = np.concatenate([X_tr_u, tv["class_max_conf"][tr_idx]], axis=1)
            X_va = np.concatenate([X_va_u, tv["class_max_conf"][va_idx]], axis=1)
            X_te = np.concatenate([X_te_u, te["class_max_conf"]], axis=1) if (X_te_u is not None and te is not None) else None
            X_ex = np.concatenate([X_ex_u, extra["class_max_conf"]], axis=1) if (X_ex_u is not None and extra is not None) else None
            names = u_names + cls_names
    elif feature_set == "raw":
        cls_names = [f"cls_max_conf_{c}" for c in range(tv["class_max_conf"].shape[1])]
        X_tr = np.concatenate([tv["X_tabular"][tr_idx], tv["class_max_conf"][tr_idx]], axis=1)
        X_va = np.concatenate([tv["X_tabular"][va_idx], tv["class_max_conf"][va_idx]], axis=1)
        X_te = np.concatenate([te["X_tabular"], te["class_max_conf"]], axis=1) if te is not None else None
        X_ex = np.concatenate([extra["X_tabular"], extra["class_max_conf"]], axis=1) if extra is not None else None
        names = list(tv["feature_names"]) + cls_names
    elif feature_set == "raw_only":
        X_tr = tv["X_tabular"][tr_idx].copy()
        X_va = tv["X_tabular"][va_idx].copy()
        X_te = te["X_tabular"].copy() if te is not None else None
        X_ex = extra["X_tabular"].copy() if extra is not None else None
        names = list(tv["feature_names"])
    else:
        raise ValueError(f"Unsupported feature_set: {feature_set}")

    return X_tr, X_va, X_te, X_ex, names


def _fit_transform_fold(
    X_tr: np.ndarray,
    X_va: np.ndarray,
    X_te: np.ndarray | None,
    X_ex: np.ndarray | None,
    scaler_mode: str = "quantile",
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Fit imputation + QuantileTransformer (normal) or RobustScaler strictly on X_tr."""
    X_tr = np.asarray(X_tr, dtype=np.float32)
    X_va = np.asarray(X_va, dtype=np.float32)
    d = X_tr.shape[1]

    # Replace +/-inf with NaN, compute per-column train medians
    X_tr_c = np.where(np.isfinite(X_tr), X_tr, np.nan)
    with np.errstate(all="ignore"):
        meds = np.nanmedian(X_tr_c, axis=0)
    meds = np.where(np.isfinite(meds), meds, 0.0).astype(np.float32)

    def _impute(arr: np.ndarray) -> np.ndarray:
        a = np.where(np.isfinite(arr), arr, np.nan).astype(np.float32, copy=True)
        nan_r, nan_c = np.where(np.isnan(a))
        if nan_r.size > 0:
            a[nan_r, nan_c] = meds[nan_c]
        return a

    tr_imp = _impute(X_tr)
    va_imp = _impute(X_va)
    te_imp = _impute(X_te) if X_te is not None else None
    ex_imp = _impute(X_ex) if X_ex is not None else None

    if scaler_mode == "quantile":
        n_q = max(16, min(200, tr_imp.shape[0] // 2))
        qt = QuantileTransformer(
            n_quantiles=n_q,
            output_distribution="normal",
            subsample=min(10000, tr_imp.shape[0]),
            random_state=seed,
        )
        # Small jitter only during fit avoids degenerate quantile steps on discrete features
        rng = np.random.default_rng(seed)
        stds = np.std(tr_imp, axis=0)
        noise = rng.normal(0.0, 1e-5, size=tr_imp.shape).astype(np.float32) * np.maximum(stds, 1e-5)
        qt.fit(tr_imp + noise)

        def _tx(a: np.ndarray) -> np.ndarray:
            return np.clip(qt.transform(a), -4.5, 4.5).astype(np.float32)

    else:
        sc = RobustScaler(quantile_range=(10.0, 90.0))
        sc.fit(tr_imp)

        def _tx(a: np.ndarray) -> np.ndarray:
            return np.clip(sc.transform(a), -5.0, 5.0).astype(np.float32)

    tr_out = _tx(tr_imp)
    va_out = _tx(va_imp)
    te_out = _tx(te_imp) if te_imp is not None else None
    ex_out = _tx(ex_imp) if ex_imp is not None else None
    assert tr_out.shape[1] == d
    return tr_out, va_out, te_out, ex_out


# ---------------------------------------------------------------------------
# Training Loop (Single Fold & 5-Fold Stratified CV)
# ---------------------------------------------------------------------------


def _make_stratified_folds(y: np.ndarray, split_ids: np.ndarray, n_folds: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Stratify K-folds jointly by RF-DETR split (train vs val) and loss quantile bins."""
    n = y.size
    n_bins = max(2, min(8, n // (n_folds * 15)))
    edges = np.quantile(y, np.linspace(0.0, 1.0, n_bins + 1))
    edges[0] -= 1.0
    edges[-1] += 1.0
    loss_bins = np.clip(np.digitize(y, edges[1:-1]), 0, n_bins - 1)
    strata = split_ids.astype(np.int64) * 20 + loss_bins.astype(np.int64)

    # Ensure every stratum has at least n_folds samples; fallback to loss_bins alone if too small
    _, counts = np.unique(strata, return_counts=True)
    if counts.min() < n_folds:
        strata = loss_bins.astype(np.int64)
        _, counts = np.unique(strata, return_counts=True)
        if counts.min() < n_folds:
            strata = np.zeros(n, dtype=np.int64)

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    return [(tr, va) for tr, va in skf.split(np.arange(n), strata)]


def _predict_in_batches(model: nn.Module, X: np.ndarray, device: torch.device, batch_size: int = 512) -> np.ndarray:
    """Return (N, K) predictions from all K TabM heads."""
    model.eval()
    outs: list[np.ndarray] = []
    n = X.shape[0]
    with torch.no_grad():
        for start in range(0, n, batch_size):
            xb = torch.from_numpy(X[start : start + batch_size]).to(device=device, dtype=torch.float32)
            out = model(xb).detach().cpu().numpy()
            outs.append(out)
    return np.concatenate(outs, axis=0).astype(np.float32)


def _train_single_fold(
    fold_idx: int,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    sp_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    sp_va: np.ndarray,
    X_te: np.ndarray | None,
    X_ex: np.ndarray | None,
    device: torch.device,
    args: argparse.Namespace,
) -> dict[str, Any]:
    seed_f = args.seed + fold_idx * 101
    torch.manual_seed(seed_f)
    np.random.seed(seed_f)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed_f)

    n_tr, d = X_tr.shape
    model = TabMPLRModel(
        n_features=d,
        k=args.tabm_k,
        d_block=args.d_block,
        n_blocks=args.n_blocks,
        dropout=args.dropout,
        input_dropout=args.input_dropout,
        n_frequencies=args.n_frequencies,
        d_embedding=args.d_embedding,
        freq_init_scale=args.freq_init_scale,
        plr_lite=not args.plr_full,
        arch=args.tabm_arch,
        r_init_std=args.r_init_std,
    ).to(device)

    criterion = SpearmanBoostLoss(
        w_spearman=args.w_spearman,
        w_pearson=args.w_pearson,
        w_pairwise=args.w_pairwise,
        w_huber=args.w_huber,
        rank_taus=(0.15, 0.50),
        pair_tau=args.pair_tau,
        gap_power=args.gap_power,
        tail_gamma=args.tail_gamma,
    )

    # Do not apply weight decay to PLR frequencies, LayerNorms, biases, or BatchEnsemble adapters
    decay_params, no_decay_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or "bias" in name or "coefficients" in name or "adapter" in name or name.endswith((".r", ".s")):
            no_decay_params.append(p)
        else:
            decay_params.append(p)

    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": args.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=args.lr,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, args.epochs), eta_min=args.lr * 0.02
    )

    # Sample weights: optionally upweight RF-DETR unseen val split (split_id == 1)
    sw_tr = np.where(sp_tr == 1, float(args.val_sample_weight), 1.0).astype(np.float32)

    X_tr_t = torch.from_numpy(X_tr).to(device=device, dtype=torch.float32)
    y_tr_t = torch.from_numpy(y_tr).to(device=device, dtype=torch.float32)
    sw_tr_t = torch.from_numpy(sw_tr).to(device=device, dtype=torch.float32)

    eff_bs = min(n_tr, max(64, int(args.batch_size)))
    val_has_unseen = int(np.sum(sp_va == 1)) >= 12
    val_unseen_mask = sp_va == 1

    best_score = -float("inf")
    best_va_rho_all = -float("inf")
    best_va_rho_unseen = float("nan")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    no_improve = 0

    history_train_loss: list[float] = []
    history_va_rho: list[float] = []
    history_va_rho_unseen: list[float] = []

    rng = np.random.default_rng(seed_f)

    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = rng.permutation(n_tr)
        ep_loss_sum = 0.0
        ep_steps = 0

        for start in range(0, n_tr, eff_bs):
            idx = perm[start : start + eff_bs]
            # Avoid tiny tail batch that destabilizes Soft-Spearman rank variance
            if idx.size < 32 and ep_steps > 0:
                continue
            idx_t = torch.from_numpy(idx).to(device=device, dtype=torch.long)
            xb = X_tr_t[idx_t]
            yb = y_tr_t[idx_t]
            swb = sw_tr_t[idx_t]

            # Subtle feature Gaussian noise during training improves rank generalization
            if args.train_noise > 0.0:
                xb = xb + torch.randn_like(xb) * float(args.train_noise)

            optimizer.zero_grad(set_to_none=True)
            preds = model(xb)
            loss, _ = criterion(preds, yb, sample_weights=swb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            ep_loss_sum += float(loss.item())
            ep_steps += 1

        scheduler.step()
        history_train_loss.append(ep_loss_sum / max(1, ep_steps))

        # Validation Spearman rho (ensemble mean across all K heads)
        va_preds_k = _predict_in_batches(model, X_va, device=device)  # (N_va, K)
        va_pred_mean = va_preds_k.mean(axis=1)
        rho_all = spearmanr_score(y_va, va_pred_mean)
        rho_unseen = spearmanr_score(y_va[val_unseen_mask], va_pred_mean[val_unseen_mask]) if val_has_unseen else float("nan")

        history_va_rho.append(rho_all)
        history_va_rho_unseen.append(rho_unseen)

        if val_has_unseen and math.isfinite(rho_unseen):
            # Prioritize unseen RF-DETR validation Spearman while staying anchored to full fold val
            monitor_score = float(args.val_monitor_blend) * rho_unseen + (1.0 - float(args.val_monitor_blend)) * rho_all
        else:
            monitor_score = rho_all

        if math.isfinite(monitor_score) and monitor_score > best_score + 1e-4:
            best_score = monitor_score
            best_va_rho_all = rho_all
            best_va_rho_unseen = rho_unseen
            best_epoch = epoch
            best_state = {k_n: v.detach().cpu().clone() for k_n, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if args.patience > 0 and no_improve >= args.patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    va_preds_k = _predict_in_batches(model, X_va, device=device)
    te_preds_k = _predict_in_batches(model, X_te, device=device) if X_te is not None else None
    ex_preds_k = _predict_in_batches(model, X_ex, device=device) if X_ex is not None else None

    unseen_str = f" | val_unseen_ρ={best_va_rho_unseen:.4f}" if math.isfinite(best_va_rho_unseen) else ""
    print(
        f"  [Fold {fold_idx + 1}/{args.n_folds}] best_ep={best_epoch:3d}/{len(history_train_loss):3d} "
        f"| oof_ρ={best_va_rho_all:.4f}{unseen_str} | monitor={best_score:.4f}"
    )

    return {
        "best_epoch": best_epoch,
        "epochs_run": len(history_train_loss),
        "best_monitor": best_score,
        "best_va_rho_all": best_va_rho_all,
        "best_va_rho_unseen": best_va_rho_unseen,
        "history_train_loss": history_train_loss,
        "history_va_rho": history_va_rho,
        "history_va_rho_unseen": history_va_rho_unseen,
        "va_preds_k": va_preds_k,
        "te_preds_k": te_preds_k,
        "ex_preds_k": ex_preds_k,
    }


def _plot_tabm_training_overview(
    fold_results: list[dict[str, Any]],
    tv_y: np.ndarray,
    tv_splits: np.ndarray,
    oof_pred: np.ndarray,
    te_y: np.ndarray | None,
    te_pred: np.ndarray | None,
    out_path: Path,
    model_label: str,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(15.8, 11.0), dpi=160)
    ax_loss, ax_rho, ax_oof, ax_te = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    colors = ["#2563eb", "#7c3aed", "#059669", "#ea580c", "#dc2626", "#0891b2", "#4f46e5"]
    for i, fr in enumerate(fold_results):
        col = colors[i % len(colors)]
        eps = np.arange(1, len(fr["history_train_loss"]) + 1)
        ax_loss.plot(eps, fr["history_train_loss"], color=col, linewidth=1.7, label=f"Fold {i+1}")
        ax_rho.plot(
            eps,
            fr["history_va_rho"],
            color=col,
            linewidth=1.8,
            label=f"Fold {i+1} (best ep={fr['best_epoch']}, ρ={fr['best_va_rho_all']:.3f})",
        )
        ax_rho.axvline(fr["best_epoch"], color=col, linestyle=":", alpha=0.35)

    ax_loss.set_title("A. Train Loss (SpearmanBoostLoss) — 5 Folds", fontsize=11, fontweight="bold")
    ax_loss.set_xlabel("Époque")
    ax_loss.set_ylabel("SpearmanBoostLoss")
    ax_loss.grid(True, alpha=0.35)
    ax_loss.legend(loc="upper right", fontsize=8.3)

    ax_rho.set_title("B. Validation Spearman ρ par fold au fil des époques", fontsize=11, fontweight="bold")
    ax_rho.set_xlabel("Époque")
    ax_rho.set_ylabel("Spearman ρ (val)")
    ax_rho.grid(True, alpha=0.35)
    ax_rho.legend(loc="lower right", fontsize=8.0)

    def _ma(ax: Any, yt: np.ndarray, yp: np.ndarray, title: str) -> None:
        v = np.isfinite(yt) & np.isfinite(yp)
        yt_v, yp_v = yt[v], yp[v]
        n = yt_v.size
        w = max(5, min(150, n // 12))
        pct = np.linspace(0.0, 100.0, n)
        ma_o, _ = moving_average_and_std(np.sort(yt_v), window=w)
        ma_p, _ = moving_average_and_std(yt_v[np.argsort(yp_v)], window=w)
        rho = spearmanr_score(yt_v, yp_v)
        ax.plot(pct, ma_o, color="#16a34a", linestyle="--", linewidth=2.1, label="Oracle")
        ax.axhline(float(np.mean(yt_v)), color="#6b7280", linestyle=":", linewidth=1.6, label=f"Aléatoire ({np.mean(yt_v):.2f})")
        ax.plot(pct, ma_p, color="#2563eb", linewidth=2.3, label=f"{model_label} (ρ={rho:.4f})")
        ax.set_title(f"{title} (N={n}, w={w})", fontsize=11, fontweight="bold")
        ax.set_xlabel("Rang trié par loss prédite croissante (%)")
        ax.set_ylabel("Loss RF-DETR réelle (Moving Avg)")
        ax.grid(True, alpha=0.35)
        ax.legend(loc="upper left", fontsize=8.4)

    _ma(ax_oof, tv_y, oof_pred, "C. OOF Train+Val (5-Fold strictement hors-fold)")
    if te_y is not None and te_pred is not None and np.any(np.isfinite(te_y)):
        _ma(ax_te, te_y, te_pred, "D. Test / Pool (non vu) — Ensemble 5-Fold × K têtes")
    else:
        val_m = tv_splits == 1
        if int(val_m.sum()) >= 10:
            _ma(ax_te, tv_y[val_m], oof_pred[val_m], "D. OOF RF-DETR Val (non vu par détecteur)")
        else:
            ax_te.text(0.5, 0.5, "Labels pool absents", ha="center", va="center", transform=ax_te.transAxes)
            ax_te.set_title("D. Test / Pool", fontsize=11, fontweight="bold")

    fig.suptitle(f"Diagnostic 5-Fold — {model_label}", fontsize=13.2, fontweight="bold", y=0.995)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def train_and_evaluate_tabm(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.perf_counter()
    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)

    tv_raw = load_al_npz(args.trainval_npz)
    te_raw = load_al_npz(args.test_npz) if args.test_npz is not None else None
    tv, te = _align_feature_columns(tv_raw, te_raw)

    extra: dict[str, Any] | None = None
    if args.extra_eval_npz is not None and args.extra_eval_npz.is_file():
        extra = _reindex_extra_dataset(tv["feature_names"], load_al_npz(args.extra_eval_npz))

    n_tv = len(tv["image_ids"])
    n_te = len(te["image_ids"]) if te is not None else 0
    n_ex = len(extra["image_ids"]) if extra is not None else 0
    has_test_labels = te is not None and bool(np.all(np.isfinite(te["y_mat"][:, 0])))
    has_extra_labels = extra is not None and bool(np.all(np.isfinite(extra["y_mat"][:, 0])))

    stateless_tv = build_stateless_features(tv) if args.feature_set in ("ultra", "mono42") else None
    stateless_te = build_stateless_features(te) if (te is not None and args.feature_set in ("ultra", "mono42")) else None
    stateless_ex = build_stateless_features(extra) if (extra is not None and args.feature_set in ("ultra", "mono42")) else None

    use_full_fit = bool(getattr(args, "full_fit", False))
    n_ff_seeds = max(1, int(getattr(args, "full_fit_seeds", 5)))
    n_effective_folds = n_ff_seeds if use_full_fit else args.n_folds
    mode_tag = (
        f"Full-Fit 100% train+val, {n_ff_seeds}×K={args.tabm_k}, {args.full_fit_epochs}ep"
        if use_full_fit
        else f"{args.n_folds}-Fold Spearman+Pearson"
    )
    model_label = f"TabM({args.tabm_arch})+PLR ({mode_tag})"
    print("========================================================================")
    print(f" {model_label} Loss Predictor")
    print("========================================================================")
    print(
        f"[init] train+val={n_tv} (train={int(np.sum(tv['split_ids']==0))}, val={int(np.sum(tv['split_ids']==1))})"
        f" | pool={n_te} | extra_eval={n_ex} | device={device}"
    )
    print(
        f"[init] mode={'FULL-FIT (no val, ' + str(n_ff_seeds) + ' seeds + SWA)' if use_full_fit else f'{args.n_folds}-Fold CV'} "
        f"| features={args.feature_set} | scaler={args.scaler} "
        f"| PLR(F={args.n_frequencies}, E={args.d_embedding}, lite={not args.plr_full}) "
        f"| d_block={args.d_block}x{args.n_blocks} | K={args.tabm_k} | dropout={args.dropout}/{args.input_dropout}"
    )
    print(
        f"[init] SpearmanPearsonLoss(w_sp={args.w_spearman}, w_pr={args.w_pearson}, w_pair={args.w_pairwise}, "
        f"w_huber={args.w_huber}, tail_gamma={args.tail_gamma}, val_w={args.val_sample_weight}) "
        f"| lr={args.lr} | wd={args.weight_decay} | ep={args.full_fit_epochs if use_full_fit else args.epochs}"
    )

    y_tv = tv["y_mat"][:, 0].astype(np.float32)
    sp_tv = tv["split_ids"].astype(np.int64)

    oof_preds_k = np.full((n_tv, args.tabm_k), np.nan, dtype=np.float32)
    tv_fullfit_preds: list[np.ndarray] = []
    te_fold_preds: list[np.ndarray] = []
    ex_fold_preds: list[np.ndarray] = []
    fold_results: list[dict[str, Any]] = []
    num_features_used = 0

    if use_full_fit:
        all_idx = np.arange(n_tv, dtype=np.int64)
        X_tr_raw, _, X_te_raw, X_ex_raw, feat_names = _build_fold_feature_matrices(
            tv=tv,
            te=te,
            extra=extra,
            tr_idx=all_idx,
            va_idx=all_idx[:1],
            feature_set=args.feature_set,
            stateless_tv=stateless_tv,
            stateless_te=stateless_te,
            stateless_ex=stateless_ex,
        )
        num_features_used = len(feat_names)

        ff_epochs = max(1, int(args.full_fit_epochs))
        ff_colsample = float(getattr(args, "full_fit_colsample", 0.75))
        swa_start = max(1, int(round(ff_epochs * 0.65)))
        warmup_ep = min(3, max(1, ff_epochs // 6))
        sw_tr = np.where(sp_tv == 1, float(args.val_sample_weight), 1.0).astype(np.float32)
        y_tr_t = torch.from_numpy(y_tv).to(device=device, dtype=torch.float32)
        sw_tr_t = torch.from_numpy(sw_tr).to(device=device, dtype=torch.float32)
        eff_bs = min(n_tv, max(64, int(args.batch_size)))

        X_tr_all, _, X_te_all, X_ex_all = _fit_transform_fold(
            X_tr_raw,
            X_tr_raw[:1],
            X_te_raw,
            X_ex_raw,
            scaler_mode=args.scaler,
            seed=args.seed,
        )
        d_total = X_tr_all.shape[1]

        for s_i in range(n_ff_seeds):
            seed_s = args.seed + s_i * 137
            torch.manual_seed(seed_s)
            np.random.seed(seed_s)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed_s)
            rng = np.random.default_rng(seed_s)

            if 0.0 < ff_colsample < 1.0:
                cols = np.sort(rng.choice(d_total, size=max(16, int(round(d_total * ff_colsample))), replace=False))
            else:
                cols = np.arange(d_total, dtype=np.int64)

            X_tr = X_tr_all[:, cols]
            X_te = X_te_all[:, cols] if X_te_all is not None else None
            X_ex = X_ex_all[:, cols] if X_ex_all is not None else None
            X_tr_t = torch.from_numpy(X_tr).to(device=device, dtype=torch.float32)

            model = TabMPLRModel(
                n_features=X_tr.shape[1],
                k=args.tabm_k,
                d_block=args.d_block,
                n_blocks=args.n_blocks,
                dropout=args.dropout,
                input_dropout=args.input_dropout,
                n_frequencies=args.n_frequencies,
                d_embedding=args.d_embedding,
                freq_init_scale=args.freq_init_scale,
                plr_lite=not args.plr_full,
                arch=args.tabm_arch,
                r_init_std=args.r_init_std,
            ).to(device)
            criterion = SpearmanBoostLoss(
                w_spearman=args.w_spearman,
                w_pearson=args.w_pearson,
                w_pairwise=args.w_pairwise,
                w_huber=args.w_huber,
                rank_taus=(0.15, 0.50),
                pair_tau=args.pair_tau,
                gap_power=args.gap_power,
                tail_gamma=args.tail_gamma,
            )
            decay_params, no_decay_params = [], []
            for name, p in model.named_parameters():
                if not p.requires_grad:
                    continue
                if p.ndim <= 1 or "bias" in name or "coefficients" in name or "adapter" in name or name.endswith((".r", ".s")):
                    no_decay_params.append(p)
                else:
                    decay_params.append(p)
            optimizer = torch.optim.AdamW(
                [
                    {"params": decay_params, "weight_decay": args.weight_decay},
                    {"params": no_decay_params, "weight_decay": 0.0},
                ],
                lr=args.lr,
            )

            def _lr_lambda(ep_idx: int) -> float:
                ep1 = ep_idx + 1
                if ep1 <= warmup_ep:
                    return max(0.15, float(ep1) / float(warmup_ep))
                prog = float(ep1 - warmup_ep) / float(max(1, ff_epochs - warmup_ep))
                return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

            hist_loss: list[float] = []
            hist_in_rho: list[float] = []
            swa_state: dict[str, torch.Tensor] | None = None
            swa_count = 0

            for ep in range(1, ff_epochs + 1):
                model.train()
                perm = rng.permutation(n_tv)
                ep_sum = 0.0
                ep_steps = 0
                for start in range(0, n_tv, eff_bs):
                    idx = perm[start : start + eff_bs]
                    if idx.size < 32 and ep_steps > 0:
                        continue
                    idx_t = torch.from_numpy(idx).to(device=device, dtype=torch.long)
                    xb = X_tr_t[idx_t]
                    yb = y_tr_t[idx_t]
                    swb = sw_tr_t[idx_t]
                    if args.train_noise > 0.0:
                        xb = xb + torch.randn_like(xb) * float(args.train_noise)
                    optimizer.zero_grad(set_to_none=True)
                    preds = model(xb)
                    loss, _ = criterion(preds, yb, sample_weights=swb)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()
                    ep_sum += float(loss.item())
                    ep_steps += 1
                scheduler.step()
                hist_loss.append(ep_sum / max(1, ep_steps))

                # SWA weight averaging across the damped cosine tail stabilizes generalization without validation
                if ep >= swa_start:
                    if swa_state is None:
                        swa_state = {k_n: v.detach().clone().float() for k_n, v in model.state_dict().items()}
                    else:
                        for k_n, v in model.state_dict().items():
                            swa_state[k_n] += v.detach().float()
                    swa_count += 1

                tr_p = _predict_in_batches(model, X_tr, device=device).mean(axis=1)
                hist_in_rho.append(spearmanr_score(y_tv, tr_p))

            if swa_state is not None and swa_count > 0:
                avg_state = {k_n: (v / float(swa_count)).to(dtype=model.state_dict()[k_n].dtype) for k_n, v in swa_state.items()}
                model.load_state_dict(avg_state)

            tv_preds_k = _predict_in_batches(model, X_tr, device=device)
            te_preds_k = _predict_in_batches(model, X_te, device=device) if X_te is not None else None
            ex_preds_k = _predict_in_batches(model, X_ex, device=device) if X_ex is not None else None

            tv_fullfit_preds.append(tv_preds_k)
            if te_preds_k is not None:
                te_fold_preds.append(te_preds_k)
            if ex_preds_k is not None:
                ex_fold_preds.append(ex_preds_k)

            in_rho = spearmanr_score(y_tv, tv_preds_k.mean(axis=1))
            in_r = pearsonr_numpy(y_tv, tv_preds_k.mean(axis=1))
            print(
                f"  [Full-Fit {s_i + 1}/{n_ff_seeds}] epochs={ff_epochs} (SWA last {swa_count}ep) "
                f"| train_loss={hist_loss[-1]:.4f} | in-sample ρ={in_rho:.4f}, r={in_r:.4f}"
            )
            fold_results.append(
                {
                    "best_epoch": ff_epochs,
                    "epochs_run": ff_epochs,
                    "best_monitor": in_rho,
                    "best_va_rho_all": in_rho,
                    "best_va_rho_unseen": float("nan"),
                    "history_train_loss": hist_loss,
                    "history_va_rho": hist_in_rho,
                    "history_va_rho_unseen": [],
                    "va_preds_k": tv_preds_k,
                    "te_preds_k": te_preds_k,
                    "ex_preds_k": ex_preds_k,
                }
            )
    else:
        folds = _make_stratified_folds(y_tv, sp_tv, n_folds=args.n_folds, seed=args.seed)
        for f_i, (tr_idx, va_idx) in enumerate(folds):
            X_tr_raw, X_va_raw, X_te_raw, X_ex_raw, feat_names = _build_fold_feature_matrices(
                tv=tv,
                te=te,
                extra=extra,
                tr_idx=tr_idx,
                va_idx=va_idx,
                feature_set=args.feature_set,
                stateless_tv=stateless_tv,
                stateless_te=stateless_te,
                stateless_ex=stateless_ex,
            )
            num_features_used = len(feat_names)
            X_tr, X_va, X_te, X_ex = _fit_transform_fold(
                X_tr_raw,
                X_va_raw,
                X_te_raw,
                X_ex_raw,
                scaler_mode=args.scaler,
                seed=args.seed + f_i * 17,
            )
            fr = _train_single_fold(
                fold_idx=f_i,
                X_tr=X_tr,
                y_tr=y_tv[tr_idx],
                sp_tr=sp_tv[tr_idx],
                X_va=X_va,
                y_va=y_tv[va_idx],
                sp_va=sp_tv[va_idx],
                X_te=X_te,
                X_ex=X_ex,
                device=device,
                args=args,
            )
            oof_preds_k[va_idx] = fr["va_preds_k"]
            if fr["te_preds_k"] is not None:
                te_fold_preds.append(fr["te_preds_k"])
            if fr["ex_preds_k"] is not None:
                ex_fold_preds.append(fr["ex_preds_k"])
            fold_results.append(fr)

    # Aggregate ensemble predictions + calibrated quantiles across folds x K heads
    def _agg_heads(mat_nk: np.ndarray) -> dict[str, np.ndarray]:
        return {
            "pred": np.mean(mat_nk, axis=1).astype(np.float32),
            "std": np.std(mat_nk, axis=1).astype(np.float32),
            "q10": np.quantile(mat_nk, 0.10, axis=1).astype(np.float32),
            "q50": np.quantile(mat_nk, 0.50, axis=1).astype(np.float32),
            "q90": np.quantile(mat_nk, 0.90, axis=1).astype(np.float32),
        }

    oof_agg = _agg_heads(np.concatenate(tv_fullfit_preds, axis=1) if (use_full_fit and tv_fullfit_preds) else oof_preds_k)
    te_agg = _agg_heads(np.concatenate(te_fold_preds, axis=1)) if te_fold_preds else None  # (N_te, n_fits*K)
    ex_agg = _agg_heads(np.concatenate(ex_fold_preds, axis=1)) if ex_fold_preds else None  # (N_ex, n_fits*K)

    def _to_pred_mat(pred_1d: np.ndarray) -> np.ndarray:
        m = np.full((pred_1d.shape[0], 4), np.nan, dtype=np.float32)
        m[:, 0] = pred_1d
        return m

    # Save OOF, Pool (test_predictions), Extra Eval, and Combined All Data
    oof_pred_mat = _to_pred_mat(oof_agg["pred"])
    _save_predictions_bundle(
        out_npz=args.out_dir / "oof_predictions.npz",
        out_csv=args.out_dir / "oof_predictions.csv",
        image_ids=tv["image_ids"],
        splits=tv["splits_str"],
        pred_mat=oof_pred_mat,
        pred_std=oof_agg["std"],
        q10=oof_agg["q10"],
        q50=oof_agg["q50"],
        q90=oof_agg["q90"],
        y_mat=tv["y_mat"],
    )

    te_pred_mat = None
    if te is not None and te_agg is not None:
        te_pred_mat = _to_pred_mat(te_agg["pred"])
        _save_predictions_bundle(
            out_npz=args.out_dir / "test_predictions.npz",
            out_csv=args.out_dir / "test_predictions.csv",
            image_ids=te["image_ids"],
            splits=te["splits_str"],
            pred_mat=te_pred_mat,
            pred_std=te_agg["std"],
            q10=te_agg["q10"],
            q50=te_agg["q50"],
            q90=te_agg["q90"],
            y_mat=te["y_mat"],
        )

    ex_pred_mat = None
    if extra is not None and ex_agg is not None:
        ex_pred_mat = _to_pred_mat(ex_agg["pred"])
        _save_predictions_bundle(
            out_npz=args.out_dir / "extra_eval_predictions.npz",
            out_csv=args.out_dir / "extra_eval_predictions.csv",
            image_ids=extra["image_ids"],
            splits=["extra_test"] * n_ex,
            pred_mat=ex_pred_mat,
            pred_std=ex_agg["std"],
            q10=ex_agg["q10"],
            q50=ex_agg["q50"],
            q90=ex_agg["q90"],
            y_mat=extra["y_mat"],
        )

    # Combine all splits cleanly
    all_ids = list(tv["image_ids"])
    all_splits = list(tv["splits_str"])
    all_pmats = [oof_pred_mat]
    all_stds = [oof_agg["std"]]
    all_q10s = [oof_agg["q10"]]
    all_q50s = [oof_agg["q50"]]
    all_q90s = [oof_agg["q90"]]
    all_ymats = [tv["y_mat"]]
    seen = set(all_ids)

    if te is not None and te_agg is not None and te_pred_mat is not None:
        keep = [i for i, iid in enumerate(te["image_ids"]) if iid not in seen]
        if keep:
            all_ids.extend([te["image_ids"][i] for i in keep])
            all_splits.extend([te["splits_str"][i] for i in keep])
            all_pmats.append(te_pred_mat[keep])
            all_stds.append(te_agg["std"][keep])
            all_q10s.append(te_agg["q10"][keep])
            all_q50s.append(te_agg["q50"][keep])
            all_q90s.append(te_agg["q90"][keep])
            all_ymats.append(te["y_mat"][keep])
            seen.update(te["image_ids"][i] for i in keep)

    if extra is not None and ex_agg is not None and ex_pred_mat is not None:
        keep = [i for i, iid in enumerate(extra["image_ids"]) if iid not in seen]
        if keep:
            all_ids.extend([extra["image_ids"][i] for i in keep])
            all_splits.extend(["extra_test"] * len(keep))
            all_pmats.append(ex_pred_mat[keep])
            all_stds.append(ex_agg["std"][keep])
            all_q10s.append(ex_agg["q10"][keep])
            all_q50s.append(ex_agg["q50"][keep])
            all_q90s.append(ex_agg["q90"][keep])
            all_ymats.append(extra["y_mat"][keep])

    all_pmat = np.concatenate(all_pmats, axis=0)
    all_ymat = np.concatenate(all_ymats, axis=0)
    _save_predictions_bundle(
        out_npz=args.out_dir / "all_data_predictions.npz",
        out_csv=args.out_dir / "all_data_predictions.csv",
        image_ids=all_ids,
        splits=all_splits,
        pred_mat=all_pmat,
        pred_std=np.concatenate(all_stds, axis=0),
        q10=np.concatenate(all_q10s, axis=0),
        q50=np.concatenate(all_q50s, axis=0),
        q90=np.concatenate(all_q90s, axis=0),
        y_mat=all_ymat,
    )

    # Metrics
    oof_metrics = compute_prediction_metrics(y_true=y_tv, y_pred=oof_agg["pred"], y_true_mat=tv["y_mat"], y_pred_mat=oof_pred_mat)
    val_mask = sp_tv == 1
    oof_val_metrics = (
        compute_prediction_metrics(y_true=y_tv[val_mask], y_pred=oof_agg["pred"][val_mask])
        if int(val_mask.sum()) >= 5
        else {}
    )
    test_metrics = (
        compute_prediction_metrics(
            y_true=te["y_mat"][:, 0],
            y_pred=te_agg["pred"],
            img_precision=te.get("img_precision_at_025"),
            img_f1=te.get("img_f1_at_025"),
        )
        if (te is not None and te_agg is not None and has_test_labels)
        else {}
    )
    extra_metrics = (
        compute_prediction_metrics(
            y_true=extra["y_mat"][:, 0],
            y_pred=ex_agg["pred"],
            img_precision=extra.get("img_precision_at_025"),
            img_f1=extra.get("img_f1_at_025"),
        )
        if (extra is not None and ex_agg is not None and has_extra_labels)
        else {}
    )

    # Plots
    _plot_tabm_training_overview(
        fold_results=fold_results,
        tv_y=y_tv,
        tv_splits=sp_tv,
        oof_pred=oof_agg["pred"],
        te_y=te["y_mat"][:, 0] if (te is not None and has_test_labels) else None,
        te_pred=te_agg["pred"] if te_agg is not None else None,
        out_path=args.out_dir / "tabm_training_overview.png",
        model_label=model_label,
    )
    plot_all_data_moving_average(
        y_true=all_ymat[:, 0],
        y_pred=all_pmat[:, 0],
        splits=all_splits,
        out_path=args.out_dir / "moving_average_sorted_all_data.png",
        title_prefix=f"{model_label} — Toutes les données",
        window=args.ma_window,
    )
    if te is not None and te_agg is not None and has_test_labels:
        plot_moving_average_sorted(
            y_true=te["y_mat"][:, 0],
            y_pred=te_agg["pred"],
            out_path=args.out_dir / "moving_average_sorted_test.png",
            title_prefix=f"{model_label} — Test / Pool (non vu)",
            window=args.ma_window,
        )
        plot_pred_vs_true_loss_highlight(
            y_true=te["y_mat"][:, 0],
            y_pred=te_agg["pred"],
            out_path=args.out_dir / "pred_vs_true_loss_highlight.png",
            q10=te_agg["q10"],
            q90=te_agg["q90"],
            model_label=model_label,
            split_label="Test / Pool (non vu)",
            top_k=100,
        )
    if extra is not None and ex_agg is not None and has_extra_labels:
        plot_pred_vs_true_loss_highlight(
            y_true=extra["y_mat"][:, 0],
            y_pred=ex_agg["pred"],
            out_path=args.out_dir / "pred_vs_true_loss_highlight_extra_eval.png",
            q10=ex_agg["q10"],
            q90=ex_agg["q90"],
            model_label=model_label,
            split_label="Frozen Test (éval indépendante)",
            top_k=100,
        )

    elapsed = time.perf_counter() - t0
    summary = {
        "model": model_label,
        "arch": args.tabm_arch,
        "n_folds": args.n_folds,
        "tabm_k": args.tabm_k,
        "total_ensemble_heads": args.n_folds * args.tabm_k,
        "feature_set": args.feature_set,
        "num_features": num_features_used,
        "scaler": args.scaler,
        "plr": {
            "n_frequencies": args.n_frequencies,
            "d_embedding": args.d_embedding,
            "lite": not args.plr_full,
        },
        "loss_weights": {
            "w_spearman": args.w_spearman,
            "w_pairwise": args.w_pairwise,
            "w_huber": args.w_huber,
            "tail_gamma": args.tail_gamma,
            "val_sample_weight": args.val_sample_weight,
        },
        "elapsed_sec": elapsed,
        "oof_metrics": oof_metrics,
        "oof_val_metrics": oof_val_metrics,
        "test_evaluation": test_metrics,
        "extra_eval_evaluation": extra_metrics,
    }
    (args.out_dir / "history_and_metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # Update iterative benchmark CSV (performances_*.csv)
    if not args.no_metrics_csv and args.metrics_csv is not None:
        predictor_row: dict[str, Any] = {
            "predictor_oof_spearman_total": oof_metrics.get("spearman_total", float("nan")),
            "predictor_oof_spearman_yolo_val": oof_val_metrics.get("spearman_total", float("nan")),
            "predictor_oof_ndcg20_yolo_val": oof_val_metrics.get("ndcg20_total", float("nan")),
        }
        if test_metrics and "spearman_total" in test_metrics:
            t50 = test_metrics["top50"]
            t100 = test_metrics["top100"]
            t200 = test_metrics["top200"]
            t500 = test_metrics["top500"]
            predictor_row.update(
                {
                    "predictor_test_spearman_total": test_metrics["spearman_total"],
                    "predictor_test_spearman_box": test_metrics.get("spearman_box", float("nan")),
                    "predictor_test_spearman_cls": test_metrics.get("spearman_cls", float("nan")),
                    "predictor_test_spearman_dfl": test_metrics.get("spearman_dfl", float("nan")),
                    "predictor_test_pearson_total": test_metrics["pearson_total"],
                    "predictor_test_kendall_total": test_metrics["kendall_total"],
                    "predictor_test_ndcg20": test_metrics["ndcg20_total"],
                    "predictor_test_top10_lift": test_metrics["top10_lift"],
                    "predictor_test_top10_oracle_ratio": test_metrics["top10_oracle_capture_ratio"],
                    "predictor_test_top20_oracle_ratio": test_metrics["top20_oracle_capture_ratio"],
                    "predictor_test_top50_mean_loss": t50["mean_loss"],
                    "predictor_test_top100_mean_loss": t100["mean_loss"],
                    "predictor_test_top200_mean_loss": t200["mean_loss"],
                    "predictor_test_top500_mean_loss": t500["mean_loss"],
                    "predictor_test_top50_precision": t50["precision_at_k"],
                    "predictor_test_top100_precision": t100["precision_at_k"],
                    "predictor_test_top200_precision": t200["precision_at_k"],
                    "predictor_test_top500_precision": t500["precision_at_k"],
                    "predictor_test_top50_in_top10pct": t50["in_true_top10pct"],
                    "predictor_test_top100_in_top10pct": t100["in_true_top10pct"],
                    "predictor_test_top200_in_top10pct": t200["in_true_top10pct"],
                    "predictor_test_top500_in_top10pct": t500["in_true_top10pct"],
                    "predictor_test_top50_oracle_ratio": t50["oracle_ratio"],
                    "predictor_test_top100_oracle_ratio": t100["oracle_ratio"],
                    "predictor_test_top200_oracle_ratio": t200["oracle_ratio"],
                    "predictor_test_top500_oracle_ratio": t500["oracle_ratio"],
                    "predictor_test_top100_det_precision": t100["det_precision"],
                    "predictor_test_top200_det_precision": t200["det_precision"],
                    "predictor_test_top500_det_precision": t500["det_precision"],
                    "predictor_test_top100_det_f1": t100["det_f1"],
                    "predictor_test_top200_det_f1": t200["det_f1"],
                    "predictor_test_top500_det_f1": t500["det_f1"],
                }
            )
        fallback_meta: dict[str, Any] = {}
        if te is not None and isinstance(te.get("metadata"), dict):
            te_meta = te["metadata"]
            if isinstance(te_meta.get("evaluation_metrics"), dict):
                fallback_meta.update(te_meta["evaluation_metrics"])
            for k in ("weights", "imgsz", "use_tta"):
                if k in te_meta:
                    fallback_meta[k] = te_meta[k]
        run_id, action = update_or_append_predictor_metrics(
            csv_path=args.metrics_csv,
            test_npz_resolved=str(args.test_npz.resolve()) if args.test_npz is not None else None,
            predictor_metrics=predictor_row,
            fallback_row_meta=fallback_meta or None,
        )
        print(f"Metrics CSV ({action:7s}):     run #{run_id} -> {args.metrics_csv.resolve()}")

    print(f"\n=== {model_label} Summary ===")
    print(f"Elapsed:       {elapsed:.1f}s | Ensemble: {n_effective_folds} fit(s) x K={args.tabm_k} = {n_effective_folds * args.tabm_k} heads")
    tv_lbl = "In-sample TV" if use_full_fit else "OOF Train+Val"
    print(
        f"{tv_lbl:14s}: Spearman ρ={oof_metrics.get('spearman_total', float('nan')):.4f} "
        f"| Kendall τ={oof_metrics.get('kendall_total', float('nan')):.4f} "
        f"| NDCG@20%={oof_metrics.get('ndcg20_total', float('nan')):.4f}"
    )
    if oof_val_metrics:
        print(
            f"OOF Val split: Spearman ρ={oof_val_metrics.get('spearman_total', float('nan')):.4f} "
            f"| NDCG@20%={oof_val_metrics.get('ndcg20_total', float('nan')):.4f}"
        )
    if test_metrics:
        t100 = test_metrics.get("top100", {})
        print(
            f"Pool (non vu): Spearman ρ={test_metrics.get('spearman_total', float('nan')):.4f} "
            f"| Kendall τ={test_metrics.get('kendall_total', float('nan')):.4f} "
            f"| Pearson r={test_metrics.get('pearson_total', float('nan')):.4f} "
            f"| NDCG@20%={test_metrics.get('ndcg20_total', float('nan')):.4f} "
            f"| Top-100={t100.get('mean_loss', float('nan')):.3f} (in T10%={t100.get('in_true_top10pct', 0)*100:.0f}%)"
        )
    if extra_metrics:
        print(
            f"Frozen Test:   Spearman ρ={extra_metrics.get('spearman_total', float('nan')):.4f} "
            f"| NDCG@20%={extra_metrics.get('ndcg20_total', float('nan')):.4f}"
        )
    print(f"Saved outputs: {args.out_dir.resolve()}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train 5-Fold TabM + PLR Loss Predictor with specialized SpearmanBoostLoss."
    )
    parser.add_argument("--trainval-npz", type=Path, required=True)
    parser.add_argument("--test-npz", type=Path, default=None)
    parser.add_argument("--extra-eval-npz", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/rf_detr/lp_tabm_plr"))
    parser.add_argument("--feature-set", type=str, default="ultra", choices=["ultra", "raw", "raw_only", "mono42"])
    parser.add_argument("--scaler", type=str, default="quantile", choices=["quantile", "robust"])

    # K-Fold & training
    parser.add_argument("--full-fit", action="store_true", help="Full-Fit on 100% of train+val with NO validation split")
    parser.add_argument("--full-fit-epochs", type=int, default=18, help="Fixed epoch budget per seed when --full-fit is enabled (default: 18)")
    parser.add_argument("--full-fit-seeds", type=int, default=8, help="Number of independent full-fit TabM trunks (each K=32 heads) ensembled in --full-fit mode (default: 8)")
    parser.add_argument("--full-fit-colsample", type=float, default=0.75, help="Feature subsampling fraction per seed in --full-fit mode for ensemble diversity (default: 0.75)")
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=220)
    parser.add_argument("--patience", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--weight-decay", type=float, default=3e-3)
    parser.add_argument("--train-noise", type=float, default=0.04)
    parser.add_argument("--val-sample-weight", type=float, default=1.75)
    parser.add_argument("--val-monitor-blend", type=float, default=0.55)

    # TabM + PLR architecture
    parser.add_argument("--tabm-arch", type=str, default="tabm_mini", choices=["tabm_mini", "tabm"])
    parser.add_argument("--tabm-k", type=int, default=32)
    parser.add_argument("--d-block", type=int, default=256)
    parser.add_argument("--n-blocks", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--input-dropout", type=float, default=0.12)
    parser.add_argument("--n-frequencies", type=int, default=16)
    parser.add_argument("--d-embedding", type=int, default=8)
    parser.add_argument("--freq-init-scale", type=float, default=0.10)
    parser.add_argument("--plr-full", action="store_true", help="Use full per-feature PLR projection instead of PLR-Lite")
    parser.add_argument("--r-init-std", type=float, default=0.10)

    # Spearman + Pearson BoostLoss weights
    parser.add_argument("--w-spearman", type=float, default=1.0)
    parser.add_argument("--w-pearson", type=float, default=0.85)
    parser.add_argument("--w-pairwise", type=float, default=0.55)
    parser.add_argument("--w-huber", type=float, default=0.25)
    parser.add_argument("--pair-tau", type=float, default=0.25)
    parser.add_argument("--gap-power", type=float, default=0.65)
    parser.add_argument("--tail-gamma", type=float, default=1.25)

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ma-window", type=int, default=None)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--metrics-csv", type=Path, default=None)
    parser.add_argument("--no-metrics-csv", action="store_true")
    args = parser.parse_args()

    train_and_evaluate_tabm(args)


if __name__ == "__main__":
    main()

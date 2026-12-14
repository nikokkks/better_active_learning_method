#!/usr/bin/env python3
"""Shift-Proof Deep Learning Loss Predictor for RF-DETR Active Learning (trained on train+val .npz).

Default Architecture (`--arch shift_proof_ens`, ENS_C_LSE):
  - Strictly fold-internal Ultra-V2 feature engineering (zero leakage, zero extra extraction):
    Base 171 + G1 (anatomy interactions) + G2 (soft kNN on P5/HS, LOO) + G3 (Shrinkage Mahalanobis
    OOD & prototypes) + G4 (VOC confusion pairs) + G5 (duplicate ratios & geometric Flip×Scale TTA)
    + G7 (Physics × Latent OOD interactions) + curated `Mono42` monotonic risk features.
  - 5 complementary shift-proof families fused via tail-preserving `LogSumExp(beta=1.5)`:
    1. `PhysicsPrior` (0-param 6-pillar SetCriterion/TTA/HS-OOD prior)
    2. `MonotonicRankNet` (w_j >= 0 via softplus -> immune to AL covariate-shift sign-flips)
    3. `ResidualPriorMLP` (48h compact Residual MLP anchored to PhysicsPrior on Mono42)
    4. `LapKRR_Win` (Winsorized y^1.0 Laplacian Kernel Ridge on unseen val over Mono42)
    5. `LinearRanker` (regularized linear ranker over all Ultra-V2 features)
  - Objective: Pure upper-tail ranking `0.60 * LambdaNDCG(y^1.5) + 0.40 * ListMLE_Top35`.
  - Checkpoint selection: `MA5(-LambdaLoss_Pow15)` computed strictly on unseen `val` split.

Legacy Architecture (`--arch legacy_bignet`):
  - Multi-branch `YOLOLossPredictorNet` (P3/P4/P5/HS + Tabular + Class Profile) + `TopHeavy` loss.

Usage:
    python scripts/RF_DETR/active_learning/train_loss_predictor.py \
        --trainval-npz data/al_features_rf_detr_trainval.npz \
        --test-npz data/al_features_rf_detr_test_eval.npz \
        --arch shift_proof_ens --epochs 160 --n-folds 5 --out-dir runs/rf_detr/loss_predictor
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from scripts.RF_DETR.active_learning.metrics_logger import (
        DEFAULT_METRICS_CSV,
        kendalltau_b_numpy,
        pearsonr_numpy,
        top_k_capture_metrics,
        top_n_capture_metrics,
        update_or_append_predictor_metrics,
    )
    from scripts.RF_DETR.active_learning.shift_proof_models import (
        MONOTONIC_RISK_FEATURES,
        LinearRankerNet,
        MonotonicRiskNet,
        ResidualPriorNet,
        SplitAwareChampRankLoss,
        build_stateless_features,
        build_ultra_features_per_fold,
        compute_physics_prior,
        fit_predict_laplacian_krr,
        fuse_predictions,
        loss_lambda_ndcg,
    )
except ImportError:
    from metrics_logger import (
        DEFAULT_METRICS_CSV,
        kendalltau_b_numpy,
        pearsonr_numpy,
        top_k_capture_metrics,
        top_n_capture_metrics,
        update_or_append_predictor_metrics,
    )
    from shift_proof_models import (
        MONOTONIC_RISK_FEATURES,
        LinearRankerNet,
        MonotonicRiskNet,
        ResidualPriorNet,
        SplitAwareChampRankLoss,
        build_stateless_features,
        build_ultra_features_per_fold,
        compute_physics_prior,
        fit_predict_laplacian_krr,
        fuse_predictions,
        loss_lambda_ndcg,
    )

EPS = 1e-8


# ---------------------------------------------------------------------------
# Rank correlation & Moving Average utilities (exact, zero scipy dependency)
# ---------------------------------------------------------------------------


def _average_ranks(x: np.ndarray) -> np.ndarray:
    """Compute 1-based average ranks with proper tie handling."""
    x = np.asarray(x, dtype=np.float64)
    n = x.size
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    sorted_x = x[order]

    i = 0
    while i < n:
        j = i
        while j + 1 < n and sorted_x[j + 1] == sorted_x[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    return ranks


def spearmanr_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Exact Spearman rank correlation coefficient rho (handles ties & NaNs)."""
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    valid = np.isfinite(yt) & np.isfinite(yp)
    yt, yp = yt[valid], yp[valid]
    if yt.size < 3:
        return float("nan")
    if np.std(yt) < EPS or np.std(yp) < EPS:
        return 0.0

    rt = _average_ranks(yt)
    rp = _average_ranks(yp)
    rt -= rt.mean()
    rp -= rp.mean()
    denom = math.sqrt(float(np.sum(rt * rt) * np.sum(rp * rp)))
    if denom < EPS:
        return 0.0
    return float(np.sum(rt * rp) / denom)


def ndcg_at_frac(y_true: np.ndarray, y_pred: np.ndarray, frac: float = 0.20) -> float:
    """Linear-gain NDCG@top-frac (no log compression -> emphasizes extreme losses)."""
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    valid = np.isfinite(yt) & np.isfinite(yp)
    yt, yp = yt[valid], yp[valid]
    n = yt.size
    if n < 3:
        return float("nan")
    k = max(2, int(round(frac * n)))
    gains = np.maximum(yt, 0.0)
    discounts = 1.0 / np.log2(np.arange(2, k + 2, dtype=np.float64))
    ord_p = np.argsort(-yp)[:k]
    ord_t = np.argsort(-yt)[:k]
    dcg = float(np.sum(gains[ord_p] * discounts))
    idcg = float(np.sum(gains[ord_t] * discounts))
    return dcg / max(idcg, EPS)


def moving_average_and_std(values: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    """Centered sliding-window moving average & std with adaptive edge windows."""
    vals = np.asarray(values, dtype=np.float64)
    n = vals.size
    w = max(1, min(int(window), n))
    half_left = w // 2
    half_right = w - half_left

    ma = np.empty(n, dtype=np.float64)
    sd = np.empty(n, dtype=np.float64)
    for i in range(n):
        lo = max(0, i - half_left)
        hi = min(n, i + half_right)
        seg = vals[lo:hi]
        ma[i] = float(np.mean(seg))
        sd[i] = float(np.std(seg))
    return ma, sd


# ---------------------------------------------------------------------------
# Feature preprocessing (fit strictly on train fold -> transform val/test)
# ---------------------------------------------------------------------------


class RobustFeatureScaler:
    """Standardize tabular features with smooth asinh tail preservation & L2-normalize embeddings."""

    def __init__(self, clip_val: float = 10.0, use_asinh: bool = True) -> None:
        self.clip_val = clip_val
        self.use_asinh = use_asinh
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def fit(self, x_tab: np.ndarray) -> RobustFeatureScaler:
        clean = np.nan_to_num(x_tab, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        self.mean_ = clean.mean(axis=0, keepdims=True)
        std = clean.std(axis=0, keepdims=True)
        self.std_ = np.where(std < 1e-6, 1.0, std).astype(np.float32)
        return self

    def transform_tabular(self, x_tab: np.ndarray) -> np.ndarray:
        assert self.mean_ is not None and self.std_ is not None
        clean = np.nan_to_num(x_tab, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        z = (clean - self.mean_) / self.std_
        if self.use_asinh:
            # Smoothly preserves extreme upper-tail ordering without hard-clipping outliers
            return (2.0 * np.arcsinh(z / 2.0)).astype(np.float32)
        return np.clip(z, -self.clip_val, self.clip_val).astype(np.float32)

    @staticmethod
    def normalize_embedding(emb: np.ndarray) -> np.ndarray:
        clean = np.nan_to_num(emb, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        norms = np.linalg.norm(clean, axis=1, keepdims=True)
        return (clean / np.maximum(norms, 1e-6)).astype(np.float32)


def standardize_targets_intra_split(
    y_mat: np.ndarray,
    split_ids: np.ndarray,
    ref_stats: dict[int, tuple[np.ndarray, np.ndarray]] | None = None,
    use_log: bool = False,
) -> tuple[np.ndarray, dict[int, tuple[np.ndarray, np.ndarray]]]:
    """Compute intra-split z-scored loss targets [N, 4] (linear by default to preserve upper tail)."""
    y_t = (
        np.log1p(np.maximum(y_mat, 0.0)).astype(np.float32)
        if use_log
        else np.maximum(y_mat, 0.0).astype(np.float32)
    )
    out = np.zeros_like(y_t, dtype=np.float32)
    stats: dict[int, tuple[np.ndarray, np.ndarray]] = {} if ref_stats is None else dict(ref_stats)

    for sid in np.unique(split_ids):
        mask = split_ids == sid
        if ref_stats is None or int(sid) not in stats:
            mu = y_t[mask].mean(axis=0, keepdims=True)
            sd = y_t[mask].std(axis=0, keepdims=True)
            sd = np.where(sd < 1e-6, 1.0, sd).astype(np.float32)
            stats[int(sid)] = (mu.astype(np.float32), sd)
        mu, sd = stats[int(sid)]
        out[mask] = (y_t[mask] - mu) / sd
    return out, stats


# ---------------------------------------------------------------------------
# Deep Learning Model: Multi-Branch Gated Attention RF-DETR Loss Predictor
# ---------------------------------------------------------------------------


class ResidualMLPBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.30) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class MultiScaleNeckAttentionEncoder(nn.Module):
    """Project P3, P4, P5 Neck embeddings and fuse via learned scale attention + residual refinement."""

    def __init__(self, d_p3: int, d_p4: int, d_p5: int, d_out: int = 64, dropout: float = 0.40) -> None:
        super().__init__()
        self.proj_p3 = nn.Sequential(nn.Linear(d_p3, d_out), nn.LayerNorm(d_out), nn.SiLU(), nn.Dropout(dropout))
        self.proj_p4 = nn.Sequential(nn.Linear(d_p4, d_out), nn.LayerNorm(d_out), nn.SiLU(), nn.Dropout(dropout))
        self.proj_p5 = nn.Sequential(nn.Linear(d_p5, d_out), nn.LayerNorm(d_out), nn.SiLU(), nn.Dropout(dropout))
        self.attn_score = nn.Sequential(nn.Linear(d_out, max(16, d_out // 2)), nn.Tanh(), nn.Linear(max(16, d_out // 2), 1))
        self.refine = ResidualMLPBlock(d_out, dropout=dropout)

    def forward(self, p3: torch.Tensor, p4: torch.Tensor, p5: torch.Tensor) -> torch.Tensor:
        h3 = self.proj_p3(p3)
        h4 = self.proj_p4(p4)
        h5 = self.proj_p5(p5)
        stacked = torch.stack([h3, h4, h5], dim=1)  # [B, 3, d_out]
        weights = torch.softmax(self.attn_score(stacked), dim=1)  # [B, 3, 1]
        fused = torch.sum(stacked * weights, dim=1)  # [B, d_out]
        return self.refine(fused)


class YOLOLossPredictorNet(nn.Module):
    """Deeper multi-modal Deep Learning architecture predicting per-image RF-DETR loss difficulty."""

    def __init__(
        self,
        d_tab: int,
        d_p3: int,
        d_p4: int,
        d_p5: int,
        d_cls: int,
        d_hs: int = 0,
        hidden_tab: int = 192,
        hidden_neck: int = 64,
        hidden_cls: int = 32,
        hidden_hs: int = 64,
        dropout: float = 0.40,
    ) -> None:
        super().__init__()
        self.use_hs = d_hs > 0
        # Learnable feature-wise soft gate (suppresses noisy tabular features)
        self.tab_gate = nn.Sequential(
            nn.Linear(d_tab, max(32, d_tab // 2)),
            nn.LayerNorm(max(32, d_tab // 2)),
            nn.SiLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(max(32, d_tab // 2), d_tab),
            nn.Sigmoid(),
        )
        self.tab_encoder = nn.Sequential(
            nn.Linear(d_tab, hidden_tab),
            nn.LayerNorm(hidden_tab),
            nn.SiLU(),
            nn.Dropout(dropout),
            ResidualMLPBlock(hidden_tab, dropout=dropout),
            ResidualMLPBlock(hidden_tab, dropout=dropout),
        )
        self.neck_encoder = MultiScaleNeckAttentionEncoder(
            d_p3=d_p3, d_p4=d_p4, d_p5=d_p5, d_out=hidden_neck, dropout=dropout
        )
        self.cls_encoder = nn.Sequential(
            nn.Linear(d_cls, hidden_cls),
            nn.LayerNorm(hidden_cls),
            nn.SiLU(),
            nn.Dropout(dropout),
        )

        fusion_dim = hidden_tab + hidden_neck + hidden_cls
        if self.use_hs:
            self.hs_encoder = nn.Sequential(
                nn.Linear(d_hs, hidden_hs),
                nn.LayerNorm(hidden_hs),
                nn.SiLU(),
                nn.Dropout(dropout),
                ResidualMLPBlock(hidden_hs, dropout=dropout),
            )
            fusion_dim += hidden_hs
        else:
            self.hs_encoder = None

        self.fusion_in = nn.Sequential(
            nn.Linear(fusion_dim, hidden_tab),
            nn.LayerNorm(hidden_tab),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.fusion_blocks = nn.Sequential(
            ResidualMLPBlock(hidden_tab, dropout=dropout),
            ResidualMLPBlock(hidden_tab, dropout=dropout),
            nn.LayerNorm(hidden_tab),
        )
        # 4 outputs: [total, box_l1, cls_ce, giou]
        self.head_components = nn.Linear(hidden_tab, 3)
        self.head_total_delta = nn.Linear(hidden_tab, 1)

    def forward(
        self,
        x_tab: torch.Tensor,
        emb_p3: torch.Tensor,
        emb_p4: torch.Tensor,
        emb_p5: torch.Tensor,
        cls_conf: torch.Tensor,
        emb_hs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        gated_tab = x_tab * (2.0 * self.tab_gate(x_tab))
        tab_h = self.tab_encoder(gated_tab)
        parts = [
            tab_h,
            self.neck_encoder(emb_p3, emb_p4, emb_p5),
            self.cls_encoder(cls_conf),
        ]
        if self.use_hs and self.hs_encoder is not None and emb_hs is not None:
            parts.append(self.hs_encoder(emb_hs))

        fused = self.fusion_blocks(self.fusion_in(torch.cat(parts, dim=1)) + tab_h)
        comp = self.head_components(fused)  # [B, 3] = (box_l1, cls_ce, giou)
        total = comp.mean(dim=1, keepdim=True) + self.head_total_delta(fused)
        return torch.cat([total, comp], dim=1)  # [B, 4] = (total, box_l1, cls_ce, giou)


# ---------------------------------------------------------------------------
# Top-Heavy Split-Aware Ranking + ListNet + Asymmetric Pinball Loss
# ---------------------------------------------------------------------------


class IntraSplitMultiTaskRankingLoss(nn.Module):
    """Top-heavy split-aware objective tailored to maximize upper-tail Active Learning capture.

    Combines:
      1. Explicit val/train split reweighting (eliminates the 16:1 memorized-train pair dominance).
      2. Top-heavy pairwise RankNet weighted by `(0.15 + rank_pct(y_i)^gamma) * (y_i - y_j) / std`.
      3. Upper-tail ListNet cross-entropy using sharp `softmax(y_std / tau_y)` on linear losses.
      4. Asymmetric upper-tail Pinball regression (`tau=0.85`, weighted by `(1 + relu(y_std))^1.5`)
         penalizing under-prediction of extreme losses far more than over-prediction of easy images.
    """

    def __init__(
        self,
        task_weights: tuple[float, float, float, float] = (0.60, 0.13, 0.14, 0.13),
        val_weight: float = 0.70,
        top_gamma: float = 3.0,
        listnet_weight: float = 0.50,
        listnet_tau_y: float = 0.60,
        pinball_weight: float = 0.25,
        pinball_tau: float = 0.85,
        rank_margin: float = 0.05,
        temperature: float = 1.0,
        legacy_mode: bool = False,
    ) -> None:
        super().__init__()
        self.task_weights = task_weights
        self.val_weight = float(val_weight)
        self.top_gamma = float(top_gamma)
        self.listnet_weight = float(listnet_weight)
        self.listnet_tau_y = float(listnet_tau_y)
        self.pinball_weight = float(pinball_weight)
        self.pinball_tau = float(pinball_tau)
        self.rank_margin = float(rank_margin)
        self.temperature = float(temperature)
        self.legacy_mode = bool(legacy_mode)

    def _split_top_heavy_loss(
        self,
        pred: torch.Tensor,
        y_raw: torch.Tensor,
        y_std: torch.Tensor,
    ) -> torch.Tensor:
        n = pred.shape[0]
        if n < 3:
            return pred.new_tensor(0.0)

        # 1. Top-heavy pairwise ranking (emphasizes inversions involving highest true losses)
        diff_y = y_raw.unsqueeze(1) - y_raw.unsqueeze(0)
        diff_p = pred.unsqueeze(1) - pred.unsqueeze(0)
        valid = diff_y > self.rank_margin
        if valid.any():
            order = torch.argsort(y_raw)
            ranks = torch.empty_like(y_raw)
            ranks[order] = torch.linspace(0.0, 1.0, n, device=y_raw.device, dtype=y_raw.dtype)
            rank_hi = ranks.unsqueeze(1).expand(n, n)
            top_focus = 0.15 + rank_hi.pow(self.top_gamma)
            y_scale = y_raw.std().clamp_min(0.25)
            pair_w = (top_focus[valid] * (diff_y[valid] / y_scale)).detach()
            rank_l = (
                F.softplus(-diff_p[valid] / self.temperature) * pair_w
            ).sum() / pair_w.sum().clamp_min(EPS)
        else:
            rank_l = pred.new_tensor(0.0)

        # 2. Sharp upper-tail ListNet distribution matching on linear (non-log) z-scored loss
        if self.listnet_weight > 0.0:
            p_true = F.softmax(y_std / self.listnet_tau_y, dim=0).detach()
            log_p_pred = F.log_softmax(pred / self.temperature, dim=0)
            listnet_l = -(p_true * log_p_pred).sum()
        else:
            listnet_l = pred.new_tensor(0.0)

        # 3. Asymmetric upper-tail Pinball loss (heavy penalty for missing extreme losses)
        if self.pinball_weight > 0.0:
            err = y_std - pred
            pinball = torch.maximum(self.pinball_tau * err, (self.pinball_tau - 1.0) * err)
            tail_w = (1.0 + F.relu(y_std)).pow(1.5).detach()
            reg_l = (pinball * tail_w).sum() / tail_w.sum().clamp_min(EPS)
        else:
            reg_l = pred.new_tensor(0.0)

        return rank_l + self.listnet_weight * listnet_l + self.pinball_weight * reg_l

    def _legacy_pairwise_rank_loss(
        self,
        pred: torch.Tensor,
        target_raw: torch.Tensor,
        split_ids: torch.Tensor,
    ) -> torch.Tensor:
        diff_y = target_raw.unsqueeze(1) - target_raw.unsqueeze(0)
        diff_p = pred.unsqueeze(1) - pred.unsqueeze(0)
        same_split = split_ids.unsqueeze(1) == split_ids.unsqueeze(0)
        valid_mask = same_split & (diff_y > self.rank_margin)
        if not valid_mask.any():
            return pred.new_tensor(0.0)
        pair_w = torch.log1p(diff_y[valid_mask]).detach()
        ranknet = F.softplus(-diff_p[valid_mask] / self.temperature)
        return (ranknet * pair_w).sum() / pair_w.sum().clamp_min(EPS)

    def forward(
        self,
        preds: torch.Tensor,
        y_raw: torch.Tensor,
        y_std: torch.Tensor,
        split_ids: torch.Tensor,
    ) -> torch.Tensor:
        total_loss = preds.new_tensor(0.0)
        if self.legacy_mode:
            for col, w in enumerate(self.task_weights):
                rank_l = self._legacy_pairwise_rank_loss(preds[:, col], y_raw[:, col], split_ids)
                huber_l = F.smooth_l1_loss(preds[:, col], y_std[:, col], beta=1.0)
                total_loss = total_loss + w * (rank_l + 0.25 * huber_l)
            return total_loss

        tr_mask = split_ids == 0
        va_mask = split_ids == 1
        has_tr = int(tr_mask.sum().item()) >= 3
        has_va = int(va_mask.sum().item()) >= 3

        for col, w in enumerate(self.task_weights):
            if has_tr and has_va:
                l_tr = self._split_top_heavy_loss(preds[tr_mask, col], y_raw[tr_mask, col], y_std[tr_mask, col])
                l_va = self._split_top_heavy_loss(preds[va_mask, col], y_raw[va_mask, col], y_std[va_mask, col])
                total_loss = total_loss + w * ((1.0 - self.val_weight) * l_tr + self.val_weight * l_va)
            elif has_va:
                total_loss = total_loss + w * self._split_top_heavy_loss(
                    preds[va_mask, col], y_raw[va_mask, col], y_std[va_mask, col]
                )
            elif has_tr:
                total_loss = total_loss + w * self._split_top_heavy_loss(
                    preds[tr_mask, col], y_raw[tr_mask, col], y_std[tr_mask, col]
                )
            else:
                # Fallback for any other single split (e.g. test evaluation)
                total_loss = total_loss + w * self._split_top_heavy_loss(
                    preds[:, col], y_raw[:, col], y_std[:, col]
                )
        return total_loss


# ---------------------------------------------------------------------------
# Data loading & Stratified K-Fold splitting
# ---------------------------------------------------------------------------


def load_al_npz(npz_path: Path) -> dict[str, Any]:
    if not npz_path.is_file():
        raise FileNotFoundError(f"Feature .npz file not found: {npz_path}")
    d = np.load(npz_path, allow_pickle=False)
    splits_str = [str(s) for s in d["splits"].tolist()]
    split_to_id = {"train": 0, "val": 1, "test": 2}
    split_ids = np.array([split_to_id.get(s, 3) for s in splits_str], dtype=np.int64)

    y_mat = np.stack(
        [
            d["y_loss_total"].astype(np.float32),
            d["y_loss_box"].astype(np.float32),
            d["y_loss_cls"].astype(np.float32),
            d["y_loss_dfl"].astype(np.float32),
        ],
        axis=1,
    )
    meta_dict: dict[str, Any] = {}
    if "metadata_json" in d:
        try:
            meta_dict = json.loads(str(d["metadata_json"].item()))
        except Exception:
            meta_dict = {}
    emb_hs = d["emb_hs"].astype(np.float32) if "emb_hs" in d else None
    img_prec = d["img_precision_at_025"].astype(np.float32) if "img_precision_at_025" in d else None
    img_f1 = d["img_f1_at_025"].astype(np.float32) if "img_f1_at_025" in d else None
    return {
        "X_tabular": d["X_tabular"].astype(np.float32),
        "feature_names": [str(f) for f in d["feature_names"].tolist()],
        "emb_p3": d["emb_p3"].astype(np.float32),
        "emb_p4": d["emb_p4"].astype(np.float32),
        "emb_p5": d["emb_p5"].astype(np.float32),
        "emb_hs": emb_hs,
        "class_max_conf": d["class_max_conf"].astype(np.float32),
        "y_mat": y_mat,
        "img_precision_at_025": img_prec,
        "img_f1_at_025": img_f1,
        "splits_str": splits_str,
        "split_ids": split_ids,
        "image_ids": [str(x) for x in d["image_ids"].tolist()],
        "metadata": meta_dict,
    }


def make_stratified_folds(
    split_ids: np.ndarray,
    y_total: np.ndarray,
    n_folds: int,
    seed: int = 42,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Build K folds balanced across both YOLO split (train/val) and loss quantiles."""
    n = len(split_ids)
    if n_folds <= 1:
        tr = np.where(split_ids == 0)[0]
        va = np.where(split_ids == 1)[0]
        if len(tr) == 0 or len(va) == 0:
            rng = np.random.default_rng(seed)
            perm = rng.permutation(n)
            cut = int(0.8 * n)
            return [(perm[:cut], perm[cut:])]
        return [(tr, va)]

    fold_assignments = np.full(n, -1, dtype=np.int64)
    rng = np.random.default_rng(seed)

    # Within each YOLO split, sort by true loss and assign snake-order across folds
    # (guarantees identical train/val ratio AND identical loss distribution in every fold)
    for sid in np.unique(split_ids):
        idx = np.where(split_ids == sid)[0]
        # Add tiny jitter to break exact ties randomly
        order = np.argsort(y_total[idx] + rng.normal(0.0, 1e-9, size=len(idx)))
        sorted_idx = idx[order]
        for rank_pos, sample_idx in enumerate(sorted_idx):
            block = rank_pos // n_folds
            offset = rank_pos % n_folds
            fold_id = offset if (block % 2 == 0) else (n_folds - 1 - offset)
            fold_assignments[sample_idx] = fold_id

    folds: list[tuple[np.ndarray, np.ndarray]] = []
    for f in range(n_folds):
        va_idx = np.where(fold_assignments == f)[0]
        tr_idx = np.where(fold_assignments != f)[0]
        folds.append((tr_idx, va_idx))
    return folds


# ---------------------------------------------------------------------------
# Visualization: Spearman per epoch + Moving Average sorted by predicted loss
# ---------------------------------------------------------------------------


def plot_spearman_per_epoch(
    fold_histories: list[dict[str, list[float]]],
    out_path: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = np.arange(1, len(fold_histories[0]["spearman_train"]) + 1)

    def _stack(key: str) -> np.ndarray:
        return np.array([h[key] for h in fold_histories], dtype=np.float64)

    sp_tr = _stack("spearman_train")
    sp_va = _stack("spearman_val")
    sp_yv = _stack("spearman_yolo_val")
    sp_te = _stack("spearman_test")
    l_tr = _stack("loss_train")
    l_va = _stack("loss_val")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.2), dpi=150)

    # Panel 1: Spearman rho across epochs
    for arr, label, color, ls in [
        (sp_tr, "Train (mean ± std)", "#2563eb", "-"),
        (sp_va, "Val fold (mean ± std)", "#dc2626", "-"),
        (sp_yv, "Val — RF-DETR unseen val only", "#f59e0b", "--"),
    ]:
        if np.all(np.isnan(arr)):
            continue
        mu = np.nanmean(arr, axis=0)
        sd = np.nanstd(arr, axis=0)
        ax1.plot(epochs, mu, label=label, color=color, linestyle=ls, linewidth=2.0)
        if arr.shape[0] > 1:
            ax1.fill_between(epochs, mu - sd, mu + sd, color=color, alpha=0.14)

    if not np.all(np.isnan(sp_te)):
        mu_te = np.nanmean(sp_te, axis=0)
        ax1.plot(epochs, mu_te, label="Test (benchmark)", color="#16a34a", linewidth=2.2)

    mean_va = np.nanmean(sp_va, axis=0)
    best_ep = int(np.nanargmax(mean_va)) + 1
    best_val_rho = float(mean_va[best_ep - 1])
    ax1.axvline(best_ep, color="#dc2626", linestyle=":", alpha=0.7)
    ax1.scatter([best_ep], [best_val_rho], color="#dc2626", zorder=5, s=55)
    ax1.annotate(
        f"Best ep {best_ep}\nρ = {best_val_rho:.3f}",
        xy=(best_ep, best_val_rho),
        xytext=(max(1, best_ep - len(epochs) * 0.22), min(0.95, best_val_rho + 0.08)),
        arrowprops={"arrowstyle": "->", "color": "#dc2626"},
        fontsize=9,
        fontweight="bold",
        color="#dc2626",
    )

    ax1.set_title("Évolution du score Spearman ρ par époque", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Époque")
    ax1.set_ylabel("Spearman ρ")
    ax1.set_ylim(-0.1, 1.05)
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="lower right", fontsize=8.5)

    # Panel 2: Ranking loss
    ax2.plot(epochs, np.nanmean(l_tr, axis=0), label="Train loss", color="#2563eb", linewidth=2.0)
    ax2.plot(epochs, np.nanmean(l_va, axis=0), label="Val loss", color="#dc2626", linewidth=2.0)
    ax2.set_title("Loss d'entraînement & Validation (Upper-Tail Ranking)", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Époque")
    ax2.set_ylabel("Loss")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="upper right", fontsize=9)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_moving_average_sorted(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    out_path: Path,
    title_prefix: str = "OOF (train+val)",
    window: int | None = None,
) -> dict[str, float]:
    """Plot sliding moving average of true loss sorted by predicted loss vs true loss (Oracle)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    valid = np.isfinite(yt) & np.isfinite(yp)
    yt, yp = yt[valid], yp[valid]
    n = yt.size
    if n < 5:
        return {}

    w = window if (window is not None and window >= 2) else max(5, min(150, n // 12))
    rho = spearmanr_score(yt, yp)

    # Sort indices ascending (low -> high difficulty)
    order_pred = np.argsort(yp)
    order_true = np.argsort(yt)

    yt_sorted_by_pred = yt[order_pred]
    yt_sorted_by_true = yt[order_true]

    ma_by_pred, sd_by_pred = moving_average_and_std(yt_sorted_by_pred, window=w)
    ma_oracle, _ = moving_average_and_std(yt_sorted_by_true, window=w)
    mean_baseline = float(np.mean(yt))

    # Top-k% capture metrics (active learning relevance: selecting highest predicted losses)
    desc_pred = yt[order_pred[::-1]]
    desc_true = yt[order_true[::-1]]
    total_loss_sum = float(np.sum(yt)) + EPS
    k10 = max(1, int(round(0.10 * n)))
    k20 = max(1, int(round(0.20 * n)))
    top10_mean_pred = float(np.mean(desc_pred[:k10]))
    top10_mean_oracle = float(np.mean(desc_true[:k10]))
    top20_capture_ratio = float(np.sum(desc_pred[:k20]) / (np.sum(desc_true[:k20]) + EPS))

    percentiles = np.linspace(0.0, 100.0, n)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.6), dpi=150)

    # --- Panel 1: Sliding Moving Average (sorted by predicted loss vs true loss) ---
    ax1.scatter(
        percentiles,
        yt_sorted_by_pred,
        s=10 if n <= 500 else 4,
        alpha=0.22 if n <= 500 else 0.08,
        color="#2563eb",
        label="Loss réelle brute (triée par prédiction)",
        rasterized=True,
    )
    ax1.fill_between(
        percentiles,
        np.maximum(0.0, ma_by_pred - sd_by_pred),
        ma_by_pred + sd_by_pred,
        color="#2563eb",
        alpha=0.14,
        label=f"Bande ±1σ glissante (w={w})",
    )
    ax1.plot(
        percentiles,
        ma_by_pred,
        color="#1d4ed8",
        linewidth=2.5,
        label=f"Moving Avg — loss réelle triée par loss prédite (w={w})",
    )
    ax1.plot(
        percentiles,
        ma_oracle,
        color="#16a34a",
        linewidth=2.2,
        linestyle="--",
        label=f"Oracle — loss réelle triée par loss réelle (w={w})",
    )
    ax1.axhline(
        mean_baseline,
        color="#6b7280",
        linestyle=":",
        linewidth=1.8,
        label=f"Aléatoire (moyenne = {mean_baseline:.3f})",
    )

    ax1.set_title(
        f"{title_prefix} — Moving Average glissante (Spearman ρ = {rho:.4f}, N = {n})",
        fontsize=11.5,
        fontweight="bold",
    )
    ax1.set_xlabel("Rang trié par loss prédite croissante (percentile %)")
    ax1.set_ylabel("Loss YOLO réelle")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper left", fontsize=8.3)

    # --- Panel 2: Active Learning Gain Curve (cumulative share of true loss captured by Top-K%) ---
    frac_selected = np.arange(1, n + 1, dtype=np.float64) / n * 100.0
    cum_pred = np.cumsum(desc_pred) / total_loss_sum * 100.0
    cum_oracle = np.cumsum(desc_true) / total_loss_sum * 100.0

    ax2.plot(frac_selected, cum_pred, color="#1d4ed8", linewidth=2.4, label="Prédicteur de loss (Top-K% prédit)")
    ax2.plot(frac_selected, cum_oracle, color="#16a34a", linewidth=2.2, linestyle="--", label="Oracle (Top-K% réel)")
    ax2.plot([0, 100], [0, 100], color="#6b7280", linestyle=":", linewidth=1.6, label="Sélection aléatoire")
    ax2.axvline(10.0, color="#dc2626", linestyle=":", alpha=0.55)
    ax2.axvline(20.0, color="#f59e0b", linestyle=":", alpha=0.55)

    info_box = (
        f"Spearman ρ: {rho:.4f}\n"
        f"Top-10% loss moy.: {top10_mean_pred:.3f} (Oracle: {top10_mean_oracle:.3f}, Rand: {mean_baseline:.3f})\n"
        f"Efficacité Top-20% vs Oracle: {top20_capture_ratio * 100:.1f}%"
    )
    ax2.text(
        0.97,
        0.05,
        info_box,
        transform=ax2.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.5,
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "white", "edgecolor": "#cbd5e1", "alpha": 0.92},
    )
    ax2.set_title(f"{title_prefix} — Courbe de capture de loss (Active Learning)", fontsize=11.5, fontweight="bold")
    ax2.set_xlabel("Top-K% d'images sélectionnées (par loss prédite décroissante)")
    ax2.set_ylabel("% cumulé de la loss réelle capturée")
    ax2.set_xlim(0, 100)
    ax2.set_ylim(0, 100)
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="upper left", fontsize=8.5)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)

    return {
        "spearman_rho": rho,
        "window": w,
        "mean_true_loss": mean_baseline,
        "top10_mean_true_loss_pred": top10_mean_pred,
        "top10_mean_true_loss_oracle": top10_mean_oracle,
        "top20_oracle_capture_ratio": top20_capture_ratio,
    }


# ---------------------------------------------------------------------------
# Shift-Proof K-Fold Training Loop (ENS_C_LSE / ResidualPriorMLP / ENS_B_LSE)
# ---------------------------------------------------------------------------


def _standardize_1d(arr: np.ndarray) -> np.ndarray:
    a = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float64)
    return ((a - a.mean()) / max(float(a.std()), 1e-6)).astype(np.float32)


def _train_shift_proof_folds(
    tv: dict[str, Any],
    te: dict[str, Any] | None,
    folds: list[tuple[np.ndarray, np.ndarray]],
    out_dir: Path,
    arch: str,
    epochs: int,
    lr: float,
    val_weight: float,
    lambda_weight: float,
    listmle_weight: float,
    listmle_topk: float,
    fusion: str,
    fusion_beta: float,
    ckpt_ma_window: int,
    mono_l2: float,
    seed: int,
    device: torch.device,
    has_test_labels: bool,
) -> tuple[
    np.ndarray,
    np.ndarray | None,
    np.ndarray | None,
    list[dict[str, list[float]]],
    list[dict[str, Any]],
    str,
]:
    """Train K-fold shift-proof predictor (Ultra-V2 + Mono42 + ChampRank + MA(-LambdaLoss))."""
    n_tv = len(tv["image_ids"])
    n_te = len(te["image_ids"]) if te is not None else 0
    stateless_tv = build_stateless_features(tv)
    stateless_te = build_stateless_features(te) if te is not None else None

    eff_val_w = float(np.clip(val_weight, 0.50, 1.00))
    mono_val_w = float(min(0.65, eff_val_w))
    lr_mlp = float(lr)
    lr_lin = float(lr) * 2.2
    lr_mono = 0.05
    mono_epochs = max(60, min(int(epochs), 120))
    ma_w = max(1, int(ckpt_ma_window))
    warmup_ep = min(10, max(1, epochs // 12))

    crit_multi = SplitAwareChampRankLoss(
        val_weight=eff_val_w,
        lambda_weight=lambda_weight,
        listmle_weight=listmle_weight,
        listmle_topk=listmle_topk,
        gain_mode="pow15",
        task_weights=(0.60, 0.13, 0.14, 0.13),
    )
    crit_mono = SplitAwareChampRankLoss(
        val_weight=mono_val_w,
        lambda_weight=lambda_weight,
        listmle_weight=listmle_weight,
        listmle_topk=listmle_topk,
        gain_mode="pow15",
        task_weights=(1.0, 0.0, 0.0, 0.0),
    )

    arch_label = {
        "shift_proof_ens": f"ENS_C({fusion.upper()}@{fusion_beta:.1f}: Prior+MonoRank+ResPriorMLP+LapKRR+LinRank)",
        "ens_b_lse": f"ENS_B({fusion.upper()}@{fusion_beta:.1f}: Prior+MonoRank+LapKRR)",
        "residual_mlp": "ResidualPriorMLP(Mono42, 48h)",
    }[arch]
    loss_desc = (
        f"ChampRank({lambda_weight:.2f}*LambdaNDCG_Pow15+{listmle_weight:.2f}*ListMLE_Top{int(round(listmle_topk*100))}, "
        f"val_w={eff_val_w:.2f}) | Select=MA{ma_w}(-LambdaLoss_Pow15@val) | Arch={arch_label}"
    )
    print(
        f"[init] Samples={n_tv} (train={int(np.sum(tv['split_ids']==0))}, "
        f"val={int(np.sum(tv['split_ids']==1))}) | base_tab={tv['X_tabular'].shape[1]} -> Ultra-V2(+G1..G5+G7) "
        f"| folds={len(folds)} | device={device}\n"
        f"[init] Arch={arch_label} | epochs={epochs} | lr={lr:g} | ckpt_ma={ma_w} | mono_l2={mono_l2:g}\n"
        f"[init] Objective={loss_desc}"
    )

    oof_prior = np.zeros(n_tv, dtype=np.float32)
    oof_mono = np.zeros(n_tv, dtype=np.float32)
    oof_krr = np.zeros(n_tv, dtype=np.float32)
    oof_res = np.zeros((n_tv, 4), dtype=np.float32)
    oof_lin = np.zeros((n_tv, 4), dtype=np.float32)

    p_prior_te_l: list[np.ndarray] = []
    p_mono_te_l: list[np.ndarray] = []
    p_krr_te_l: list[np.ndarray] = []
    p_res_te_l: list[np.ndarray] = []
    p_lin_te_l: list[np.ndarray] = []
    per_fold_fused_te: list[np.ndarray] = []

    fold_histories: list[dict[str, list[float]]] = []
    fold_best_metrics: list[dict[str, Any]] = []

    te_y_total_np = te["y_mat"][:, 0] if (te is not None and has_test_labels) else None

    def _val_neg_lambda(pred_1d: torch.Tensor, y_1d: torch.Tensor, is_yv_mask: torch.Tensor) -> float:
        if int(is_yv_mask.sum().item()) >= 3:
            return -float(loss_lambda_ndcg(pred_1d[is_yv_mask], y_1d[is_yv_mask], gain_mode="pow15").item())
        return -float(loss_lambda_ndcg(pred_1d, y_1d, gain_mode="pow15").item())

    for fold_idx, (tr_idx, va_idx) in enumerate(folds, start=1):
        print(f"\n--- Fold {fold_idx}/{len(folds)} (train={len(tr_idx)}, val={len(va_idx)}) ---")
        torch.manual_seed(seed + fold_idx)
        rng_fold = np.random.default_rng(seed + fold_idx * 101)

        X_tr_raw, X_va_raw, X_te_raw, names = build_ultra_features_per_fold(
            tv, te, tr_idx, va_idx, stateless_tv, stateless_te
        )
        scaler = RobustFeatureScaler(use_asinh=True).fit(X_tr_raw)
        x_tr = scaler.transform_tabular(X_tr_raw)
        x_va = scaler.transform_tabular(X_va_raw)
        x_te = scaler.transform_tabular(X_te_raw) if X_te_raw is not None else None

        mono_idx = [names.index(f) for f in MONOTONIC_RISK_FEATURES if f in names]
        if len(mono_idx) < 3:
            mono_idx = list(range(x_tr.shape[1]))
        xm_tr = x_tr[:, mono_idx]
        xm_va = x_va[:, mono_idx]
        xm_te = x_te[:, mono_idx] if x_te is not None else None

        s_tr = tv["split_ids"][tr_idx]
        s_va = tv["split_ids"][va_idx]
        y_tr_raw = tv["y_mat"][tr_idx]
        y_va_raw = tv["y_mat"][va_idx]
        tr_y_total_np = y_tr_raw[:, 0]
        va_y_total_np = y_va_raw[:, 0]
        va_is_yv_np = s_va == 1
        tr_pos_train = np.where(s_tr == 0)[0]
        tr_pos_val = np.where(s_tr == 1)[0]
        use_strat_batches = (len(tr_pos_train) >= 4) and (len(tr_pos_val) >= 4)

        # 1. Zero-parameter PhysicsPrior (standardized strictly on fold tr_idx)
        pr_tr = compute_physics_prior(X_tr_raw, X_tr_raw, names)
        pr_va = compute_physics_prior(X_tr_raw, X_va_raw, names)
        pr_te = compute_physics_prior(X_tr_raw, X_te_raw, names) if X_te_raw is not None else None
        oof_prior[va_idx] = pr_va
        if pr_te is not None:
            p_prior_te_l.append(pr_te)

        # Common tensors on device
        y_tr_t = torch.from_numpy(y_tr_raw).to(device)
        y_va_t = torch.from_numpy(y_va_raw).to(device)
        s_tr_t = torch.from_numpy(s_tr).to(device)
        s_va_t = torch.from_numpy(s_va).to(device)
        va_yv_t = s_va_t == 1

        xm_tr_t = torch.from_numpy(xm_tr).to(device)
        xm_va_t = torch.from_numpy(xm_va).to(device)
        xm_te_t = torch.from_numpy(xm_te).to(device) if xm_te is not None else None

        # 2. MonotonicRiskNet (w >= 0, L2 toward uniform positive prior)
        mono_state: dict[str, torch.Tensor] | None = None
        mono_history: dict[str, list[float]] | None = None
        mono_best_ep = 0
        mono_best_sc = -1e9
        if arch in ("shift_proof_ens", "ens_b_lse"):
            mono_net = MonotonicRiskNet(len(mono_idx)).to(device)
            opt_m = torch.optim.AdamW(mono_net.parameters(), lr=lr_mono, weight_decay=0.0)
            sc_hist_m: list[float] = []
            mono_history = {
                "loss_train": [],
                "loss_val": [],
                "spearman_train": [],
                "spearman_val": [],
                "spearman_yolo_val": [],
                "ndcg_yolo_val": [],
                "neg_lambda_yolo_val": [],
                "spearman_test": [],
            }
            for ep in range(1, mono_epochs + 1):
                mono_net.train()
                opt_m.zero_grad(set_to_none=True)
                p_m = mono_net(xm_tr_t + torch.randn_like(xm_tr_t) * 0.05)
                l_m = crit_mono(p_m, y_tr_t, s_tr_t) + mono_l2 * (mono_net.raw_w ** 2).mean()
                l_m.backward()
                opt_m.step()

                mono_net.eval()
                with torch.no_grad():
                    pva_m = mono_net(xm_va_t)
                    neg_lam_m = _val_neg_lambda(pva_m[:, 0], y_va_t[:, 0], va_yv_t)
                    sc_hist_m.append(neg_lam_m)
                    sm_m = float(np.mean(sc_hist_m[max(0, len(sc_hist_m) - ma_w) :]))
                    if (ep >= min(10, mono_epochs // 4) and sm_m > mono_best_sc) or mono_state is None:
                        mono_best_sc = sm_m
                        mono_best_ep = ep
                        mono_state = {k: v.detach().cpu().clone() for k, v in mono_net.state_dict().items()}
                    if arch == "ens_b_lse":
                        ptr_m = mono_net(xm_tr_t)[:, 0].cpu().numpy()
                        pva_m_np = pva_m[:, 0].cpu().numpy()
                        val_l_m = float(crit_mono(pva_m, y_va_t, s_va_t).item())
                        rho_yv_m = (
                            spearmanr_score(va_y_total_np[va_is_yv_np], pva_m_np[va_is_yv_np])
                            if int(va_is_yv_np.sum()) >= 3
                            else float("nan")
                        )
                        ndcg_yv_m = (
                            ndcg_at_frac(va_y_total_np[va_is_yv_np], pva_m_np[va_is_yv_np], frac=0.25)
                            if int(va_is_yv_np.sum()) >= 3
                            else float("nan")
                        )
                        rho_te_m = (
                            spearmanr_score(te_y_total_np, mono_net(xm_te_t)[:, 0].cpu().numpy())
                            if (xm_te_t is not None and te_y_total_np is not None)
                            else float("nan")
                        )
                        mono_history["loss_train"].append(float(l_m.item()))
                        mono_history["loss_val"].append(val_l_m)
                        mono_history["spearman_train"].append(spearmanr_score(tr_y_total_np, ptr_m))
                        mono_history["spearman_val"].append(spearmanr_score(va_y_total_np, pva_m_np))
                        mono_history["spearman_yolo_val"].append(rho_yv_m)
                        mono_history["ndcg_yolo_val"].append(ndcg_yv_m)
                        mono_history["neg_lambda_yolo_val"].append(neg_lam_m)
                        mono_history["spearman_test"].append(rho_te_m)

            assert mono_state is not None
            mono_net.load_state_dict(mono_state)
            mono_net.eval()
            with torch.no_grad():
                m_va = _standardize_1d(mono_net(xm_va_t)[:, 0].cpu().numpy())
                oof_mono[va_idx] = m_va
                m_te = _standardize_1d(mono_net(xm_te_t)[:, 0].cpu().numpy()) if xm_te_t is not None else None
                if m_te is not None:
                    p_mono_te_l.append(m_te)

        # 3. Winsorized Laplacian KRR strictly on unseen val samples (fallback to all tr if tiny val)
        if arch in ("shift_proof_ens", "ens_b_lse"):
            krr_mask = (s_tr == 1) if int((s_tr == 1).sum()) >= 4 else np.ones(len(s_tr), dtype=bool)
            krr_queries = [xm_va] + ([xm_te] if xm_te is not None else [])
            krr_preds = fit_predict_laplacian_krr(
                xm_tr[krr_mask], y_tr_raw[krr_mask, 0], krr_queries, alpha=3.0, winsor_q=0.95
            )
            k_va = krr_preds[0]
            k_te = krr_preds[1] if len(krr_preds) > 1 else None
            oof_krr[va_idx] = k_va
            if k_te is not None:
                p_krr_te_l.append(k_te)
        else:
            k_va, k_te = None, None

        # 4. ResidualPriorMLP (Mono42, 48h, anchored to PhysicsPrior) — primary neural backbone
        res_state: dict[str, torch.Tensor] | None = None
        lin_state: dict[str, torch.Tensor] | None = None
        primary_history: dict[str, list[float]] = {
            "loss_train": [],
            "loss_val": [],
            "spearman_train": [],
            "spearman_val": [],
            "spearman_yolo_val": [],
            "ndcg_yolo_val": [],
            "neg_lambda_yolo_val": [],
            "spearman_test": [],
        }
        best_select_score = -1e9
        best_val_rho = -2.0
        best_yolo_val_rho = float("nan")
        best_val_ndcg = float("nan")
        best_epoch = 0

        if arch in ("shift_proof_ens", "residual_mlp"):
            res_net = ResidualPriorNet(len(mono_idx), hidden=48, dropout=0.50, feat_dropout=0.25, n_blocks=1).to(device)
            opt_r = torch.optim.AdamW(res_net.parameters(), lr=lr_mlp, weight_decay=0.30)
            sched_r = torch.optim.lr_scheduler.CosineAnnealingLR(opt_r, T_max=epochs, eta_min=lr_mlp * 0.05)
            pr_tr_t = torch.from_numpy(pr_tr).to(device)
            pr_va_t = torch.from_numpy(pr_va).to(device)
            pr_te_t = torch.from_numpy(pr_te).to(device) if pr_te is not None else None
            sc_hist_r: list[float] = []
            log_stride = 20 if epochs > 150 else 10

            for ep in range(1, epochs + 1):
                res_net.train()
                ep_losses: list[float] = []
                if use_strat_batches:
                    perm_tr = rng_fold.permutation(tr_pos_train)
                    n_chunks = max(2, len(perm_tr) // 64)
                    for ch in np.array_split(perm_tr, n_chunks):
                        v_sub = (
                            tr_pos_val
                            if len(tr_pos_val) <= 48
                            else rng_fold.choice(tr_pos_val, size=48, replace=False)
                        )
                        b_idx = torch.from_numpy(np.concatenate([ch, v_sub])).to(device)
                        opt_r.zero_grad(set_to_none=True)
                        p_b = res_net(xm_tr_t[b_idx] + torch.randn_like(xm_tr_t[b_idx]) * 0.10, pr_tr_t[b_idx])
                        loss = crit_multi(p_b, y_tr_t[b_idx], s_tr_t[b_idx])
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(res_net.parameters(), 2.0)
                        opt_r.step()
                        ep_losses.append(float(loss.item()))
                else:
                    opt_r.zero_grad(set_to_none=True)
                    p_b = res_net(xm_tr_t + torch.randn_like(xm_tr_t) * 0.10, pr_tr_t)
                    loss = crit_multi(p_b, y_tr_t, s_tr_t)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(res_net.parameters(), 2.0)
                    opt_r.step()
                    ep_losses.append(float(loss.item()))
                sched_r.step()

                res_net.eval()
                with torch.no_grad():
                    p_tr_eval = res_net(xm_tr_t, pr_tr_t)
                    p_va_eval = res_net(xm_va_t, pr_va_t)
                    val_loss = float(crit_multi(p_va_eval, y_va_t, s_va_t).item())
                    neg_lam = _val_neg_lambda(p_va_eval[:, 0], y_va_t[:, 0], va_yv_t)
                    sc_hist_r.append(neg_lam)
                    sm_sc = float(np.mean(sc_hist_r[max(0, len(sc_hist_r) - ma_w) :]))

                    p_tr_np = p_tr_eval[:, 0].cpu().numpy()
                    p_va_np = p_va_eval[:, 0].cpu().numpy()
                    rho_tr = spearmanr_score(tr_y_total_np, p_tr_np)
                    rho_va = spearmanr_score(va_y_total_np, p_va_np)
                    if int(va_is_yv_np.sum()) >= 3:
                        rho_yv = spearmanr_score(va_y_total_np[va_is_yv_np], p_va_np[va_is_yv_np])
                        ndcg_yv = ndcg_at_frac(va_y_total_np[va_is_yv_np], p_va_np[va_is_yv_np], frac=0.25)
                    else:
                        rho_yv = float("nan")
                        ndcg_yv = float("nan")
                    if xm_te_t is not None and pr_te_t is not None and te_y_total_np is not None:
                        rho_te = spearmanr_score(te_y_total_np, res_net(xm_te_t, pr_te_t)[:, 0].cpu().numpy())
                    else:
                        rho_te = float("nan")

                mean_tr_l = float(np.mean(ep_losses)) if ep_losses else 0.0
                primary_history["loss_train"].append(mean_tr_l)
                primary_history["loss_val"].append(val_loss)
                primary_history["spearman_train"].append(rho_tr)
                primary_history["spearman_val"].append(rho_va)
                primary_history["spearman_yolo_val"].append(rho_yv)
                primary_history["ndcg_yolo_val"].append(ndcg_yv)
                primary_history["neg_lambda_yolo_val"].append(neg_lam)
                primary_history["spearman_test"].append(rho_te)

                is_best = False
                if (ep >= warmup_ep and math.isfinite(sm_sc) and sm_sc > best_select_score) or res_state is None:
                    best_select_score = sm_sc
                    best_val_rho = rho_va
                    best_yolo_val_rho = rho_yv
                    best_val_ndcg = ndcg_yv if math.isfinite(ndcg_yv) else ndcg_at_frac(va_y_total_np, p_va_np, 0.20)
                    best_epoch = ep
                    res_state = {k: v.detach().cpu().clone() for k, v in res_net.state_dict().items()}
                    is_best = True

                if is_best or ep == 1 or ep == epochs or (ep % log_stride == 0):
                    te_str = f" | spearman_test={rho_te:+.4f}" if not math.isnan(rho_te) else ""
                    yv_str = f" (val_rho={rho_yv:+.4f}, -lam={neg_lam:+.4f})" if not math.isnan(rho_yv) else f" (-lam={neg_lam:+.4f})"
                    best_tag = "  *BEST*" if is_best else ""
                    print(
                        f"  [ResMLP] Ep {ep:03d}/{epochs:03d} | l_tr={mean_tr_l:.4f} | l_va={val_loss:.4f} "
                        f"| rho_va={rho_va:+.4f}{yv_str} | ma{ma_w}={sm_sc:+.4f}{te_str}{best_tag}"
                    )

            assert res_state is not None
            res_net.load_state_dict(res_state)
            res_net.eval()
            with torch.no_grad():
                rva_4 = res_net(xm_va_t, pr_va_t).cpu().numpy()
                for c in range(4):
                    rva_4[:, c] = _standardize_1d(rva_4[:, c])
                oof_res[va_idx] = rva_4
                if xm_te_t is not None and pr_te_t is not None:
                    rte_4 = res_net(xm_te_t, pr_te_t).cpu().numpy()
                    for c in range(4):
                        rte_4[:, c] = _standardize_1d(rte_4[:, c])
                    p_res_te_l.append(rte_4)
                else:
                    rte_4 = None
        else:
            rva_4, rte_4 = None, None
            assert mono_history is not None
            primary_history = mono_history
            best_epoch = mono_best_ep
            best_select_score = mono_best_sc
            best_val_rho = primary_history["spearman_val"][max(0, best_epoch - 1)]
            best_yolo_val_rho = primary_history["spearman_yolo_val"][max(0, best_epoch - 1)]
            best_val_ndcg = primary_history["ndcg_yolo_val"][max(0, best_epoch - 1)]

        # 5. Regularized LinearRanker on all Ultra-V2 features (wd=0.40, feat_dropout=0.25)
        if arch == "shift_proof_ens":
            x_tr_t = torch.from_numpy(x_tr).to(device)
            x_va_t = torch.from_numpy(x_va).to(device)
            x_te_t = torch.from_numpy(x_te).to(device) if x_te is not None else None
            lin_net = LinearRankerNet(x_tr.shape[1], feat_dropout=0.25).to(device)
            opt_l = torch.optim.AdamW(lin_net.parameters(), lr=lr_lin, weight_decay=0.40)
            sched_l = torch.optim.lr_scheduler.CosineAnnealingLR(opt_l, T_max=epochs, eta_min=lr_lin * 0.05)
            sc_hist_l: list[float] = []
            lin_best_sc = -1e9
            lin_best_ep = 0
            for ep in range(1, epochs + 1):
                lin_net.train()
                if use_strat_batches:
                    perm_tr = rng_fold.permutation(tr_pos_train)
                    n_chunks = max(2, len(perm_tr) // 64)
                    for ch in np.array_split(perm_tr, n_chunks):
                        v_sub = (
                            tr_pos_val
                            if len(tr_pos_val) <= 48
                            else rng_fold.choice(tr_pos_val, size=48, replace=False)
                        )
                        b_idx = torch.from_numpy(np.concatenate([ch, v_sub])).to(device)
                        opt_l.zero_grad(set_to_none=True)
                        p_b = lin_net(x_tr_t[b_idx] + torch.randn_like(x_tr_t[b_idx]) * 0.10)
                        loss = crit_multi(p_b, y_tr_t[b_idx], s_tr_t[b_idx])
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(lin_net.parameters(), 2.0)
                        opt_l.step()
                else:
                    opt_l.zero_grad(set_to_none=True)
                    p_b = lin_net(x_tr_t + torch.randn_like(x_tr_t) * 0.10)
                    loss = crit_multi(p_b, y_tr_t, s_tr_t)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(lin_net.parameters(), 2.0)
                    opt_l.step()
                sched_l.step()

                lin_net.eval()
                with torch.no_grad():
                    pva_l = lin_net(x_va_t)
                    neg_lam_l = _val_neg_lambda(pva_l[:, 0], y_va_t[:, 0], va_yv_t)
                    sc_hist_l.append(neg_lam_l)
                    sm_l = float(np.mean(sc_hist_l[max(0, len(sc_hist_l) - ma_w) :]))
                    if (ep >= warmup_ep and math.isfinite(sm_l) and sm_l > lin_best_sc) or lin_state is None:
                        lin_best_sc = sm_l
                        lin_best_ep = ep
                        lin_state = {k: v.detach().cpu().clone() for k, v in lin_net.state_dict().items()}

            assert lin_state is not None
            lin_net.load_state_dict(lin_state)
            lin_net.eval()
            with torch.no_grad():
                lva_4 = lin_net(x_va_t).cpu().numpy()
                for c in range(4):
                    lva_4[:, c] = _standardize_1d(lva_4[:, c])
                oof_lin[va_idx] = lva_4
                if x_te_t is not None:
                    lte_4 = lin_net(x_te_t).cpu().numpy()
                    for c in range(4):
                        lte_4[:, c] = _standardize_1d(lte_4[:, c])
                    p_lin_te_l.append(lte_4)
                else:
                    lte_4 = None
            print(
                f"  => [Fold {fold_idx}/{len(folds)}] Best epochs: ResMLP={best_epoch} (MA{ma_w}={best_select_score:+.4f}), "
                f"MonoRank={mono_best_ep} ({mono_best_sc:+.4f}), LinRank={lin_best_ep} ({lin_best_sc:+.4f})"
            )
        else:
            lte_4 = None
            print(
                f"  => [Fold {fold_idx}/{len(folds)}] Reloaded BEST checkpoint @ ep {best_epoch:03d}/{epochs:03d} "
                f"| MA{ma_w}(-Lambda)={best_select_score:+.4f} | val_rho={best_yolo_val_rho:+.4f} | all_rho={best_val_rho:+.4f}"
            )

        # Per-fold fused test prediction (used to quantify cross-fold epistemic uncertainty for UCB!)
        if te is not None and pr_te is not None:
            if arch == "shift_proof_ens":
                assert m_te is not None and rte_4 is not None and k_te is not None and lte_4 is not None
                per_fold_fused_te.append(
                    fuse_predictions(
                        [pr_te, m_te, rte_4[:, 0], k_te, lte_4[:, 0]],
                        [0.25, 0.25, 0.20, 0.15, 0.15],
                        mode=fusion,
                        beta=fusion_beta,
                    )
                )
            elif arch == "ens_b_lse":
                assert m_te is not None and k_te is not None
                per_fold_fused_te.append(
                    fuse_predictions([pr_te, m_te, k_te], [0.35, 0.40, 0.25], mode=fusion, beta=fusion_beta)
                )
            else:
                assert rte_4 is not None
                per_fold_fused_te.append(rte_4[:, 0])

        torch.save(
            {
                "fold": fold_idx,
                "arch_name": arch,
                "best_epoch": best_epoch,
                "best_val_ndcg": best_val_ndcg,
                "best_yolo_val_spearman": best_yolo_val_rho,
                "best_val_spearman": best_val_rho,
                "best_select_score": best_select_score,
                "mono_state_dict": mono_state,
                "res_mlp_state_dict": res_state,
                "lin_rank_state_dict": lin_state,
                "feature_names": names,
                "mono_idx": mono_idx,
                "scaler_mean": scaler.mean_,
                "scaler_std": scaler.std_,
                "scaler_use_asinh": scaler.use_asinh,
            },
            out_dir / f"fold_{fold_idx}_best.pt",
        )

        fold_histories.append(primary_history)
        fold_best_metrics.append(
            {
                "fold": fold_idx,
                "best_epoch": best_epoch,
                "best_val_ndcg": best_val_ndcg,
                "best_yolo_val_spearman": best_yolo_val_rho,
                "best_val_spearman": best_val_rho,
                "best_select_score": best_select_score,
            }
        )

    # Assemble OOF [N_tv, 4] and Test [N_te, 4] predictions
    oof_preds = np.zeros((n_tv, 4), dtype=np.float32)
    if arch == "shift_proof_ens":
        oof_preds[:, 0] = fuse_predictions(
            [oof_prior, oof_mono, oof_res[:, 0], oof_krr, oof_lin[:, 0]],
            [0.25, 0.25, 0.20, 0.15, 0.15],
            mode=fusion,
            beta=fusion_beta,
        )
        oof_preds[:, 1:4] = 0.50 * oof_res[:, 1:4] + 0.50 * oof_lin[:, 1:4]
    elif arch == "ens_b_lse":
        oof_total = fuse_predictions([oof_prior, oof_mono, oof_krr], [0.35, 0.40, 0.25], mode=fusion, beta=fusion_beta)
        for c in range(4):
            oof_preds[:, c] = oof_total
    else:
        oof_preds = oof_res.copy()

    te_mean: np.ndarray | None = None
    te_std: np.ndarray | None = None
    if te is not None and n_te > 0:
        te_mean = np.zeros((n_te, 4), dtype=np.float32)
        te_std = np.zeros((n_te, 4), dtype=np.float32)
        if arch == "shift_proof_ens":
            p_pr = np.mean(p_prior_te_l, axis=0)
            p_mo = np.mean(p_mono_te_l, axis=0)
            p_re = np.mean(p_res_te_l, axis=0)  # [N_te, 4]
            p_kr = np.mean(p_krr_te_l, axis=0)
            p_li = np.mean(p_lin_te_l, axis=0)  # [N_te, 4]
            te_mean[:, 0] = fuse_predictions(
                [p_pr, p_mo, p_re[:, 0], p_kr, p_li[:, 0]],
                [0.25, 0.25, 0.20, 0.15, 0.15],
                mode=fusion,
                beta=fusion_beta,
            )
            te_mean[:, 1:4] = 0.50 * p_re[:, 1:4] + 0.50 * p_li[:, 1:4]
            te_std[:, 0] = np.std(np.stack(per_fold_fused_te, axis=0), axis=0).astype(np.float32)
            comp_folds = [0.50 * r[:, 1:4] + 0.50 * l[:, 1:4] for r, l in zip(p_res_te_l, p_lin_te_l)]
            te_std[:, 1:4] = np.std(np.stack(comp_folds, axis=0), axis=0).astype(np.float32)
        elif arch == "ens_b_lse":
            p_pr = np.mean(p_prior_te_l, axis=0)
            p_mo = np.mean(p_mono_te_l, axis=0)
            p_kr = np.mean(p_krr_te_l, axis=0)
            tot = fuse_predictions([p_pr, p_mo, p_kr], [0.35, 0.40, 0.25], mode=fusion, beta=fusion_beta)
            std_tot = np.std(np.stack(per_fold_fused_te, axis=0), axis=0).astype(np.float32)
            for c in range(4):
                te_mean[:, c] = tot
                te_std[:, c] = std_tot
        else:
            stacked = np.stack(p_res_te_l, axis=0)
            te_mean = stacked.mean(axis=0).astype(np.float32)
            te_std = stacked.std(axis=0).astype(np.float32)

    return oof_preds, te_mean, te_std, fold_histories, fold_best_metrics, loss_desc


# ---------------------------------------------------------------------------
# Training & Evaluation Loop
# ---------------------------------------------------------------------------


def train_and_evaluate(
    trainval_npz: Path,
    out_dir: Path,
    test_npz: Path | None = None,
    arch: str = "shift_proof_ens",
    epochs: int = 160,
    batch_size: int = 64,
    lr: float = 1.2e-3,
    weight_decay: float = 5e-2,
    dropout: float = 0.45,
    input_noise_std: float = 0.08,
    emb_noise_std: float = 0.05,
    hidden_tab: int = 192,
    hidden_neck: int = 64,
    hidden_cls: int = 32,
    hidden_hs: int = 64,
    n_folds: int = 5,
    seed: int = 42,
    ma_window: int | None = None,
    device_str: str = "",
    metrics_csv: Path | None = None,
    disable_metrics_csv: bool = False,
    val_weight: float = 0.85,
    lambda_weight: float = 0.60,
    listmle_weight: float = 0.40,
    listmle_topk: float = 0.35,
    fusion: str = "lse",
    fusion_beta: float = 1.5,
    ckpt_ma_window: int = 5,
    mono_l2: float = 0.35,
    top_gamma: float = 3.0,
    listnet_weight: float = 0.50,
    listnet_tau_y: float = 0.60,
    pinball_weight: float = 0.25,
    pinball_tau: float = 0.85,
    legacy_loss: bool = False,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    device = torch.device(
        device_str if device_str else ("cuda:0" if torch.cuda.is_available() else "cpu")
    )

    tv = load_al_npz(trainval_npz)
    te = load_al_npz(test_npz) if test_npz is not None else None
    has_test_labels = te is not None and bool(np.all(np.isfinite(te["y_mat"][:, 0])))

    n_tv = len(tv["image_ids"])
    d_tab = tv["X_tabular"].shape[1]
    d_p3 = tv["emb_p3"].shape[1]
    d_p4 = tv["emb_p4"].shape[1]
    d_p5 = tv["emb_p5"].shape[1]
    d_cls = tv["class_max_conf"].shape[1]
    has_hs = tv["emb_hs"] is not None and (te is None or te["emb_hs"] is not None)
    d_hs = int(tv["emb_hs"].shape[1]) if has_hs and tv["emb_hs"] is not None else 0

    folds = make_stratified_folds(tv["split_ids"], tv["y_mat"][:, 0], n_folds=n_folds, seed=seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    use_shift_proof = (arch in ("shift_proof_ens", "residual_mlp", "ens_b_lse")) and (not legacy_loss)
    te_mean: np.ndarray | None = None
    te_std: np.ndarray | None = None

    if use_shift_proof:
        (
            oof_preds,
            te_mean,
            te_std,
            fold_histories,
            fold_best_metrics,
            loss_desc,
        ) = _train_shift_proof_folds(
            tv=tv,
            te=te,
            folds=folds,
            out_dir=out_dir,
            arch=arch,
            epochs=epochs,
            lr=lr,
            val_weight=val_weight,
            lambda_weight=lambda_weight,
            listmle_weight=listmle_weight,
            listmle_topk=listmle_topk,
            fusion=fusion,
            fusion_beta=fusion_beta,
            ckpt_ma_window=ckpt_ma_window,
            mono_l2=mono_l2,
            seed=seed,
            device=device,
            has_test_labels=has_test_labels,
        )
        test_fold_preds: list[np.ndarray] = []
    else:
        _tmp_net = YOLOLossPredictorNet(
            d_tab=d_tab,
            d_p3=d_p3,
            d_p4=d_p4,
            d_p5=d_p5,
            d_cls=d_cls,
            d_hs=d_hs,
            hidden_tab=hidden_tab,
            hidden_neck=hidden_neck,
            hidden_cls=hidden_cls,
            hidden_hs=hidden_hs,
            dropout=dropout,
        )
        n_params = sum(p.numel() for p in _tmp_net.parameters())
        del _tmp_net

        loss_desc = (
            "legacy(RankNet+Huber)"
            if legacy_loss
            else f"TopHeavy(val_w={val_weight:.2f}, gamma={top_gamma:.1f}, listnet={listnet_weight:.2f}@tau={listnet_tau_y:.2f}, pinball={pinball_weight:.2f}@tau={pinball_tau:.2f})"
        )
        print(
            f"[init] Samples={n_tv} (train={int(np.sum(tv['split_ids']==0))}, "
            f"val={int(np.sum(tv['split_ids']==1))}) | d_tab={d_tab} | "
            f"P3/P4/P5/HS=({d_p3},{d_p4},{d_p5},{d_hs}) | folds={len(folds)} | device={device}\n"
            f"[init] Model=YOLOLossPredictorNet(tab={hidden_tab}, neck={hidden_neck}, hs={hidden_hs}, cls={hidden_cls}, "
            f"dropout={dropout:.2f}, params={n_params:,}) | epochs={epochs} | lr={lr:g} | wd={weight_decay:g}\n"
            f"[init] Objective={loss_desc}"
        )

        oof_preds = np.full((n_tv, 4), np.nan, dtype=np.float32)
        test_fold_preds = []
        fold_histories = []
        fold_best_metrics = []

        criterion = IntraSplitMultiTaskRankingLoss(
            val_weight=val_weight,
            top_gamma=top_gamma,
            listnet_weight=listnet_weight,
            listnet_tau_y=listnet_tau_y,
            pinball_weight=pinball_weight,
            pinball_tau=pinball_tau,
            legacy_mode=legacy_loss,
        )

    def _to_tensors(
        data_dict: dict[str, Any],
        indices: np.ndarray | None,
        scaler: RobustFeatureScaler,
        ref_y_stats: dict[int, tuple[np.ndarray, np.ndarray]] | None = None,
    ) -> tuple[dict[str, torch.Tensor | None], dict[int, tuple[np.ndarray, np.ndarray]]]:
        sl = slice(None) if indices is None else indices
        x_tab = scaler.transform_tabular(data_dict["X_tabular"][sl])
        p3 = scaler.normalize_embedding(data_dict["emb_p3"][sl])
        p4 = scaler.normalize_embedding(data_dict["emb_p4"][sl])
        p5 = scaler.normalize_embedding(data_dict["emb_p5"][sl])
        hs = (
            scaler.normalize_embedding(data_dict["emb_hs"][sl])
            if (has_hs and data_dict["emb_hs"] is not None)
            else None
        )
        cls_c = np.nan_to_num(data_dict["class_max_conf"][sl], nan=0.0).astype(np.float32)
        y_raw = data_dict["y_mat"][sl]
        s_ids = data_dict["split_ids"][sl]

        if np.all(np.isfinite(y_raw)):
            y_std, y_stats = standardize_targets_intra_split(
                y_raw, s_ids, ref_stats=ref_y_stats, use_log=legacy_loss
            )
        else:
            y_std = np.zeros_like(y_raw, dtype=np.float32)
            y_stats = ref_y_stats or {}

        tensors: dict[str, torch.Tensor | None] = {
            "x_tab": torch.from_numpy(x_tab).to(device),
            "p3": torch.from_numpy(p3).to(device),
            "p4": torch.from_numpy(p4).to(device),
            "p5": torch.from_numpy(p5).to(device),
            "hs": torch.from_numpy(hs).to(device) if hs is not None else None,
            "cls": torch.from_numpy(cls_c).to(device),
            "y_raw": torch.from_numpy(y_raw).to(device),
            "y_std": torch.from_numpy(y_std).to(device),
            "split_ids": torch.from_numpy(s_ids).to(device),
        }
        return tensors, y_stats

    def _forward_model(
        net: YOLOLossPredictorNet,
        t_dict: dict[str, torch.Tensor | None],
        b_idx: torch.Tensor | None = None,
        x_override: torch.Tensor | None = None,
        add_emb_noise: float = 0.0,
    ) -> torch.Tensor:
        if b_idx is None:
            x_in = x_override if x_override is not None else t_dict["x_tab"]
            return net(x_in, t_dict["p3"], t_dict["p4"], t_dict["p5"], t_dict["cls"], t_dict["hs"])
        x_in = x_override if x_override is not None else t_dict["x_tab"][b_idx]
        p3_in = t_dict["p3"][b_idx]
        p4_in = t_dict["p4"][b_idx]
        p5_in = t_dict["p5"][b_idx]
        cls_in = t_dict["cls"][b_idx]
        hs_in = t_dict["hs"][b_idx] if t_dict["hs"] is not None else None
        if add_emb_noise > 0.0:
            p3_in = p3_in + torch.randn_like(p3_in) * add_emb_noise
            p4_in = p4_in + torch.randn_like(p4_in) * add_emb_noise
            p5_in = p5_in + torch.randn_like(p5_in) * add_emb_noise
            if hs_in is not None:
                hs_in = hs_in + torch.randn_like(hs_in) * add_emb_noise
        return net(x_in, p3_in, p4_in, p5_in, cls_in, hs_in)

    warmup_epochs = min(15, max(1, epochs // 15))

    def _lr_lambda(ep: int) -> float:
        if ep < warmup_epochs:
            return float(ep + 1) / float(warmup_epochs)
        progress = float(ep - warmup_epochs) / float(max(1, epochs - warmup_epochs))
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * progress))

    for fold_idx, (tr_idx, va_idx) in enumerate([] if use_shift_proof else folds, start=1):
        print(f"\n--- Fold {fold_idx}/{len(folds)} (train={len(tr_idx)}, val={len(va_idx)}) ---")
        torch.manual_seed(seed + fold_idx)

        scaler = RobustFeatureScaler(use_asinh=not legacy_loss).fit(tv["X_tabular"][tr_idx])
        tr_t, tr_y_stats = _to_tensors(tv, tr_idx, scaler, ref_y_stats=None)
        va_t, _ = _to_tensors(tv, va_idx, scaler, ref_y_stats=tr_y_stats)
        te_t, _ = _to_tensors(te, None, scaler, ref_y_stats=tr_y_stats) if te is not None else (None, {})

        model = YOLOLossPredictorNet(
            d_tab=d_tab,
            d_p3=d_p3,
            d_p4=d_p4,
            d_p5=d_p5,
            d_cls=d_cls,
            d_hs=d_hs,
            hidden_tab=hidden_tab,
            hidden_neck=hidden_neck,
            hidden_cls=hidden_cls,
            hidden_hs=hidden_hs,
            dropout=dropout,
        ).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

        history: dict[str, list[float]] = {
            "loss_train": [],
            "loss_val": [],
            "spearman_train": [],
            "spearman_val": [],
            "spearman_yolo_val": [],
            "ndcg_yolo_val": [],
            "spearman_test": [],
        }

        best_select_score = -1e9
        best_val_rho = -2.0
        best_yolo_val_rho = float("nan")
        best_val_ndcg = float("nan")
        best_epoch = 0
        best_state: dict[str, torch.Tensor] | None = None
        va_y_total_np = tv["y_mat"][va_idx, 0]
        va_is_yolo_val = tv["split_ids"][va_idx] == 1
        tr_y_total_np = tv["y_mat"][tr_idx, 0]
        te_y_total_np = te["y_mat"][:, 0] if (te is not None and has_test_labels) else None

        tr_split_np = tv["split_ids"][tr_idx]
        tr_pos_train = np.where(tr_split_np == 0)[0]
        tr_pos_val = np.where(tr_split_np == 1)[0]
        use_stratified_batches = (not legacy_loss) and (len(tr_pos_val) >= 4) and (len(tr_pos_train) >= 4)

        n_tr = len(tr_idx)
        rng_fold = np.random.default_rng(seed + fold_idx * 101)

        for epoch in range(1, epochs + 1):
            model.train()
            epoch_losses: list[float] = []

            if use_stratified_batches:
                # Guarantee unseen-val samples inside every mini-batch for clean val-vs-val top-heavy gradients
                perm_tr = rng_fold.permutation(tr_pos_train)
                tr_chunk_sz = max(16, batch_size - min(32, len(tr_pos_val)))
                n_chunks = max(1, (len(perm_tr) + tr_chunk_sz - 1) // tr_chunk_sz)
                batch_arrays: list[np.ndarray] = []
                for ch in np.array_split(perm_tr, n_chunks):
                    v_sub = (
                        tr_pos_val
                        if len(tr_pos_val) <= 32
                        else rng_fold.choice(tr_pos_val, size=32, replace=False)
                    )
                    batch_arrays.append(np.concatenate([ch, v_sub]))
            else:
                perm = rng_fold.permutation(n_tr)
                batch_arrays = [
                    perm[s : s + batch_size]
                    for s in range(0, n_tr, batch_size)
                    if len(perm[s : s + batch_size]) >= 4
                ]

            for b_np in batch_arrays:
                b_idx = torch.from_numpy(b_np).to(device)
                x_b = tr_t["x_tab"][b_idx]
                if input_noise_std > 0.0:
                    x_b = x_b + torch.randn_like(x_b) * input_noise_std

                optimizer.zero_grad(set_to_none=True)
                preds = _forward_model(
                    model, tr_t, b_idx=b_idx, x_override=x_b, add_emb_noise=emb_noise_std
                )
                loss = criterion(preds, tr_t["y_raw"][b_idx], tr_t["y_std"][b_idx], tr_t["split_ids"][b_idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                optimizer.step()
                epoch_losses.append(float(loss.item()))

            scheduler.step()

            # Evaluation at every epoch -> exact Spearman rho + Top-K NDCG on unseen val
            model.eval()
            with torch.no_grad():
                p_tr = _forward_model(model, tr_t)
                p_va = _forward_model(model, va_t)
                val_loss = float(criterion(p_va, va_t["y_raw"], va_t["y_std"], va_t["split_ids"]).item())

                p_tr_np = p_tr[:, 0].cpu().numpy()
                p_va_np = p_va[:, 0].cpu().numpy()

                rho_tr = spearmanr_score(tr_y_total_np, p_tr_np)
                rho_va = spearmanr_score(va_y_total_np, p_va_np)
                if int(np.sum(va_is_yolo_val)) >= 3:
                    rho_yv = spearmanr_score(va_y_total_np[va_is_yolo_val], p_va_np[va_is_yolo_val])
                    ndcg_yv = ndcg_at_frac(va_y_total_np[va_is_yolo_val], p_va_np[va_is_yolo_val], frac=0.25)
                else:
                    rho_yv = float("nan")
                    ndcg_yv = float("nan")

                if te_t is not None and te_y_total_np is not None:
                    p_te = _forward_model(model, te_t)
                    rho_te = spearmanr_score(te_y_total_np, p_te[:, 0].cpu().numpy())
                else:
                    rho_te = float("nan")

            mean_tr_loss = float(np.mean(epoch_losses)) if epoch_losses else 0.0
            history["loss_train"].append(mean_tr_loss)
            history["loss_val"].append(val_loss)
            history["spearman_train"].append(rho_tr)
            history["spearman_val"].append(rho_va)
            history["spearman_yolo_val"].append(rho_yv)
            history["ndcg_yolo_val"].append(ndcg_yv)
            history["spearman_test"].append(rho_te)

            # Prioritize unseen-val Top-K NDCG (60% total NDCG weight) with Spearman stability to prevent small-val lucky spikes
            ndcg_all = ndcg_at_frac(va_y_total_np, p_va_np, frac=0.20)
            if legacy_loss:
                select_score = rho_va
            elif int(np.sum(va_is_yolo_val)) >= 5 and math.isfinite(ndcg_yv) and math.isfinite(rho_yv):
                sc_all = 0.50 * ndcg_all + 0.50 * rho_va
                select_score = 0.50 * ndcg_yv + 0.30 * rho_yv + 0.20 * sc_all
            else:
                select_score = 0.60 * ndcg_all + 0.40 * rho_va

            is_best = False
            if math.isfinite(select_score) and select_score > best_select_score:
                best_select_score = select_score
                best_val_rho = rho_va
                best_yolo_val_rho = rho_yv
                best_val_ndcg = ndcg_yv if math.isfinite(ndcg_yv) else ndcg_all
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                is_best = True

            # Print every best checkpoint improvement plus periodic progress lines
            log_stride = 10 if epochs > 150 else 1
            if is_best or epoch == 1 or epoch == epochs or (epoch % log_stride == 0):
                te_str = f" | spearman_test={rho_te:+.4f}" if not math.isnan(rho_te) else ""
                yv_str = (
                    f" (val_rho={rho_yv:+.4f}, ndcg={ndcg_yv:.3f})"
                    if not math.isnan(rho_yv)
                    else f" (ndcg={ndcg_all:.3f})"
                )
                best_tag = "  *BEST*" if is_best else ""
                print(
                    f"  Epoch {epoch:03d}/{epochs:03d} | loss_tr={mean_tr_loss:.4f} "
                    f"| loss_va={val_loss:.4f} | spearman_tr={rho_tr:+.4f} "
                    f"| spearman_va={rho_va:+.4f}{yv_str}{te_str}{best_tag}"
                )

        assert best_state is not None
        model.load_state_dict(best_state)
        model.eval()
        yv_best_str = f" | val_rho={best_yolo_val_rho:+.4f}" if math.isfinite(best_yolo_val_rho) else ""
        print(
            f"  => [Fold {fold_idx}/{len(folds)}] Reloaded BEST checkpoint @ epoch {best_epoch:03d}/{epochs:03d} "
            f"| val_ndcg={best_val_ndcg:.4f}{yv_best_str} | all_rho={best_val_rho:+.4f} "
            f"| select_score={best_select_score:.4f}"
        )
        torch.save(
            {
                "fold": fold_idx,
                "best_epoch": best_epoch,
                "best_val_ndcg": best_val_ndcg,
                "best_yolo_val_spearman": best_yolo_val_rho,
                "best_val_spearman": best_val_rho,
                "best_select_score": best_select_score,
                "model_state_dict": best_state,
                "scaler_mean": scaler.mean_,
                "scaler_std": scaler.std_,
                "scaler_use_asinh": scaler.use_asinh,
                "arch": {
                    "d_tab": d_tab,
                    "d_p3": d_p3,
                    "d_p4": d_p4,
                    "d_p5": d_p5,
                    "d_cls": d_cls,
                    "d_hs": d_hs,
                    "hidden_tab": hidden_tab,
                    "hidden_neck": hidden_neck,
                    "hidden_cls": hidden_cls,
                    "hidden_hs": hidden_hs,
                    "dropout": dropout,
                },
            },
            out_dir / f"fold_{fold_idx}_best.pt",
        )

        with torch.no_grad():
            oof_fold = _forward_model(model, va_t).cpu().numpy()
            oof_preds[va_idx] = oof_fold
            if te_t is not None:
                te_pred = _forward_model(model, te_t).cpu().numpy()
                test_fold_preds.append(te_pred)

        fold_histories.append(history)
        fold_best_metrics.append(
            {
                "fold": fold_idx,
                "best_epoch": best_epoch,
                "best_val_ndcg": best_val_ndcg,
                "best_yolo_val_spearman": best_yolo_val_rho,
                "best_val_spearman": best_val_rho,
                "best_select_score": best_select_score,
            }
        )

    # --- Global Out-Of-Fold evaluation on train+val ---
    valid_oof = np.isfinite(oof_preds[:, 0])
    oof_npz_out = out_dir / "oof_predictions.npz"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        oof_npz_out,
        image_ids=np.array(tv["image_ids"]),
        splits=np.array(tv["splits_str"]),
        split_ids=tv["split_ids"].astype(np.int64),
        pred_loss_total=oof_preds[:, 0].astype(np.float32),
        pred_loss_box=oof_preds[:, 1].astype(np.float32),
        pred_loss_cls=oof_preds[:, 2].astype(np.float32),
        pred_loss_dfl=oof_preds[:, 3].astype(np.float32),
        y_loss_total_true=tv["y_mat"][:, 0].astype(np.float32),
        y_loss_box_true=tv["y_mat"][:, 1].astype(np.float32),
        y_loss_cls_true=tv["y_mat"][:, 2].astype(np.float32),
        y_loss_dfl_true=tv["y_mat"][:, 3].astype(np.float32),
    )

    oof_rho_total = spearmanr_score(tv["y_mat"][valid_oof, 0], oof_preds[valid_oof, 0])
    oof_rho_box = spearmanr_score(tv["y_mat"][valid_oof, 1], oof_preds[valid_oof, 1])
    oof_rho_cls = spearmanr_score(tv["y_mat"][valid_oof, 2], oof_preds[valid_oof, 2])
    oof_rho_dfl = spearmanr_score(tv["y_mat"][valid_oof, 3], oof_preds[valid_oof, 3])

    yolo_val_mask = valid_oof & (tv["split_ids"] == 1)
    oof_rho_yolo_val = (
        spearmanr_score(tv["y_mat"][yolo_val_mask, 0], oof_preds[yolo_val_mask, 0])
        if int(np.sum(yolo_val_mask)) >= 3
        else float("nan")
    )
    oof_ndcg_yolo_val = (
        ndcg_at_frac(tv["y_mat"][yolo_val_mask, 0], oof_preds[yolo_val_mask, 0], frac=0.20)
        if int(np.sum(yolo_val_mask)) >= 3
        else float("nan")
    )

    # Plots: Spearman per epoch + Moving Average sorted by predicted loss
    plot_spearman_per_epoch(fold_histories, out_dir / "spearman_per_epoch.png")
    ma_oof_stats = plot_moving_average_sorted(
        y_true=tv["y_mat"][valid_oof, 0],
        y_pred=oof_preds[valid_oof, 0],
        out_path=out_dir / "moving_average_sorted_oof.png",
        title_prefix="Out-Of-Fold (train+val)",
        window=ma_window,
    )

    if int(np.sum(yolo_val_mask)) >= 5:
        plot_moving_average_sorted(
            y_true=tv["y_mat"][yolo_val_mask, 0],
            y_pred=oof_preds[yolo_val_mask, 0],
            out_path=out_dir / "moving_average_sorted_yolo_val.png",
            title_prefix="RF-DETR Val (images non vues)",
            window=min(ma_window, 15) if ma_window else max(5, int(np.sum(yolo_val_mask)) // 6),
        )

    # --- Ensemble predictions on test pool ---
    test_summary: dict[str, Any] | None = None
    if te is not None and (te_mean is not None or test_fold_preds):
        if te_mean is None or te_std is None:
            stacked_te = np.stack(test_fold_preds, axis=0)  # [K, N_test, 4]
            te_mean = stacked_te.mean(axis=0)  # [N_test, 4]
            te_std = stacked_te.std(axis=0)  # [N_test, 4]
        sorted_desc_idx = np.argsort(-te_mean[:, 0])

        npz_out = out_dir / "test_predictions.npz"
        np.savez_compressed(
            npz_out,
            image_ids=np.array(te["image_ids"]),
            pred_loss_total=te_mean[:, 0].astype(np.float32),
            pred_loss_total_std=te_std[:, 0].astype(np.float32),
            pred_loss_box=te_mean[:, 1].astype(np.float32),
            pred_loss_cls=te_mean[:, 2].astype(np.float32),
            pred_loss_dfl=te_mean[:, 3].astype(np.float32),
            sorted_desc_indices=sorted_desc_idx.astype(np.int64),
            y_loss_total_true=te["y_mat"][:, 0].astype(np.float32),
            y_loss_box_true=te["y_mat"][:, 1].astype(np.float32),
            y_loss_cls_true=te["y_mat"][:, 2].astype(np.float32),
            y_loss_dfl_true=te["y_mat"][:, 3].astype(np.float32),
        )

        # Also export a human-readable CSV sorted from highest to lowest predicted loss
        csv_out = out_dir / "test_predictions.csv"
        with csv_out.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "rank",
                    "image_id",
                    "pred_loss_total",
                    "pred_loss_total_std",
                    "pred_loss_box",
                    "pred_loss_cls",
                    "pred_loss_dfl",
                    "true_loss_total",
                    "true_loss_box",
                    "true_loss_cls",
                    "true_loss_dfl",
                ]
            )
            for rank, idx in enumerate(sorted_desc_idx, start=1):
                i = int(idx)
                writer.writerow(
                    [
                        rank,
                        te["image_ids"][i],
                        f"{float(te_mean[i, 0]):.6f}",
                        f"{float(te_std[i, 0]):.6f}",
                        f"{float(te_mean[i, 1]):.6f}",
                        f"{float(te_mean[i, 2]):.6f}",
                        f"{float(te_mean[i, 3]):.6f}",
                        f"{float(te['y_mat'][i, 0]):.6f}" if np.isfinite(te["y_mat"][i, 0]) else "",
                        f"{float(te['y_mat'][i, 1]):.6f}" if np.isfinite(te["y_mat"][i, 1]) else "",
                        f"{float(te['y_mat'][i, 2]):.6f}" if np.isfinite(te["y_mat"][i, 2]) else "",
                        f"{float(te['y_mat'][i, 3]):.6f}" if np.isfinite(te["y_mat"][i, 3]) else "",
                    ]
                )

        test_summary = {
            "num_test_images": len(te["image_ids"]),
            "predictions_npz": str(npz_out.resolve()),
            "predictions_csv": str(csv_out.resolve()),
        }
        if has_test_labels:
            yt_te = te["y_mat"][:, 0]
            yp_te = te_mean[:, 0]
            te_rho_total = spearmanr_score(yt_te, yp_te)
            te_rho_box = spearmanr_score(te["y_mat"][:, 1], te_mean[:, 1])
            te_rho_cls = spearmanr_score(te["y_mat"][:, 2], te_mean[:, 2])
            te_rho_dfl = spearmanr_score(te["y_mat"][:, 3], te_mean[:, 3])
            te_pearson_total = pearsonr_numpy(yt_te, yp_te)
            te_kendall_total = kendalltau_b_numpy(yt_te, yp_te)
            te_ndcg20 = ndcg_at_frac(yt_te, yp_te, frac=0.20)
            te_top5 = top_k_capture_metrics(yt_te, yp_te, frac=0.05)
            te_top10 = top_k_capture_metrics(yt_te, yp_te, frac=0.10)
            te_top20 = top_k_capture_metrics(yt_te, yp_te, frac=0.20)
            te_img_prec = te.get("img_precision_at_025")
            te_img_f1 = te.get("img_f1_at_025")
            top_n_stats = {
                k_n: top_n_capture_metrics(
                    yt_te, yp_te, k=k_n, img_precision=te_img_prec, img_f1=te_img_f1
                )
                for k_n in (50, 100, 200, 500)
            }
            k100 = min(100, len(yt_te))
            ord_p_te = np.argsort(-yp_te)
            t95_thr = float(np.quantile(yt_te, 0.95))
            top100_in_true_top5 = float(np.mean(yt_te[ord_p_te[:k100]] >= t95_thr))
            ma_te_stats = plot_moving_average_sorted(
                y_true=yt_te,
                y_pred=yp_te,
                out_path=out_dir / "moving_average_sorted_test.png",
                title_prefix="Test Pool (ensemble)",
                window=ma_window,
            )
            test_summary.update(
                {
                    "spearman_total": te_rho_total,
                    "spearman_box": te_rho_box,
                    "spearman_cls": te_rho_cls,
                    "spearman_dfl": te_rho_dfl,
                    "pearson_total": te_pearson_total,
                    "kendall_total": te_kendall_total,
                    "ndcg20_total": te_ndcg20,
                    "top50": top_n_stats[50],
                    "top100": top_n_stats[100],
                    "top200": top_n_stats[200],
                    "top500": top_n_stats[500],
                    "top100_mean_true_loss": top_n_stats[100]["mean_loss"],
                    "top100_oracle_capture_ratio": top_n_stats[100]["oracle_ratio"],
                    "top100_in_true_top5_rate": top100_in_true_top5,
                    "top5_oracle_capture_ratio": te_top5["oracle_capture_ratio"],
                    "top10_lift": te_top10["lift_vs_random"],
                    "top10_oracle_capture_ratio": te_top10["oracle_capture_ratio"],
                    "top20_oracle_capture_ratio": te_top20["oracle_capture_ratio"],
                    "moving_average_stats": ma_te_stats,
                }
            )

    summary = {
        "trainval_npz": str(trainval_npz.resolve()),
        "test_npz": str(test_npz.resolve()) if test_npz is not None else None,
        "out_dir": str(out_dir.resolve()),
        "n_folds": len(folds),
        "epochs": epochs,
        "objective": loss_desc,
        "oof_spearman": {
            "total": oof_rho_total,
            "box": oof_rho_box,
            "cls": oof_rho_cls,
            "dfl": oof_rho_dfl,
            "yolo_val_only": oof_rho_yolo_val,
            "yolo_val_ndcg20": oof_ndcg_yolo_val,
        },
        "oof_moving_average_stats": ma_oof_stats,
        "fold_best_metrics": fold_best_metrics,
        "test_evaluation": test_summary,
        "fold_histories": fold_histories,
    }
    (out_dir / "history_and_metrics.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )

    print("\n=== Loss Predictor Summary ===")
    print(
        f"OOF Spearman ρ (train+val): total={oof_rho_total:.4f} "
        f"(box={oof_rho_box:.4f}, cls={oof_rho_cls:.4f}, giou={oof_rho_dfl:.4f})"
    )
    if not math.isnan(oof_rho_yolo_val):
        print(f"OOF Unseen Val:             Spearman ρ={oof_rho_yolo_val:.4f} | NDCG@20%={oof_ndcg_yolo_val:.4f}")
    if test_summary:
        print(f"Test predictions NPZ:       {test_summary['predictions_npz']}")
        print(f"Test predictions CSV:       {test_summary['predictions_csv']}")
        if "spearman_total" in test_summary:
            print(
                f"Test Ensemble Spearman ρ:   total={test_summary['spearman_total']:.4f} "
                f"(box={test_summary['spearman_box']:.4f}, "
                f"cls={test_summary['spearman_cls']:.4f}, "
                f"giou={test_summary['spearman_dfl']:.4f})"
            )
            print(
                f"Test Ensemble Rank/Gain:    Pearson r={test_summary['pearson_total']:.4f} | "
                f"Kendall τ={test_summary['kendall_total']:.4f} | "
                f"NDCG@20%={test_summary['ndcg20_total']:.4f}"
            )
            print(
                f"Test Upper-Tail Capture:    Top-5%={test_summary['top5_oracle_capture_ratio']*100:.1f}% | "
                f"Top-10%={test_summary['top10_oracle_capture_ratio']*100:.1f}% (lift={test_summary['top10_lift']:.2f}x) | "
                f"Top-20%={test_summary['top20_oracle_capture_ratio']*100:.1f}%"
            )
            print("Test Top-N Worst Selection:")
            for k_n in (50, 100, 200, 500):
                st = test_summary[f"top{k_n}"]
                det_str = (
                    f" | det_P={st['det_precision']:.3f}, det_F1={st['det_f1']:.3f}"
                    if math.isfinite(st["det_precision"])
                    else ""
                )
                print(
                    f"  Top-{k_n:<3d}: mean_loss={st['mean_loss']:.3f} (oracle={st['oracle_mean_loss']:.3f}, "
                    f"eff={st['oracle_ratio']*100:.1f}%, lift={st['lift_vs_random']:.2f}x) | "
                    f"P@{k_n}={st['precision_at_k']*100:.1f}% | in_true_top10%={st['in_true_top10pct']*100:.1f}%{det_str}"
                )
    print(f"Plots saved in:             {out_dir.resolve()}")

    if not disable_metrics_csv:
        csv_target = metrics_csv if metrics_csv is not None else DEFAULT_METRICS_CSV
        predictor_row: dict[str, Any] = {
            "predictor_oof_spearman_total": oof_rho_total,
            "predictor_oof_spearman_box": oof_rho_box,
            "predictor_oof_spearman_cls": oof_rho_cls,
            "predictor_oof_spearman_dfl": oof_rho_dfl,
            "predictor_oof_spearman_yolo_val": oof_rho_yolo_val,
            "predictor_oof_ndcg20_yolo_val": oof_ndcg_yolo_val,
        }
        if test_summary and "spearman_total" in test_summary:
            t50 = test_summary["top50"]
            t100 = test_summary["top100"]
            t200 = test_summary["top200"]
            t500 = test_summary["top500"]
            predictor_row.update(
                {
                    "predictor_test_spearman_total": test_summary["spearman_total"],
                    "predictor_test_spearman_box": test_summary["spearman_box"],
                    "predictor_test_spearman_cls": test_summary["spearman_cls"],
                    "predictor_test_spearman_dfl": test_summary["spearman_dfl"],
                    "predictor_test_pearson_total": test_summary["pearson_total"],
                    "predictor_test_kendall_total": test_summary["kendall_total"],
                    "predictor_test_ndcg20": test_summary["ndcg20_total"],
                    "predictor_test_top10_lift": test_summary["top10_lift"],
                    "predictor_test_top10_oracle_ratio": test_summary["top10_oracle_capture_ratio"],
                    "predictor_test_top20_oracle_ratio": test_summary["top20_oracle_capture_ratio"],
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
            csv_path=csv_target,
            test_npz_resolved=str(test_npz.resolve()) if test_npz is not None else None,
            predictor_metrics=predictor_row,
            fallback_row_meta=fallback_meta or None,
        )
        print(f"Metrics CSV ({action:7s}):     run #{run_id} -> {csv_target.resolve()}")

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train Shift-Proof RF-DETR Loss Predictor (Ultra-V2/G7/Mono42 + LambdaNDCG+ListMLE + MA5(-LambdaLoss))."
    )
    parser.add_argument(
        "--trainval-npz",
        type=Path,
        default=Path("data/al_features_rf_detr_trainval.npz"),
        help="Input .npz with train+val features and losses (default: data/al_features_rf_detr_trainval.npz)",
    )
    parser.add_argument(
        "--test-npz",
        type=Path,
        default=None,
        help="Optional test .npz for ensemble loss prediction (and benchmark plot if labeled)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("runs/rf_detr/loss_predictor"),
        help="Directory for checkpoints, metrics JSON, predictions, and plots (default: runs/rf_detr/loss_predictor)",
    )
    parser.add_argument(
        "--arch",
        type=str,
        default="shift_proof_ens",
        choices=("shift_proof_ens", "residual_mlp", "ens_b_lse", "legacy_bignet"),
        help="Predictor architecture: shift_proof_ens (default ENS_C_LSE) | residual_mlp | ens_b_lse | legacy_bignet",
    )
    parser.add_argument("--epochs", type=int, default=160, help="Training epochs per fold (default: 160)")
    parser.add_argument("--batch-size", type=int, default=64, help="Mini-batch size (default: 64)")
    parser.add_argument("--lr", type=float, default=1.2e-3, help="AdamW learning rate (default: 1.2e-3)")
    parser.add_argument("--weight-decay", type=float, default=5e-2, help="AdamW weight decay (legacy_bignet, default: 5e-2)")
    parser.add_argument("--dropout", type=float, default=0.45, help="Dropout probability (legacy_bignet, default: 0.45)")
    parser.add_argument("--hidden-tab", type=int, default=192, help="Tabular & fusion hidden width (legacy_bignet, default: 192)")
    parser.add_argument("--hidden-neck", type=int, default=64, help="Neck P3/P4/P5 attention encoder width (legacy_bignet, default: 64)")
    parser.add_argument("--hidden-cls", type=int, default=32, help="Class confidence encoder width (legacy_bignet, default: 32)")
    parser.add_argument("--hidden-hs", type=int, default=64, help="Decoder hs embedding encoder width (legacy_bignet, default: 64)")
    parser.add_argument("--n-folds", type=int, default=5, help="Stratified K-folds on train+val (default: 5; use 1 for train->val)")
    parser.add_argument("--val-weight", type=float, default=0.85, help="Gradient weight on unseen val split vs train split (default: 0.85)")
    parser.add_argument("--lambda-weight", type=float, default=0.60, help="Weight on LambdaNDCG(y^1.5) loss (default: 0.60)")
    parser.add_argument("--listmle-weight", type=float, default=0.40, help="Weight on truncated Top-K ListMLE loss (default: 0.40)")
    parser.add_argument("--listmle-topk", type=float, default=0.35, help="Top-K fraction for ListMLE loss (default: 0.35)")
    parser.add_argument(
        "--fusion",
        type=str,
        default="lse",
        choices=("lse", "linear", "power_rank"),
        help="Tail-preserving ensemble fusion mode: lse (default) | linear | power_rank",
    )
    parser.add_argument("--fusion-beta", type=float, default=1.5, help="LogSumExp temperature / PowerRank exponent (default: 1.5)")
    parser.add_argument("--ckpt-ma-window", type=int, default=5, help="Causal moving-average window for -LambdaLoss checkpoint selection (default: 5)")
    parser.add_argument("--mono-l2", type=float, default=0.35, help="L2 shrinkage toward uniform positive prior in MonotonicRiskNet (default: 0.35)")
    parser.add_argument("--top-gamma", type=float, default=3.0, help="Legacy Top-Heavy pairwise upper-tail exponent (default: 3.0)")
    parser.add_argument("--listnet-weight", type=float, default=0.50, help="Legacy ListNet cross-entropy weight (default: 0.50)")
    parser.add_argument("--listnet-tau", type=float, default=0.60, help="Legacy ListNet temperature (default: 0.60)")
    parser.add_argument("--pinball-weight", type=float, default=0.25, help="Legacy asymmetric Pinball weight (default: 0.25)")
    parser.add_argument("--pinball-tau", type=float, default=0.85, help="Legacy Pinball quantile (default: 0.85)")
    parser.add_argument("--legacy-loss", action="store_true", help="Revert to legacy BigNet + symmetric RankNet + log1p Huber loss")
    parser.add_argument("--ma-window", type=int, default=None, help="Sliding moving average window size (default: auto)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--device", type=str, default="", help="Device, e.g. '0' or 'cpu' (default: auto)")
    parser.add_argument(
        "--metrics-csv",
        type=Path,
        default=None,
        help="Iterative CSV path to update with Loss Predictor Spearman metrics (default: performances_rf_detr.csv)",
    )
    parser.add_argument(
        "--no-metrics-csv",
        action="store_true",
        help="Disable updating the iterative performances CSV",
    )
    args = parser.parse_args()

    train_and_evaluate(
        trainval_npz=args.trainval_npz,
        out_dir=args.out_dir,
        test_npz=args.test_npz,
        arch=args.arch,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        dropout=args.dropout,
        hidden_tab=args.hidden_tab,
        hidden_neck=args.hidden_neck,
        hidden_cls=args.hidden_cls,
        hidden_hs=args.hidden_hs,
        n_folds=args.n_folds,
        seed=args.seed,
        ma_window=args.ma_window,
        device_str=args.device,
        metrics_csv=args.metrics_csv,
        disable_metrics_csv=args.no_metrics_csv,
        val_weight=args.val_weight,
        lambda_weight=args.lambda_weight,
        listmle_weight=args.listmle_weight,
        listmle_topk=args.listmle_topk,
        fusion=args.fusion,
        fusion_beta=args.fusion_beta,
        ckpt_ma_window=args.ckpt_ma_window,
        mono_l2=args.mono_l2,
        top_gamma=args.top_gamma,
        listnet_weight=args.listnet_weight,
        listnet_tau_y=args.listnet_tau,
        pinball_weight=args.pinball_weight,
        pinball_tau=args.pinball_tau,
        legacy_loss=args.legacy_loss,
    )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Deep Learning Loss Predictor for RF-DETR Active Learning (trained on train+val .npz).

Architecture: `YOLOLossPredictorNet` (multi-scale DINOv2/Projector + Tabular + Class Profile)
  - Branch 1 (Multi-Scale DINOv2 + Projector Neck P3/P4/P5): Scale-specific projections + attention fusion
  - Branch 2 (Tabular SOTA features): Feature-gated residual MLP (IA-BCE, inter-layer loc, TTA, queries, novelty, image)
  - Branch 3 (Class profile): Per-class confidence encoder (differentiable difficulty calibration)
  - Multi-Task Head: Jointly predicts (total, box_l1, cls_ce, giou) difficulty scores

Training Objective: `IntraSplitMultiTaskRankingLoss`
  - Pairwise RankNet loss computed strictly within identical dataset splits (train-vs-train,
    val-vs-val) to eliminate the train/val memorization offset while maximizing rank correlation.
  - Auxiliary intra-split standardized Huber loss on log1p(loss) to keep output scales well-behaved.

Outputs (in --out-dir, default: runs/rf_detr/loss_predictor):
  - Best checkpoints per fold (`fold_k_best.pt`) selected by validation Spearman rho
  - Epoch-by-epoch Spearman rho logs & plot (`spearman_per_epoch.png`)
  - Moving-average plot of true loss sorted by predicted loss vs true loss (`moving_average_sorted_oof.png`
    and `moving_average_sorted_test.png` when labeled test .npz is provided)
  - Ensemble predictions on test pool (`test_predictions.npz`) when `--test-npz` is provided

Usage:
    python scripts/RF_DETR/active_learning/train_loss_predictor.py \
        --trainval-npz data/al_features_rf_detr_trainval.npz \
        --test-npz data/al_features_rf_detr_test.npz \
        --epochs 120 --n-folds 5 --out-dir runs/rf_detr/loss_predictor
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
        update_or_append_predictor_metrics,
    )
except ImportError:
    from metrics_logger import (
        DEFAULT_METRICS_CSV,
        kendalltau_b_numpy,
        pearsonr_numpy,
        top_k_capture_metrics,
        update_or_append_predictor_metrics,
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
    """Standardize tabular features (median/IQR-safe + z-score + clipping) & L2-normalize embeddings."""

    def __init__(self, clip_val: float = 5.0) -> None:
        self.clip_val = clip_val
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
) -> tuple[np.ndarray, dict[int, tuple[np.ndarray, np.ndarray]]]:
    """Compute intra-split z-scored log1p(loss) targets [N, 4] to remove train/val offset."""
    y_log = np.log1p(np.maximum(y_mat, 0.0)).astype(np.float32)
    out = np.zeros_like(y_log, dtype=np.float32)
    stats: dict[int, tuple[np.ndarray, np.ndarray]] = {} if ref_stats is None else dict(ref_stats)

    for sid in np.unique(split_ids):
        mask = split_ids == sid
        if ref_stats is None or int(sid) not in stats:
            mu = y_log[mask].mean(axis=0, keepdims=True)
            sd = y_log[mask].std(axis=0, keepdims=True)
            sd = np.where(sd < 1e-6, 1.0, sd).astype(np.float32)
            stats[int(sid)] = (mu.astype(np.float32), sd)
        mu, sd = stats[int(sid)]
        out[mask] = (y_log[mask] - mu) / sd
    return out, stats


# ---------------------------------------------------------------------------
# Deep Learning Model: Multi-Branch Gated Attention YOLO Loss Predictor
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
    """Project P3, P4, P5 Neck embeddings and fuse via learned scale attention."""

    def __init__(self, d_p3: int, d_p4: int, d_p5: int, d_out: int = 32, dropout: float = 0.30) -> None:
        super().__init__()
        self.proj_p3 = nn.Sequential(nn.Linear(d_p3, d_out), nn.LayerNorm(d_out), nn.SiLU(), nn.Dropout(dropout))
        self.proj_p4 = nn.Sequential(nn.Linear(d_p4, d_out), nn.LayerNorm(d_out), nn.SiLU(), nn.Dropout(dropout))
        self.proj_p5 = nn.Sequential(nn.Linear(d_p5, d_out), nn.LayerNorm(d_out), nn.SiLU(), nn.Dropout(dropout))
        self.attn_score = nn.Sequential(nn.Linear(d_out, d_out // 2), nn.Tanh(), nn.Linear(d_out // 2, 1))

    def forward(self, p3: torch.Tensor, p4: torch.Tensor, p5: torch.Tensor) -> torch.Tensor:
        h3 = self.proj_p3(p3)
        h4 = self.proj_p4(p4)
        h5 = self.proj_p5(p5)
        stacked = torch.stack([h3, h4, h5], dim=1)  # [B, 3, d_out]
        weights = torch.softmax(self.attn_score(stacked), dim=1)  # [B, 3, 1]
        return torch.sum(stacked * weights, dim=1)  # [B, d_out]


class YOLOLossPredictorNet(nn.Module):
    """Multi-modal Deep Learning architecture predicting per-image YOLO loss difficulty."""

    def __init__(
        self,
        d_tab: int,
        d_p3: int,
        d_p4: int,
        d_p5: int,
        d_cls: int,
        hidden_tab: int = 64,
        hidden_neck: int = 32,
        hidden_cls: int = 16,
        dropout: float = 0.30,
    ) -> None:
        super().__init__()
        # Learnable feature-wise soft gate (suppresses noisy tabular features)
        self.tab_gate = nn.Sequential(
            nn.Linear(d_tab, max(16, d_tab // 4)),
            nn.SiLU(),
            nn.Linear(max(16, d_tab // 4), d_tab),
            nn.Sigmoid(),
        )
        self.tab_encoder = nn.Sequential(
            nn.Linear(d_tab, hidden_tab),
            nn.LayerNorm(hidden_tab),
            nn.SiLU(),
            nn.Dropout(dropout),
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
        self.fusion = nn.Sequential(
            nn.Linear(fusion_dim, hidden_tab),
            nn.LayerNorm(hidden_tab),
            nn.SiLU(),
            nn.Dropout(dropout),
            ResidualMLPBlock(hidden_tab, dropout=dropout),
        )
        # 4 outputs: [total, box, cls, dfl]
        self.head_components = nn.Linear(hidden_tab, 3)  # box, cls, dfl
        self.head_total_delta = nn.Linear(hidden_tab, 1)  # residual on top of component sum

    def forward(
        self,
        x_tab: torch.Tensor,
        emb_p3: torch.Tensor,
        emb_p4: torch.Tensor,
        emb_p5: torch.Tensor,
        cls_conf: torch.Tensor,
    ) -> torch.Tensor:
        gated_tab = x_tab * (2.0 * self.tab_gate(x_tab))
        h_tab = self.tab_encoder(gated_tab)
        h_neck = self.neck_encoder(emb_p3, emb_p4, emb_p5)
        h_cls = self.cls_encoder(cls_conf)

        fused = self.fusion(torch.cat([h_tab, h_neck, h_cls], dim=1))
        comp = self.head_components(fused)  # [B, 3] = (box, cls, dfl)
        total = comp.mean(dim=1, keepdim=True) + self.head_total_delta(fused)
        return torch.cat([total, comp], dim=1)  # [B, 4] = (total, box, cls, dfl)


# ---------------------------------------------------------------------------
# Intra-Split Pairwise Ranking + Auxiliary Huber Loss
# ---------------------------------------------------------------------------


class IntraSplitMultiTaskRankingLoss(nn.Module):
    """Combine intra-split weighted RankNet pairwise loss with standardized Huber loss."""

    def __init__(
        self,
        task_weights: tuple[float, float, float, float] = (0.55, 0.15, 0.15, 0.15),
        huber_weight: float = 0.25,
        rank_margin: float = 0.05,
        temperature: float = 1.0,
    ) -> None:
        super().__init__()
        self.task_weights = task_weights
        self.huber_weight = huber_weight
        self.rank_margin = rank_margin
        self.temperature = temperature

    def _pairwise_rank_loss(
        self,
        pred: torch.Tensor,
        target_raw: torch.Tensor,
        split_ids: torch.Tensor,
    ) -> torch.Tensor:
        # Pairwise differences [B, B]
        diff_y = target_raw.unsqueeze(1) - target_raw.unsqueeze(0)
        diff_p = pred.unsqueeze(1) - pred.unsqueeze(0)

        same_split = split_ids.unsqueeze(1) == split_ids.unsqueeze(0)
        # Only compare strictly ordered pairs from the SAME YOLO split
        valid_mask = same_split & (diff_y > self.rank_margin)
        if not valid_mask.any():
            return pred.new_tensor(0.0)

        # Weight pairs gently by log-gap magnitude so clear orderings dominate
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
        for col, w in enumerate(self.task_weights):
            rank_l = self._pairwise_rank_loss(preds[:, col], y_raw[:, col], split_ids)
            huber_l = F.smooth_l1_loss(preds[:, col], y_std[:, col], beta=1.0)
            total_loss = total_loss + w * (rank_l + self.huber_weight * huber_l)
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
    return {
        "X_tabular": d["X_tabular"].astype(np.float32),
        "feature_names": [str(f) for f in d["feature_names"].tolist()],
        "emb_p3": d["emb_p3"].astype(np.float32),
        "emb_p4": d["emb_p4"].astype(np.float32),
        "emb_p5": d["emb_p5"].astype(np.float32),
        "class_max_conf": d["class_max_conf"].astype(np.float32),
        "y_mat": y_mat,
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
        (sp_yv, "Val — YOLO unseen val only", "#f59e0b", "--"),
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

    # Panel 2: Ranking + Huber loss
    ax2.plot(epochs, np.nanmean(l_tr, axis=0), label="Train loss", color="#2563eb", linewidth=2.0)
    ax2.plot(epochs, np.nanmean(l_va, axis=0), label="Val loss", color="#dc2626", linewidth=2.0)
    ax2.set_title("Loss d'entraînement (Intra-Split Ranking + Huber)", fontsize=12, fontweight="bold")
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
# Training & Evaluation Loop
# ---------------------------------------------------------------------------


def train_and_evaluate(
    trainval_npz: Path,
    out_dir: Path,
    test_npz: Path | None = None,
    epochs: int = 120,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    dropout: float = 0.30,
    input_noise_std: float = 0.05,
    n_folds: int = 5,
    seed: int = 42,
    ma_window: int | None = None,
    device_str: str = "",
    metrics_csv: Path | None = None,
    disable_metrics_csv: bool = False,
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

    folds = make_stratified_folds(tv["split_ids"], tv["y_mat"][:, 0], n_folds=n_folds, seed=seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[init] Samples={n_tv} (train={int(np.sum(tv['split_ids']==0))}, "
        f"val={int(np.sum(tv['split_ids']==1))}) | d_tab={d_tab} | "
        f"P3/P4/P5=({d_p3},{d_p4},{d_p5}) | folds={len(folds)} | device={device}"
    )

    oof_preds = np.full((n_tv, 4), np.nan, dtype=np.float32)
    test_fold_preds: list[np.ndarray] = []
    fold_histories: list[dict[str, list[float]]] = []
    fold_best_metrics: list[dict[str, Any]] = []

    criterion = IntraSplitMultiTaskRankingLoss()

    def _to_tensors(
        data_dict: dict[str, Any],
        indices: np.ndarray | None,
        scaler: RobustFeatureScaler,
        ref_y_stats: dict[int, tuple[np.ndarray, np.ndarray]] | None = None,
    ) -> tuple[dict[str, torch.Tensor], dict[int, tuple[np.ndarray, np.ndarray]]]:
        sl = slice(None) if indices is None else indices
        x_tab = scaler.transform_tabular(data_dict["X_tabular"][sl])
        p3 = scaler.normalize_embedding(data_dict["emb_p3"][sl])
        p4 = scaler.normalize_embedding(data_dict["emb_p4"][sl])
        p5 = scaler.normalize_embedding(data_dict["emb_p5"][sl])
        cls_c = np.nan_to_num(data_dict["class_max_conf"][sl], nan=0.0).astype(np.float32)
        y_raw = data_dict["y_mat"][sl]
        s_ids = data_dict["split_ids"][sl]

        if np.all(np.isfinite(y_raw)):
            y_std, y_stats = standardize_targets_intra_split(y_raw, s_ids, ref_stats=ref_y_stats)
        else:
            y_std = np.zeros_like(y_raw, dtype=np.float32)
            y_stats = ref_y_stats or {}

        tensors = {
            "x_tab": torch.from_numpy(x_tab).to(device),
            "p3": torch.from_numpy(p3).to(device),
            "p4": torch.from_numpy(p4).to(device),
            "p5": torch.from_numpy(p5).to(device),
            "cls": torch.from_numpy(cls_c).to(device),
            "y_raw": torch.from_numpy(y_raw).to(device),
            "y_std": torch.from_numpy(y_std).to(device),
            "split_ids": torch.from_numpy(s_ids).to(device),
        }
        return tensors, y_stats

    for fold_idx, (tr_idx, va_idx) in enumerate(folds, start=1):
        print(f"\n--- Fold {fold_idx}/{len(folds)} (train={len(tr_idx)}, val={len(va_idx)}) ---")
        torch.manual_seed(seed + fold_idx)

        scaler = RobustFeatureScaler().fit(tv["X_tabular"][tr_idx])
        tr_t, tr_y_stats = _to_tensors(tv, tr_idx, scaler, ref_y_stats=None)
        va_t, _ = _to_tensors(tv, va_idx, scaler, ref_y_stats=tr_y_stats)
        te_t, _ = _to_tensors(te, None, scaler, ref_y_stats=tr_y_stats) if te is not None else (None, {})

        model = YOLOLossPredictorNet(
            d_tab=d_tab, d_p3=d_p3, d_p4=d_p4, d_p5=d_p5, d_cls=d_cls, dropout=dropout
        ).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.05)

        history: dict[str, list[float]] = {
            "loss_train": [],
            "loss_val": [],
            "spearman_train": [],
            "spearman_val": [],
            "spearman_yolo_val": [],
            "spearman_test": [],
        }

        best_val_rho = -2.0
        best_epoch = 0
        best_state: dict[str, torch.Tensor] | None = None
        va_y_total_np = tv["y_mat"][va_idx, 0]
        va_is_yolo_val = tv["split_ids"][va_idx] == 1
        tr_y_total_np = tv["y_mat"][tr_idx, 0]
        te_y_total_np = te["y_mat"][:, 0] if (te is not None and has_test_labels) else None

        n_tr = len(tr_idx)
        rng_fold = np.random.default_rng(seed + fold_idx * 101)

        for epoch in range(1, epochs + 1):
            model.train()
            perm = rng_fold.permutation(n_tr)
            epoch_losses: list[float] = []

            for start in range(0, n_tr, batch_size):
                b_idx = torch.from_numpy(perm[start : start + batch_size]).to(device)
                if len(b_idx) < 4:
                    continue
                x_b = tr_t["x_tab"][b_idx]
                if input_noise_std > 0.0:
                    x_b = x_b + torch.randn_like(x_b) * input_noise_std

                optimizer.zero_grad(set_to_none=True)
                preds = model(x_b, tr_t["p3"][b_idx], tr_t["p4"][b_idx], tr_t["p5"][b_idx], tr_t["cls"][b_idx])
                loss = criterion(preds, tr_t["y_raw"][b_idx], tr_t["y_std"][b_idx], tr_t["split_ids"][b_idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                optimizer.step()
                epoch_losses.append(float(loss.item()))

            scheduler.step()

            # Evaluation at every epoch -> exact Spearman rho
            model.eval()
            with torch.no_grad():
                p_tr = model(tr_t["x_tab"], tr_t["p3"], tr_t["p4"], tr_t["p5"], tr_t["cls"])
                p_va = model(va_t["x_tab"], va_t["p3"], va_t["p4"], va_t["p5"], va_t["cls"])
                val_loss = float(criterion(p_va, va_t["y_raw"], va_t["y_std"], va_t["split_ids"]).item())

                p_tr_np = p_tr[:, 0].cpu().numpy()
                p_va_np = p_va[:, 0].cpu().numpy()

                rho_tr = spearmanr_score(tr_y_total_np, p_tr_np)
                rho_va = spearmanr_score(va_y_total_np, p_va_np)
                rho_yv = (
                    spearmanr_score(va_y_total_np[va_is_yolo_val], p_va_np[va_is_yolo_val])
                    if int(np.sum(va_is_yolo_val)) >= 3
                    else float("nan")
                )

                if te_t is not None and te_y_total_np is not None:
                    p_te = model(te_t["x_tab"], te_t["p3"], te_t["p4"], te_t["p5"], te_t["cls"])
                    rho_te = spearmanr_score(te_y_total_np, p_te[:, 0].cpu().numpy())
                else:
                    rho_te = float("nan")

            mean_tr_loss = float(np.mean(epoch_losses)) if epoch_losses else 0.0
            history["loss_train"].append(mean_tr_loss)
            history["loss_val"].append(val_loss)
            history["spearman_train"].append(rho_tr)
            history["spearman_val"].append(rho_va)
            history["spearman_yolo_val"].append(rho_yv)
            history["spearman_test"].append(rho_te)

            if not math.isnan(rho_va) and rho_va > best_val_rho:
                best_val_rho = rho_va
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            te_str = f" | spearman_test={rho_te:+.4f}" if not math.isnan(rho_te) else ""
            yv_str = f" (yolo_val={rho_yv:+.4f})" if not math.isnan(rho_yv) else ""
            print(
                f"  Epoch {epoch:03d}/{epochs:03d} | loss_tr={mean_tr_loss:.4f} "
                f"| loss_va={val_loss:.4f} | spearman_tr={rho_tr:+.4f} "
                f"| spearman_va={rho_va:+.4f}{yv_str}{te_str}"
            )

        assert best_state is not None
        model.load_state_dict(best_state)
        model.eval()
        torch.save(
            {
                "fold": fold_idx,
                "best_epoch": best_epoch,
                "best_val_spearman": best_val_rho,
                "model_state_dict": best_state,
                "scaler_mean": scaler.mean_,
                "scaler_std": scaler.std_,
                "arch": {
                    "d_tab": d_tab,
                    "d_p3": d_p3,
                    "d_p4": d_p4,
                    "d_p5": d_p5,
                    "d_cls": d_cls,
                    "dropout": dropout,
                },
            },
            out_dir / f"fold_{fold_idx}_best.pt",
        )

        with torch.no_grad():
            oof_fold = model(va_t["x_tab"], va_t["p3"], va_t["p4"], va_t["p5"], va_t["cls"]).cpu().numpy()
            oof_preds[va_idx] = oof_fold
            if te_t is not None:
                te_pred = model(te_t["x_tab"], te_t["p3"], te_t["p4"], te_t["p5"], te_t["cls"]).cpu().numpy()
                test_fold_preds.append(te_pred)

        fold_histories.append(history)
        fold_best_metrics.append(
            {
                "fold": fold_idx,
                "best_epoch": best_epoch,
                "best_val_spearman": best_val_rho,
            }
        )

    # --- Global Out-Of-Fold evaluation on train+val ---
    valid_oof = np.isfinite(oof_preds[:, 0])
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
            title_prefix="YOLO Val (images non vues)",
            window=min(ma_window, 15) if ma_window else max(5, int(np.sum(yolo_val_mask)) // 6),
        )

    # --- Ensemble predictions on test pool ---
    test_summary: dict[str, Any] | None = None
    if te is not None and test_fold_preds:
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
            te_rho_total = spearmanr_score(te["y_mat"][:, 0], te_mean[:, 0])
            te_rho_box = spearmanr_score(te["y_mat"][:, 1], te_mean[:, 1])
            te_rho_cls = spearmanr_score(te["y_mat"][:, 2], te_mean[:, 2])
            te_rho_dfl = spearmanr_score(te["y_mat"][:, 3], te_mean[:, 3])
            te_pearson_total = pearsonr_numpy(te["y_mat"][:, 0], te_mean[:, 0])
            te_kendall_total = kendalltau_b_numpy(te["y_mat"][:, 0], te_mean[:, 0])
            te_top10 = top_k_capture_metrics(te["y_mat"][:, 0], te_mean[:, 0], frac=0.10)
            te_top20 = top_k_capture_metrics(te["y_mat"][:, 0], te_mean[:, 0], frac=0.20)
            ma_te_stats = plot_moving_average_sorted(
                y_true=te["y_mat"][:, 0],
                y_pred=te_mean[:, 0],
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
        "oof_spearman": {
            "total": oof_rho_total,
            "box": oof_rho_box,
            "cls": oof_rho_cls,
            "dfl": oof_rho_dfl,
            "yolo_val_only": oof_rho_yolo_val,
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
        f"(box={oof_rho_box:.4f}, cls={oof_rho_cls:.4f}, dfl={oof_rho_dfl:.4f})"
    )
    if not math.isnan(oof_rho_yolo_val):
        print(f"OOF Spearman ρ (YOLO val):  {oof_rho_yolo_val:.4f}")
    if test_summary:
        print(f"Test predictions NPZ:       {test_summary['predictions_npz']}")
        print(f"Test predictions CSV:       {test_summary['predictions_csv']}")
        if "spearman_total" in test_summary:
            print(
                f"Test Ensemble Spearman ρ:   total={test_summary['spearman_total']:.4f} "
                f"(box={test_summary['spearman_box']:.4f}, "
                f"cls={test_summary['spearman_cls']:.4f}, "
                f"dfl={test_summary['spearman_dfl']:.4f})"
            )
            print(
                f"Test Ensemble Rank/Gain:    Pearson r={test_summary['pearson_total']:.4f} | "
                f"Kendall τ={test_summary['kendall_total']:.4f} | "
                f"Top-10% lift={test_summary['top10_lift']:.2f}x "
                f"(Oracle eff: Top-10%={test_summary['top10_oracle_capture_ratio']*100:.1f}%, "
                f"Top-20%={test_summary['top20_oracle_capture_ratio']*100:.1f}%)"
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
        }
        if test_summary and "spearman_total" in test_summary:
            predictor_row.update(
                {
                    "predictor_test_spearman_total": test_summary["spearman_total"],
                    "predictor_test_spearman_box": test_summary["spearman_box"],
                    "predictor_test_spearman_cls": test_summary["spearman_cls"],
                    "predictor_test_spearman_dfl": test_summary["spearman_dfl"],
                    "predictor_test_pearson_total": test_summary["pearson_total"],
                    "predictor_test_kendall_total": test_summary["kendall_total"],
                    "predictor_test_top10_lift": test_summary["top10_lift"],
                    "predictor_test_top10_oracle_ratio": test_summary["top10_oracle_capture_ratio"],
                    "predictor_test_top20_oracle_ratio": test_summary["top20_oracle_capture_ratio"],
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
        description="Train Deep Learning RF-DETR Loss Predictor on train+val .npz with Spearman logging & moving-average plots."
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
    parser.add_argument("--epochs", type=int, default=120, help="Training epochs per fold (default: 120)")
    parser.add_argument("--batch-size", type=int, default=64, help="Mini-batch size (default: 64)")
    parser.add_argument("--lr", type=float, default=1e-3, help="AdamW learning rate (default: 1e-3)")
    parser.add_argument("--weight-decay", type=float, default=1e-2, help="AdamW weight decay (default: 1e-2)")
    parser.add_argument("--dropout", type=float, default=0.30, help="Dropout probability (default: 0.30)")
    parser.add_argument("--n-folds", type=int, default=5, help="Stratified K-folds on train+val (default: 5; use 1 for train->val)")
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
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        dropout=args.dropout,
        n_folds=args.n_folds,
        seed=args.seed,
        ma_window=args.ma_window,
        device_str=args.device,
        metrics_csv=args.metrics_csv,
        disable_metrics_csv=args.no_metrics_csv,
    )


if __name__ == "__main__":
    main()

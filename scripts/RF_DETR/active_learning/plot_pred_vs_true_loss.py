#!/usr/bin/env python3
"""High-contrast diagnostic visualization comparing Predicted Loss vs True RF-DETR Loss.

Designed to highlight the signal between predicted loss and real detector loss much more
clearly than a noisy moving-average curve, via a 4-panel (2x2) dashboard:
  A. Predicted-decile staircase (D1..D10 + Top-K AL batch): true-loss violins & IQR,
     mean true loss vs mean predicted loss, Random baseline, and contrast ratios (D10/D1, Lift).
  B. 10x10 Quantile Rank Confusion Heatmap (Predicted Decile vs True Loss Decile) showing
     diagonal concentration and enrichment in the Top-20% x Top-20% hard corner.
  C. 2D Log-Density Hexbin (Predicted vs True Loss) with True Mean, True Median, True IQR
     (Q25-Q75), Ideal y=x line, and optional TabPFN q10-q90 interval.
  D. True-Loss Distribution Separation (KDE) across subsets chosen strictly by predicted loss:
     Bottom-20% (Easy) vs Full Pool (Random) vs Top-10% vs Top-K (AL batch).

Usage:
    python scripts/RF_DETR/active_learning/plot_pred_vs_true_loss.py \
        --lp-dir runs/rf_detr/lp_bench_al_tabpfn_4add

    python scripts/RF_DETR/active_learning/plot_pred_vs_true_loss.py \
        --pred-file runs/rf_detr/lp_bench_al_tabpfn_4add/test_predictions.npz \
        --out runs/rf_detr/lp_bench_al_tabpfn_4add/pred_vs_true_loss_highlight.png
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np


def _spearmanr(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    from scipy.stats import spearmanr

    val = spearmanr(y_true, y_pred).statistic
    return float(val) if np.isfinite(val) else float("nan")


def _kendalltau(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    from scipy.stats import kendalltau

    val = kendalltau(y_true, y_pred).statistic
    return float(val) if np.isfinite(val) else float("nan")


def _pearsonr(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if y_true.size < 2 or np.std(y_true) < 1e-12 or np.std(y_pred) < 1e-12:
        return float("nan")
    return float(np.corrcoef(y_true, y_pred)[0, 1])


def _ndcg_at_frac(y_true: np.ndarray, y_pred: np.ndarray, frac: float = 0.20) -> float:
    n = y_true.size
    k = max(1, int(round(n * frac)))
    rel = np.maximum(y_true, 0.0).astype(np.float64)
    discounts = 1.0 / np.log2(np.arange(2, k + 2, dtype=np.float64))
    pred_order = np.argsort(-y_pred)[:k]
    ideal_order = np.argsort(-rel)[:k]
    dcg = float(np.sum(rel[pred_order] * discounts))
    idcg = float(np.sum(rel[ideal_order] * discounts))
    return dcg / idcg if idcg > 1e-12 else float("nan")


def load_predictions_file(
    path: Path,
    pred_col: str | None = None,
    true_col: str | None = None,
) -> dict[str, np.ndarray | None]:
    """Load y_true, y_pred, optional q10/q90 from a .npz or .csv predictions file."""
    suffix = path.suffix.lower()
    if suffix == ".npz":
        d = np.load(path, allow_pickle=True)
        y_pred = np.asarray(d["pred_loss_total"], dtype=np.float64)
        if "y_loss_total_true" in d:
            y_true = np.asarray(d["y_loss_total_true"], dtype=np.float64)
        elif "true_loss_total" in d:
            y_true = np.asarray(d["true_loss_total"], dtype=np.float64)
        elif "y_loss_total" in d:
            y_true = np.asarray(d["y_loss_total"], dtype=np.float64)
        else:
            raise KeyError(f"No ground-truth total loss array found in {path}")
        q10 = np.asarray(d["pred_loss_q10"], dtype=np.float64) if "pred_loss_q10" in d else None
        q90 = np.asarray(d["pred_loss_q90"], dtype=np.float64) if "pred_loss_q90" in d else None
        return {"y_true": y_true, "y_pred": y_pred, "q10": q10, "q90": q90}

    if suffix == ".csv":
        yp_list, yt_list, q10_list, q90_list = [], [], [], []
        has_q = False
        with path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            fields_list = list(reader.fieldnames or [])
            fields = set(fields_list)
            p_col = pred_col or next(
                (
                    c
                    for c in (
                        "pred_loss_total",
                        "y_loss_total_predicted",
                        "y_pred",
                        "pred_loss",
                        "prediction",
                        "predicted",
                    )
                    if c in fields
                ),
                None,
            )
            t_col = true_col or next(
                (
                    c
                    for c in (
                        "true_loss_total",
                        "y_loss_total",
                        "y_loss_total_true",
                        "y_true",
                        "true_loss",
                        "loss",
                    )
                    if c in fields
                ),
                None,
            )
            if p_col is None or t_col is None:
                raise KeyError(
                    f"Could not resolve pred/true columns in {path} (resolved pred={p_col}, true={t_col}). "
                    f"Tail columns: {fields_list[-8:]}"
                )
            has_q = "pred_loss_q10" in fields and "pred_loss_q90" in fields
            for row in reader:
                yp_s = (row.get(p_col) or "").strip()
                yt_s = (row.get(t_col) or "").strip()
                if not yp_s or not yt_s:
                    continue
                yp_list.append(float(yp_s))
                yt_list.append(float(yt_s))
                if has_q:
                    q10_s = (row.get("pred_loss_q10") or "").strip()
                    q90_s = (row.get("pred_loss_q90") or "").strip()
                    q10_list.append(float(q10_s) if q10_s else np.nan)
                    q90_list.append(float(q90_s) if q90_s else np.nan)
        q10_arr = np.asarray(q10_list, dtype=np.float64) if (has_q and np.any(np.isfinite(q10_list))) else None
        q90_arr = np.asarray(q90_list, dtype=np.float64) if (has_q and np.any(np.isfinite(q90_list))) else None
        return {
            "y_true": np.asarray(yt_list, dtype=np.float64),
            "y_pred": np.asarray(yp_list, dtype=np.float64),
            "q10": q10_arr,
            "q90": q90_arr,
        }

    raise ValueError(f"Unsupported predictions file extension: {path}")


def plot_pred_vs_true_loss_highlight(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    out_path: Path,
    q10: np.ndarray | None = None,
    q90: np.ndarray | None = None,
    model_label: str = "TabPFN v3.5 (Full-Fit)",
    split_label: str = "Test / Pool (non vu)",
    top_k: int = 100,
) -> dict[str, float]:
    """Generate a high-contrast 2x2 diagnostic figure comparing predicted vs real RF-DETR loss."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.colors as mcolors
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt
    from scipy.stats import gaussian_kde

    y_true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    valid = np.isfinite(y_true) & np.isfinite(y_pred)
    yt = y_true[valid]
    yp = y_pred[valid]
    n = yt.size
    if n < 20:
        raise ValueError(f"Not enough valid samples ({n}) to build high-contrast diagnostic plot.")

    q10_v = np.asarray(q10, dtype=np.float64).reshape(-1)[valid] if q10 is not None else None
    q90_v = np.asarray(q90, dtype=np.float64).reshape(-1)[valid] if q90 is not None else None
    if q10_v is not None and not np.any(np.isfinite(q10_v)):
        q10_v = None
    if q90_v is not None and not np.any(np.isfinite(q90_v)):
        q90_v = None

    k_batch = min(max(10, int(top_k)), max(10, n // 4))

    # Core ranking & calibration stats
    rho = _spearmanr(yt, yp)
    tau = _kendalltau(yt, yp)
    r_p = _pearsonr(yt, yp)
    ndcg20 = _ndcg_at_frac(yt, yp, 0.20)
    mean_all = float(np.mean(yt))
    med_all = float(np.median(yt))
    bias = float(np.mean(yt - yp))
    rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))
    mae = float(np.mean(np.abs(yt - yp)))

    # Order indices by predicted loss (ascending)
    order_asc = np.argsort(yp)
    yt_asc = yt[order_asc]
    yp_asc = yp[order_asc]
    top_k_idx = order_asc[-k_batch:]
    top10_n = max(1, int(round(0.10 * n)))
    bot20_n = max(1, int(round(0.20 * n)))
    top10_idx = order_asc[-top10_n:]
    bot20_idx = order_asc[:bot20_n]

    true_top10_thresh = float(np.quantile(yt, 0.90))
    topk_in_true_top10 = float(np.mean(yt[top_k_idx] >= true_top10_thresh)) * 100.0
    top10_in_true_top10 = float(np.mean(yt[top10_idx] >= true_top10_thresh)) * 100.0

    # Global styling
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.edgecolor": "#cbd5e1",
            "axes.linewidth": 0.9,
            "grid.color": "#e2e8f0",
            "grid.linewidth": 0.75,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(17.0, 12.2), dpi=170)
    fig.patch.set_facecolor("white")
    ax_dec, ax_heat, ax_hex, ax_kde = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    # =========================================================================
    # PANEL A: Predicted Decile Staircase (D1..D10 + Top-K AL Batch)
    # =========================================================================
    n_dec = 10
    dec_splits = np.array_split(np.arange(n), n_dec)
    dec_yt_groups = [yt_asc[idx] for idx in dec_splits]
    dec_yp_groups = [yp_asc[idx] for idx in dec_splits]
    topk_yt = yt[top_k_idx]
    topk_yp = yp[top_k_idx]

    all_groups_yt = dec_yt_groups + [topk_yt]
    all_groups_yp = dec_yp_groups + [topk_yp]
    positions = list(range(1, n_dec + 1)) + [n_dec + 1.45]
    labels_x = [f"D{i}" for i in range(1, n_dec + 1)] + [f"Top-{k_batch}\n(AL)"]

    # Bold perceptual color ramp: deep blue (easy D1) -> teal -> amber -> crimson (D10 / Top-K)
    cmap_dec = plt.get_cmap("RdYlBu_r")
    group_colors = [cmap_dec(0.08 + 0.84 * (i / (n_dec - 1))) for i in range(n_dec)] + ["#991b1b"]

    # Clip violin tails at Q95 so a few extreme outliers don't flatten the whole staircase
    y_cap_a = float(max(np.quantile(topk_yt, 0.92), np.quantile(dec_yt_groups[-1], 0.92)) * 1.16)
    y_cap_a = max(y_cap_a, float(np.mean(topk_yt)) * 1.38)
    clipped_groups = [np.clip(g, 0.0, y_cap_a * 0.99) for g in all_groups_yt]

    vp = ax_dec.violinplot(
        clipped_groups,
        positions=positions,
        widths=0.72,
        showmeans=False,
        showmedians=False,
        showextrema=False,
    )
    for body, col in zip(vp["bodies"], group_colors):
        body.set_facecolor(col)
        body.set_edgecolor("#1e293b")
        body.set_linewidth(0.75)
        body.set_alpha(0.42)

    means_true = [float(np.mean(g)) for g in all_groups_yt]
    means_pred = [float(np.mean(g)) for g in all_groups_yp]
    q25s = [float(np.quantile(g, 0.25)) for g in all_groups_yt]
    q50s = [float(np.quantile(g, 0.50)) for g in all_groups_yt]
    q75s = [float(np.quantile(g, 0.75)) for g in all_groups_yt]

    # Thick IQR bar + white median dot inside each violin
    for pos, q25, q50, q75, col in zip(positions, q25s, q50s, q75s, group_colors):
        ax_dec.plot([pos, pos], [q25, q75], color=col, linewidth=4.8, solid_capstyle="round", zorder=4, alpha=0.92)
        ax_dec.scatter([pos], [q50], color="white", edgecolor="#0f172a", s=26, linewidth=1.1, zorder=6)

    # Separator before Top-K AL batch
    ax_dec.axvline(n_dec + 0.72, color="#94a3b8", linestyle="--", linewidth=1.2, alpha=0.8)
    ax_dec.axvspan(n_dec + 0.72, n_dec + 2.1, color="#fef2f2", alpha=0.55, zorder=0)

    # Random baseline
    ax_dec.axhline(
        mean_all,
        color="#475569",
        linestyle=":",
        linewidth=1.8,
        zorder=2,
        label=f"Moyenne pool / Aléatoire ({mean_all:.2f})",
    )

    # Mean True Loss staircase line (D1..D10) + star on Top-K
    ax_dec.plot(
        positions[:n_dec],
        means_true[:n_dec],
        color="#b91c1c",
        linewidth=2.6,
        marker="o",
        markersize=6.2,
        markerfacecolor="#dc2626",
        markeredgecolor="white",
        markeredgewidth=1.0,
        zorder=7,
        label="Loss réelle moyenne (par décile)",
    )
    ax_dec.scatter(
        [positions[-1]],
        [means_true[-1]],
        color="#991b1b",
        edgecolor="white",
        s=155,
        marker="*",
        linewidth=1.0,
        zorder=8,
        label=f"Top-{k_batch} AL (moy. réelle = {means_true[-1]:.2f})",
    )

    # Mean Predicted Loss dashed overlay
    ax_dec.plot(
        positions[:n_dec],
        means_pred[:n_dec],
        color="#0f172a",
        linestyle="--",
        linewidth=2.0,
        marker="s",
        markersize=4.8,
        markerfacecolor="white",
        markeredgecolor="#0f172a",
        markeredgewidth=1.2,
        zorder=7,
        label=f"Loss prédite moyenne ({model_label})",
    )
    ax_dec.scatter(
        [positions[-1]],
        [means_pred[-1]],
        color="white",
        edgecolor="#0f172a",
        s=42,
        marker="s",
        linewidth=1.4,
        zorder=8,
    )

    # Crisp numeric labels for Mean True Loss above each Q75 / mean (avoiding overlap with mean_all dotted line)
    for idx_g, (pos, mt, q75) in enumerate(zip(positions, means_true, q75s)):
        y_txt = max(mt, q75) + y_cap_a * 0.028
        if abs(y_txt - mean_all) < y_cap_a * 0.045:
            y_txt = mean_all + y_cap_a * 0.045
        y_txt = min(y_txt, y_cap_a * 0.94)
        ax_dec.text(
            pos,
            y_txt,
            f"{mt:.2f}",
            ha="center",
            va="bottom",
            fontsize=8.6 if idx_g < n_dec else 9.3,
            fontweight="bold",
            color="#7f1d1d" if idx_g >= 7 else "#1e293b",
            bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.82),
            zorder=9,
        )

    contrast_d10_d1 = means_true[n_dec - 1] / max(means_true[0], 1e-6)
    lift_topk = means_true[-1] / max(mean_all, 1e-6)
    lift_d10 = means_true[n_dec - 1] / max(mean_all, 1e-6)

    lbl_top = f"Lift Top-{k_batch} AL"
    callout_a = (
        f"{'Contraste D10 / D1':<18}: ×{contrast_d10_d1:.2f}  ({means_true[0]:.2f} → {means_true[n_dec - 1]:.2f})\n"
        f"{'Lift D10 vs Aléat.':<18}: ×{lift_d10:.2f}  (+{means_true[n_dec - 1] - mean_all:.2f})\n"
        f"{lbl_top:<18}: ×{lift_topk:.2f}  (+{means_true[-1] - mean_all:.2f} | {topk_in_true_top10:.0f}% ∈ vrai Top-10%)"
    )
    ax_dec.text(
        0.02,
        0.97,
        callout_a,
        transform=ax_dec.transAxes,
        va="top",
        ha="left",
        fontsize=8.6,
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#fffbeb", edgecolor="#f59e0b", linewidth=1.2, alpha=0.95),
        zorder=10,
    )

    ax_dec.set_xticks(positions)
    ax_dec.set_xticklabels(labels_x, fontsize=9.2, fontweight="bold")
    ax_dec.set_xlim(0.35, n_dec + 2.05)
    ax_dec.set_ylim(0.0, y_cap_a)
    ax_dec.set_xlabel("Déciles triés par loss prédite croissante (D1 = facile → D10 = difficile) + Batch AL", fontsize=9.8)
    ax_dec.set_ylabel("Loss RF-DETR (violons = distribution réelle, barres = IQR Q25–Q75)", fontsize=9.8)
    ax_dec.set_title("A. Escalier de difficulté réelle par décile prédit (contraste & séparation)", pad=10)
    ax_dec.grid(True, axis="y", alpha=0.65)
    ax_dec.legend(loc="lower right", fontsize=8.2, framealpha=0.93)

    # =========================================================================
    # PANEL B: 10x10 Quantile Rank Confusion Matrix (Predicted Decile vs True Decile)
    # =========================================================================
    # Rank-based exact deciles (0..9)
    rank_pred = np.argsort(np.argsort(yp))
    rank_true = np.argsort(np.argsort(yt))
    dec_pred = np.minimum(9, (rank_pred * 10) // n)
    dec_true = np.minimum(9, (rank_true * 10) // n)

    conf = np.zeros((10, 10), dtype=np.float64)
    for dp, dt in zip(dec_pred, dec_true):
        conf[dt, dp] += 1.0  # row = true decile (y), col = pred decile (x)
    # Normalize each predicted decile column to % (sum over column = 100%, random = 10%)
    col_sums = np.maximum(conf.sum(axis=0, keepdims=True), 1.0)
    conf_pct = (conf / col_sums) * 100.0

    vmax_h = max(35.0, float(np.max(conf_pct)))
    im = ax_heat.imshow(
        conf_pct,
        origin="lower",
        cmap="YlOrRd",
        vmin=0.0,
        vmax=vmax_h,
        aspect="auto",
        interpolation="nearest",
    )
    cbar_h = fig.colorbar(im, ax=ax_heat, fraction=0.046, pad=0.03)
    cbar_h.set_label("% du décile prédit dans chaque décile réel (aléatoire = 10%)", fontsize=8.8)

    for r in range(10):
        for c in range(10):
            val = conf_pct[r, c]
            txt_col = "white" if val >= vmax_h * 0.54 else "#0f172a"
            weight = "bold" if (abs(r - c) <= 1 or val >= 20.0) else "normal"
            ax_heat.text(c, r, f"{val:.0f}%", ha="center", va="center", color=txt_col, fontsize=8.3, fontweight=weight)

    # Highlight Top-20% x Top-20% hard corner (D9-D10) and Bottom-20% x Bottom-20% easy corner (D1-D2)
    rect_hard = mpatches.Rectangle((7.5, 7.5), 2.0, 2.0, fill=False, edgecolor="#06b6d4", linewidth=2.8, zorder=5)
    rect_easy = mpatches.Rectangle((-0.5, -0.5), 2.0, 2.0, fill=False, edgecolor="#2563eb", linewidth=2.4, linestyle="--", zorder=5)
    ax_heat.add_patch(rect_hard)
    ax_heat.add_patch(rect_easy)

    # Ideal diagonal guide
    ax_heat.plot([-0.5, 9.5], [-0.5, 9.5], color="#0f172a", linestyle=":", linewidth=1.2, alpha=0.55)

    d10_in_top20 = float(conf_pct[8, 9] + conf_pct[9, 9])
    d1_in_bot20 = float(conf_pct[0, 0] + conf_pct[1, 0])
    diag_band = float(np.mean(np.abs(dec_pred - dec_true) <= 1)) * 100.0
    diag_band2 = float(np.mean(np.abs(dec_pred - dec_true) <= 2)) * 100.0

    ax_heat.set_xticks(range(10))
    ax_heat.set_xticklabels([f"D{i}" for i in range(1, 11)], fontweight="bold")
    ax_heat.set_yticks(range(10))
    ax_heat.set_yticklabels([f"D{i}" for i in range(1, 11)], fontweight="bold")
    ax_heat.set_xlabel(f"Décile prédit ({model_label} : D1 facile → D10 difficile)", fontsize=9.8)
    ax_heat.set_ylabel("Décile de loss réelle (RF-DETR : D1 facile → D10 difficile)", fontsize=9.8)
    ax_heat.set_title(
        f"B. Accord de rang par déciles (diagonale ±1 décile = {diag_band:.1f}% | ±2 = {diag_band2:.1f}%)\n"
        f"D10 prédit → {d10_in_top20:.0f}% dans vrai Top-20% (×{d10_in_top20 / 20.0:.2f})  |  "
        f"D1 prédit → {d1_in_bot20:.0f}% dans vrai Bottom-20%",
        fontsize=10.3,
        pad=9,
    )

    # =========================================================================
    # PANEL C: 2D Log-Density Hexbin (Predicted vs True) + Mean / Median / IQR
    # =========================================================================
    lo_x = float(np.quantile(yp, 0.005))
    hi_x = float(np.quantile(yp, 0.995))
    lo_y = float(np.quantile(yt, 0.005))
    hi_y = float(np.quantile(yt, 0.992))
    lo_all = min(lo_x, lo_y)
    hi_all = max(hi_x, hi_y)

    hb = ax_hex.hexbin(
        yp,
        yt,
        gridsize=42,
        cmap="Blues",
        norm=mcolors.LogNorm(vmin=1),
        mincnt=1,
        extent=[lo_x, hi_x, lo_y, hi_y],
        linewidths=0.15,
        edgecolors="#e2e8f0",
        zorder=2,
    )
    cbar_x = fig.colorbar(hb, ax=ax_hex, fraction=0.046, pad=0.03)
    cbar_x.set_label("Densité d'images (échelle log)", fontsize=8.8)

    # Ideal diagonal y = x
    ax_hex.plot(
        [lo_all, hi_all],
        [lo_all, hi_all],
        color="#16a34a",
        linestyle="--",
        linewidth=2.1,
        zorder=4,
        label="Idéal parfait (y = x)",
    )

    # 15 quantile bins of predicted loss
    n_bins = min(15, max(8, n // 150))
    edges = np.quantile(yp, np.linspace(0.0, 1.0, n_bins + 1))
    bx, by_mean, by_med, by_q25, by_q75, b_q10, b_q90 = [], [], [], [], [], [], []
    for bi in range(n_bins):
        m = (yp >= edges[bi]) & (yp <= edges[bi + 1] if bi == n_bins - 1 else yp < edges[bi + 1])
        if int(m.sum()) >= 5:
            bx.append(float(np.mean(yp[m])))
            by_mean.append(float(np.mean(yt[m])))
            by_med.append(float(np.median(yt[m])))
            by_q25.append(float(np.quantile(yt[m], 0.25)))
            by_q75.append(float(np.quantile(yt[m], 0.75)))
            if q10_v is not None and q90_v is not None:
                b_q10.append(float(np.nanmean(q10_v[m])))
                b_q90.append(float(np.nanmean(q90_v[m])))

    # Shaded true IQR Q25-Q75
    ax_hex.fill_between(bx, by_q25, by_q75, color="#dc2626", alpha=0.18, zorder=5, label="IQR réelle (Q25–Q75 par bin)")
    ax_hex.plot(
        bx,
        by_mean,
        color="#dc2626",
        linewidth=2.6,
        marker="o",
        markersize=5.2,
        markeredgecolor="white",
        markeredgewidth=0.8,
        zorder=7,
        label="Moyenne réelle par bin prédit",
    )
    ax_hex.plot(
        bx,
        by_med,
        color="#f59e0b",
        linestyle="-.",
        linewidth=2.2,
        zorder=6,
        label="Médiane réelle par bin prédit",
    )

    cov80 = float("nan")
    if b_q10 and b_q90 and q10_v is not None and q90_v is not None:
        cov80 = float(np.mean((yt >= q10_v) & (yt <= q90_v))) * 100.0
        ax_hex.plot(bx, b_q10, color="#0f172a", linestyle=":", linewidth=1.3, alpha=0.8, zorder=6)
        ax_hex.plot(
            bx,
            b_q90,
            color="#0f172a",
            linestyle=":",
            linewidth=1.3,
            alpha=0.8,
            zorder=6,
            label=f"Bornes TabPFN q10–q90 (couv.={cov80:.1f}%)",
        )

    stats_c = (
        f"Spearman ρ = {rho:.4f}\n"
        f"Kendall  τ = {tau:.4f}\n"
        f"Pearson  r = {r_p:.4f}\n"
        f"Biais (Réel−Prédit) = {bias:+.2f}\n"
        f"MAE = {mae:.2f} | RMSE = {rmse:.2f}"
    )
    ax_hex.text(
        0.98,
        0.04,
        stats_c,
        transform=ax_hex.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.5,
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="#94a3b8", linewidth=1.0, alpha=0.93),
        zorder=9,
    )

    ax_hex.set_xlim(lo_x, hi_x)
    ax_hex.set_ylim(lo_y, hi_y)
    ax_hex.set_xlabel(f"Loss prédite ({model_label})", fontsize=9.8)
    ax_hex.set_ylabel("Loss RF-DETR réelle", fontsize=9.8)
    ax_hex.set_title("C. Densité 2D (Hexbin) & Calibration : Loss Prédite vs Réelle", pad=10)
    ax_hex.grid(True, alpha=0.45)
    ax_hex.legend(loc="upper left", fontsize=8.1, framealpha=0.93)

    # =========================================================================
    # PANEL D: KDE True-Loss Separation (Bottom-20% vs Pool vs Top-10% vs Top-K AL)
    # =========================================================================
    x_max_d = float(np.quantile(yt, 0.992))
    x_min_d = max(0.0, float(np.quantile(yt, 0.002)) - 0.15)
    xs = np.linspace(x_min_d, x_max_d, 400)

    subsets = [
        (
            f"Bottom-20% prédits (Faciles, n={bot20_n})",
            yt[bot20_idx],
            "#2563eb",
            0.22,
            2.1,
            "--",
        ),
        (
            f"Pool entier / Aléatoire (n={n})",
            yt,
            "#64748b",
            0.16,
            2.0,
            ":",
        ),
        (
            f"Top-10% prédits (n={top10_n} | {top10_in_true_top10:.0f}% ∈ Top-10% réel)",
            yt[top10_idx],
            "#ea580c",
            0.22,
            2.3,
            "-.",
        ),
        (
            f"Top-{k_batch} AL (Batch sélectionné | {topk_in_true_top10:.0f}% ∈ Top-10% réel)",
            yt[top_k_idx],
            "#b91c1c",
            0.30,
            2.8,
            "-",
        ),
    ]

    max_dens = 0.0
    sub_means: list[tuple[str, float, str]] = []
    for lbl, arr, col, alpha_f, lw, ls in subsets:
        arr_clean = arr[np.isfinite(arr)]
        if arr_clean.size < 5 or np.std(arr_clean) < 1e-6:
            continue
        kde = gaussian_kde(arr_clean)
        ys = kde(xs)
        max_dens = max(max_dens, float(np.max(ys)))
        m_val = float(np.mean(arr_clean))
        med_val = float(np.median(arr_clean))
        lift_v = m_val / max(mean_all, 1e-6)
        full_lbl = f"{lbl}\n   μ={m_val:.2f} (×{lift_v:.2f}) | méd={med_val:.2f}"
        ax_kde.plot(xs, ys, color=col, linewidth=lw, linestyle=ls, label=full_lbl, zorder=5)
        ax_kde.fill_between(xs, 0.0, ys, color=col, alpha=alpha_f, zorder=3)
        ax_kde.axvline(m_val, color=col, linestyle=ls, linewidth=1.6, alpha=0.85, zorder=4)
        sub_means.append((lbl, m_val, col))

    # Threshold line for True Top-10% hardest images
    ax_kde.axvline(
        true_top10_thresh,
        color="#16a34a",
        linestyle="-",
        linewidth=1.5,
        alpha=0.8,
        zorder=4,
    )
    ax_kde.text(
        true_top10_thresh + (x_max_d - x_min_d) * 0.01,
        max_dens * 0.56,
        f"Seuil vrai\nTop-10%\n({true_top10_thresh:.2f})",
        color="#15803d",
        fontsize=8.2,
        fontweight="bold",
        va="center",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#f0fdf4", edgecolor="#86efac", alpha=0.9),
        zorder=7,
    )

    # Visual arrow emphasizing shift from Easy (Bottom-20%) -> Top-K AL (placed cleanly clear of legend)
    if len(sub_means) >= 4:
        m_easy = sub_means[0][1]
        m_topk = sub_means[-1][1]
        y_arr = max_dens * 1.07
        ax_kde.annotate(
            "",
            xy=(m_topk, y_arr),
            xytext=(m_easy, y_arr),
            arrowprops=dict(arrowstyle="<->", color="#0f172a", lw=2.0),
            zorder=8,
        )
        ax_kde.text(
            0.5 * (m_easy + m_topk),
            y_arr + max_dens * 0.032,
            f"Séparation nette : +{m_topk - m_easy:.2f} loss (×{m_topk / max(m_easy, 1e-6):.2f})",
            ha="center",
            va="bottom",
            fontsize=8.9,
            fontweight="bold",
            color="#0f172a",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#f8fafc", edgecolor="#cbd5e1", alpha=0.95),
            zorder=9,
        )

    ax_kde.set_xlim(x_min_d, x_max_d)
    ax_kde.set_ylim(0.0, max_dens * 1.28)
    ax_kde.set_xlabel("Loss RF-DETR réelle", fontsize=9.8)
    ax_kde.set_ylabel("Densité estimée (KDE)", fontsize=9.8)
    ax_kde.set_title("D. Séparation des distributions réelles : Faciles vs Aléatoire vs Top-10% vs Batch AL", pad=10)
    ax_kde.grid(True, alpha=0.55)
    ax_kde.legend(loc="upper right", bbox_to_anchor=(0.995, 0.87), fontsize=7.8, framealpha=0.94)

    fig.suptitle(
        f"Mise en évidence Loss Prédite vs Loss Réelle — {model_label} | {split_label} (N={n:,})\n"
        f"Spearman ρ = {rho:.4f}  •  Kendall τ = {tau:.4f}  •  Pearson r = {r_p:.4f}  •  "
        f"NDCG@20% = {ndcg20:.4f}  •  Contraste D10/D1 = ×{contrast_d10_d1:.2f}  •  Lift Top-{k_batch} = ×{lift_topk:.2f}",
        fontsize=12.8,
        fontweight="bold",
        y=0.995,
    )

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.945])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)

    return {
        "n": float(n),
        "spearman_rho": rho,
        "kendall_tau": tau,
        "pearson_r": r_p,
        "ndcg20": ndcg20,
        "mean_true_all": mean_all,
        "median_true_all": med_all,
        "mean_true_d1": means_true[0],
        "mean_true_d10": means_true[n_dec - 1],
        "mean_true_topk": means_true[-1],
        "contrast_d10_over_d1": contrast_d10_d1,
        "lift_d10_vs_random": lift_d10,
        "lift_topk_vs_random": lift_topk,
        "topk_in_true_top10_pct": topk_in_true_top10,
        "d10_in_true_top20_pct": d10_in_top20,
        "d1_in_true_bot20_pct": d1_in_bot20,
        "diag_band_pm1_pct": diag_band,
        "bias_true_minus_pred": bias,
        "coverage_q10_q90_pct": cov80,
    }


def _moving_avg(arr: np.ndarray, w: int) -> np.ndarray:
    n = arr.size
    w_eff = max(1, min(int(w), n))
    kernel = np.ones(w_eff, dtype=np.float64) / float(w_eff)
    pad_l = w_eff // 2
    pad_r = w_eff - 1 - pad_l
    padded = np.pad(arr.astype(np.float64), (pad_l, pad_r), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def plot_moving_average_and_comparison(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    out_path: Path,
    model_label: str = "Prédictions CSV",
    ref_pred: np.ndarray | None = None,
    ref_label: str = "TabPFN v3.5 (Full-Fit)",
    split_label: str = "Pool (non vu)",
    top_k: int = 100,
    window: int = 150,
) -> dict[str, Any]:
    """Generate Moving Average + Cumulative Oracle Capture + optional head-to-head comparison vs reference."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    yt = np.asarray(y_true, dtype=np.float64).reshape(-1)
    yp = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    valid = np.isfinite(yt) & np.isfinite(yp)
    has_ref = ref_pred is not None and ref_pred.size == yt.size
    if has_ref:
        rp = np.asarray(ref_pred, dtype=np.float64).reshape(-1)
        valid = valid & np.isfinite(rp)
    else:
        rp = None

    yt, yp = yt[valid], yp[valid]
    rp = rp[valid] if rp is not None else None
    n = yt.size
    k_b = min(max(10, int(top_k)), n)
    w = max(5, min(int(window), n // 10))

    def _stats(y_p: np.ndarray) -> dict[str, float]:
        ord_desc = np.argsort(-y_p)
        ord_orc = np.argsort(-yt)
        t10_n = max(1, int(round(0.10 * n)))
        t20_n = max(1, int(round(0.20 * n)))
        mean_all = float(np.mean(yt))
        thr10 = float(np.quantile(yt, 0.90))
        return {
            "spearman": _spearmanr(yt, y_p),
            "kendall": _kendalltau(yt, y_p),
            "pearson": _pearsonr(yt, y_p),
            "ndcg20": _ndcg_at_frac(yt, y_p, 0.20),
            "top10_eff": float(np.sum(yt[ord_desc[:t10_n]]) / max(np.sum(yt[ord_orc[:t10_n]]), 1e-12)),
            "top20_eff": float(np.sum(yt[ord_desc[:t20_n]]) / max(np.sum(yt[ord_orc[:t20_n]]), 1e-12)),
            "topk_eff": float(np.sum(yt[ord_desc[:k_b]]) / max(np.sum(yt[ord_orc[:k_b]]), 1e-12)),
            "topk_mean": float(np.mean(yt[ord_desc[:k_b]])),
            "topk_lift": float(np.mean(yt[ord_desc[:k_b]]) / max(mean_all, 1e-12)),
            "topk_in_t10": float(np.mean(yt[ord_desc[:k_b]] >= thr10)),
        }

    st_main = _stats(yp)
    st_ref = _stats(rp) if rp is not None else None

    if has_ref and rp is not None and st_ref is not None:
        fig, axes = plt.subplots(2, 2, figsize=(16.5, 11.4), dpi=170)
        ax_ma, ax_cap, ax_bar, ax_agr = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]
    else:
        fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.8), dpi=170)
        ax_ma, ax_cap = axes[0], axes[1]
        ax_bar, ax_agr = None, None

    fig.patch.set_facecolor("white")
    pct = np.linspace(0.0, 100.0, n)

    # Panel 1: Moving Average sorted ascending
    ma_orc = _moving_avg(np.sort(yt), w)
    ma_main = _moving_avg(yt[np.argsort(yp)], w)
    ax_ma.plot(pct, ma_orc, color="#16a34a", linestyle="--", linewidth=2.2, label="Oracle (parfait)")
    ax_ma.axhline(float(np.mean(yt)), color="#64748b", linestyle=":", linewidth=1.6, label=f"Aléatoire (moy.={np.mean(yt):.2f})")
    if rp is not None and st_ref is not None:
        ma_ref = _moving_avg(yt[np.argsort(rp)], w)
        ax_ma.plot(pct, ma_ref, color="#dc2626", linewidth=2.3, label=f"{ref_label} (ρ={st_ref['spearman']:.4f})")
    ax_ma.plot(pct, ma_main, color="#2563eb", linewidth=2.4, label=f"{model_label} (ρ={st_main['spearman']:.4f})")
    ax_ma.set_title(f"A. Moving Average glissante (N={n:,}, w={w})", fontsize=11.5, fontweight="bold")
    ax_ma.set_xlabel("Rang trié par loss prédite croissante (%)")
    ax_ma.set_ylabel("Loss RF-DETR réelle (Moving Avg)")
    ax_ma.grid(True, alpha=0.35)
    ax_ma.legend(loc="upper left", fontsize=8.6)

    # Panel 2: Cumulative Loss Capture Curve (descending predicted loss)
    total_loss = max(float(np.sum(yt)), 1e-12)
    cap_orc = np.cumsum(yt[np.argsort(-yt)]) / total_loss * 100.0
    cap_main = np.cumsum(yt[np.argsort(-yp)]) / total_loss * 100.0
    x_cap = np.linspace(100.0 / n, 100.0, n)
    ax_cap.plot(x_cap, cap_orc, color="#16a34a", linestyle="--", linewidth=2.2, label="Oracle")
    ax_cap.plot([0, 100], [0, 100], color="#64748b", linestyle=":", linewidth=1.6, label="Aléatoire")
    if rp is not None and st_ref is not None:
        cap_ref = np.cumsum(yt[np.argsort(-rp)]) / total_loss * 100.0
        ax_cap.plot(x_cap, cap_ref, color="#dc2626", linewidth=2.3, label=f"{ref_label} (Top-20%={st_ref['top20_eff']*100:.1f}%)")
    ax_cap.plot(x_cap, cap_main, color="#2563eb", linewidth=2.4, label=f"{model_label} (Top-20%={st_main['top20_eff']*100:.1f}%)")
    ax_cap.axvline(10.0, color="#ef4444", linestyle=":", alpha=0.55)
    ax_cap.axvline(20.0, color="#f59e0b", linestyle=":", alpha=0.65)
    ax_cap.set_title("B. Courbe de capture cumulée de la loss réelle (AL)", fontsize=11.5, fontweight="bold")
    ax_cap.set_xlabel("Top-K% d'images sélectionnées (par loss prédite décroissante)")
    ax_cap.set_ylabel("% cumulé de la loss réelle capturée")
    ax_cap.set_xlim(0, 100)
    ax_cap.set_ylim(0, 100)
    ax_cap.grid(True, alpha=0.35)
    ax_cap.legend(loc="lower right", fontsize=8.6)

    # Panel 3 & 4 if reference comparison available
    if ax_bar is not None and ax_agr is not None and rp is not None and st_ref is not None:
        metric_keys = [
            ("Spearman ρ", "spearman"),
            ("Kendall τ", "kendall"),
            ("Pearson r", "pearson"),
            ("NDCG@20%", "ndcg20"),
            ("Top-10% Eff.", "top10_eff"),
            ("Top-20% Eff.", "top20_eff"),
            (f"Top-{k_b} Eff.", "topk_eff"),
            (f"Top-{k_b}∈T10%", "topk_in_t10"),
        ]
        xs = np.arange(len(metric_keys))
        width = 0.36
        vals_main = [st_main[k] for _, k in metric_keys]
        vals_ref = [st_ref[k] for _, k in metric_keys]
        b1 = ax_bar.bar(xs - width / 2, vals_main, width=width, color="#2563eb", label=model_label, alpha=0.9)
        b2 = ax_bar.bar(xs + width / 2, vals_ref, width=width, color="#dc2626", label=ref_label, alpha=0.9)
        for bars in (b1, b2):
            for rect in bars:
                h = rect.get_height()
                ax_bar.text(
                    rect.get_x() + rect.get_width() / 2.0,
                    h + 0.015,
                    f"{h:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.8,
                    rotation=90,
                )
        ax_bar.set_xticks(xs)
        ax_bar.set_xticklabels([lbl for lbl, _ in metric_keys], rotation=22, ha="right", fontsize=8.8)
        ax_bar.set_ylim(0.0, min(1.05, max(vals_main + vals_ref) + 0.16))
        ax_bar.set_ylabel("Score")
        ax_bar.set_title("C. Synthèse comparative des métriques Active Learning", fontsize=11.5, fontweight="bold")
        ax_bar.grid(True, axis="y", alpha=0.35)
        ax_bar.legend(loc="upper left", fontsize=8.6)

        # Panel 4: Rank agreement scatter colored by true loss
        pct_main = (np.argsort(np.argsort(yp)) + 0.5) / n * 100.0
        pct_ref = (np.argsort(np.argsort(rp)) + 0.5) / n * 100.0
        agr_rho = _spearmanr(yp, rp)
        top_main_set = set(np.argsort(-yp)[:k_b].tolist())
        top_ref_set = set(np.argsort(-rp)[:k_b].tolist())
        overlap = len(top_main_set & top_ref_set)
        jacc = overlap / max(1, len(top_main_set | top_ref_set)) * 100.0

        vmax_c = float(np.quantile(yt, 0.97))
        sc = ax_agr.scatter(pct_main, pct_ref, c=np.clip(yt, 0, vmax_c), cmap="turbo", s=7, alpha=0.45, rasterized=True)
        ax_agr.plot([0, 100], [0, 100], color="#0f172a", linestyle="--", linewidth=1.4)
        ax_agr.axvline(90.0, color="#2563eb", linestyle=":", alpha=0.65)
        ax_agr.axhline(90.0, color="#dc2626", linestyle=":", alpha=0.65)
        cb = fig.colorbar(sc, ax=ax_agr, fraction=0.046, pad=0.03)
        cb.set_label("Loss RF-DETR réelle (clippée p97)", fontsize=8.6)
        ax_agr.set_xlim(0, 100)
        ax_agr.set_ylim(0, 100)
        ax_agr.set_xlabel(f"Rang percentile prédit — {model_label} (%)")
        ax_agr.set_ylabel(f"Rang percentile prédit — {ref_label} (%)")
        ax_agr.set_title(
            f"D. Accord de classement ({model_label} vs {ref_label})\n"
            f"Spearman={agr_rho:.4f} | Top-{k_b} communs={overlap}/{k_b} (Jaccard={jacc:.1f}%)",
            fontsize=10.6,
            fontweight="bold",
        )
        ax_agr.grid(True, alpha=0.35)

    fig.suptitle(
        f"Évaluation & Comparaison des prédictions de loss — {model_label} | {split_label} (N={n:,})",
        fontsize=13.0,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return {"main": st_main, "ref": st_ref}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Génère un dashboard 2x2 haute lisibilité mettant en évidence Loss Prédite vs Loss Réelle."
    )
    parser.add_argument(
        "--lp-dir",
        type=Path,
        default=None,
        help="Dossier de sortie TabPFN (contenant test_predictions.npz ou .csv, et optionnellement extra_eval_predictions.npz).",
    )
    parser.add_argument(
        "--pred-file",
        type=Path,
        default=None,
        help="Chemin direct vers un fichier test_predictions.{npz,csv} (alternatif à --lp-dir).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Chemin PNG de sortie (défaut: <dossier>/pred_vs_true_loss_highlight.png).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=100,
        help="Taille du batch AL mis en avant (défaut: 100).",
    )
    parser.add_argument(
        "--model-label",
        type=str,
        default="TabPFN v3.5 (local, Full-Fit)",
        help="Label du modèle affiché dans le titre.",
    )
    parser.add_argument(
        "--split-label",
        type=str,
        default="Test / Pool (non vu)",
        help="Label du split affiché dans le titre.",
    )
    parser.add_argument(
        "--pred-col",
        type=str,
        default=None,
        help="Nom explicite de la colonne de loss prédite (auto-détecté si omis).",
    )
    parser.add_argument(
        "--true-col",
        type=str,
        default=None,
        help="Nom explicite de la colonne de loss réelle (auto-détecté si omis).",
    )
    parser.add_argument(
        "--compare-file",
        type=Path,
        default=None,
        help="Optionnel : fichier de prédictions de référence (.npz ou .csv, ex: TabPFN v3.5) sur le même split pour générer aussi un graphique comparatif.",
    )
    parser.add_argument(
        "--compare-label",
        type=str,
        default="TabPFN v3.5 (Full-Fit)",
        help="Label du modèle de référence pour --compare-file.",
    )
    parser.add_argument(
        "--also-moving-average",
        action="store_true",
        help="Génère aussi le graphique Moving Average + Capture Oracle (et comparaison si --compare-file est fourni).",
    )
    parser.add_argument(
        "--also-extra-eval",
        action="store_true",
        help="Avec --lp-dir, génère aussi le graphique sur extra_eval_predictions.{npz,csv} (frozen test) si présent.",
    )
    args = parser.parse_args()

    if args.pred_file is None and args.lp_dir is None:
        raise SystemExit("Spécifiez --lp-dir ou --pred-file.")

    if args.pred_file is not None:
        pred_path = args.pred_file
        out_path = args.out or (pred_path.parent / "pred_vs_true_loss_highlight.png")
    else:
        lp_dir = args.lp_dir
        assert lp_dir is not None
        if (lp_dir / "test_predictions.npz").is_file():
            pred_path = lp_dir / "test_predictions.npz"
        elif (lp_dir / "test_predictions.csv").is_file():
            pred_path = lp_dir / "test_predictions.csv"
        else:
            raise FileNotFoundError(f"Aucun test_predictions.{{npz,csv}} trouvé dans {lp_dir}")
        out_path = args.out or (lp_dir / "pred_vs_true_loss_highlight.png")

    data = load_predictions_file(pred_path, pred_col=args.pred_col, true_col=args.true_col)
    stats = plot_pred_vs_true_loss_highlight(
        y_true=data["y_true"],  # type: ignore[arg-type]
        y_pred=data["y_pred"],  # type: ignore[arg-type]
        out_path=out_path,
        q10=data["q10"],
        q90=data["q90"],
        model_label=args.model_label,
        split_label=args.split_label,
        top_k=args.top_k,
    )
    print(f"[highlight plot] Saved -> {out_path}")
    print(json.dumps(stats, indent=2))

    if args.also_moving_average or args.compare_file is not None:
        ref_pred = None
        if args.compare_file is not None and args.compare_file.is_file():
            ref_data = load_predictions_file(args.compare_file)
            ref_pred = ref_data["y_pred"]
        ma_out = out_path.parent / (
            out_path.stem.replace("_highlight", "") + ("_vs_ref.png" if ref_pred is not None else "_moving_average.png")
        )
        cmp_stats = plot_moving_average_and_comparison(
            y_true=data["y_true"],  # type: ignore[arg-type]
            y_pred=data["y_pred"],  # type: ignore[arg-type]
            out_path=ma_out,
            model_label=args.model_label,
            ref_pred=ref_pred,
            ref_label=args.compare_label,
            split_label=args.split_label,
            top_k=args.top_k,
        )
        print(f"[comparison/MA plot] Saved -> {ma_out}")
        print(json.dumps(cmp_stats, indent=2))

    if args.also_extra_eval and args.lp_dir is not None:
        ex_path = None
        for cand in ("extra_eval_predictions.npz", "extra_eval_predictions.csv"):
            if (args.lp_dir / cand).is_file():
                ex_path = args.lp_dir / cand
                break
        if ex_path is not None:
            ex_data = load_predictions_file(ex_path)
            ex_out = args.lp_dir / "pred_vs_true_loss_highlight_extra_eval.png"
            ex_stats = plot_pred_vs_true_loss_highlight(
                y_true=ex_data["y_true"],  # type: ignore[arg-type]
                y_pred=ex_data["y_pred"],  # type: ignore[arg-type]
                out_path=ex_out,
                q10=ex_data["q10"],
                q90=ex_data["q90"],
                model_label=args.model_label,
                split_label="Frozen Test (éval indépendante)",
                top_k=args.top_k,
            )
            print(f"[highlight plot] Saved -> {ex_out}")
            print(json.dumps(ex_stats, indent=2))


if __name__ == "__main__":
    main()

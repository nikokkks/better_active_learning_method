#!/usr/bin/env python3
"""Multi-CSV loss prediction comparison & Moving Average of Predicted Loss vs Exact Loss.

Generates two 2x2 diagnostic dashboards comparing multiple prediction files on the same pool:
  1. `<prefix>_pred_vs_exact_ma.png`:
       A. Moving Average of Predicted Loss vs Exact RF-DETR Loss (sorted by exact loss, with y=x & ±std band)
       B. Moving Average of Predicted Loss vs Exact Loss Percentile Rank (0%..100%)
       C. Rolling Bias (Predicted - Exact, Moving Avg) vs Exact Loss
       D. Mean Predicted Loss by Exact Loss Decile (D1..D10) vs Exact Loss Staircase
  2. `<prefix>_al_comparison.png`:
       A. Moving Average of Exact Loss vs Predicted Rank (%) + Oracle
       B. Cumulative Exact Loss Capture Curve (AL)
       C. Grouped Bar Comparison across 8 AL Ranking Metrics
       D. Rank Agreement Scatter between CSV #1 and CSV #2 colored by Exact Loss
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from plot_pred_vs_true_loss import (  # noqa: E402
    _kendalltau,
    _moving_avg,
    _ndcg_at_frac,
    _pearsonr,
    _spearmanr,
    load_predictions_file,
)


def _moving_std(arr: np.ndarray, w: int) -> np.ndarray:
    m = _moving_avg(arr, w)
    m2 = _moving_avg(arr * arr, w)
    return np.sqrt(np.maximum(m2 - m * m, 0.0))


def _al_metrics(yt: np.ndarray, yp: np.ndarray, top_k: int = 100) -> dict[str, float]:
    n = yt.size
    k_b = min(max(10, int(top_k)), n)
    ord_desc = np.argsort(-yp)
    ord_orc = np.argsort(-yt)
    t10_n = max(1, int(round(0.10 * n)))
    t20_n = max(1, int(round(0.20 * n)))
    mean_all = float(np.mean(yt))
    thr10 = float(np.quantile(yt, 0.90))
    return {
        "spearman": _spearmanr(yt, yp),
        "kendall": _kendalltau(yt, yp),
        "pearson": _pearsonr(yt, yp),
        "ndcg20": _ndcg_at_frac(yt, yp, 0.20),
        "rmse": float(np.sqrt(np.mean((yp - yt) ** 2))),
        "mae": float(np.mean(np.abs(yp - yt))),
        "bias_pred_minus_true": float(np.mean(yp - yt)),
        "top10_eff": float(np.sum(yt[ord_desc[:t10_n]]) / max(np.sum(yt[ord_orc[:t10_n]]), 1e-12)),
        "top20_eff": float(np.sum(yt[ord_desc[:t20_n]]) / max(np.sum(yt[ord_orc[:t20_n]]), 1e-12)),
        "topk_eff": float(np.sum(yt[ord_desc[:k_b]]) / max(np.sum(yt[ord_orc[:k_b]]), 1e-12)),
        "topk_mean": float(np.mean(yt[ord_desc[:k_b]])),
        "topk_lift": float(np.mean(yt[ord_desc[:k_b]]) / max(mean_all, 1e-12)),
        "topk_in_t10": float(np.mean(yt[ord_desc[:k_b]] >= thr10)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare two CSV prediction files (+ optional TabPFN reference), including Predicted MA vs Exact Loss."
    )
    parser.add_argument("--csv1", type=Path, required=True)
    parser.add_argument("--label1", type=str, default="predictions.csv (#1)")
    parser.add_argument("--csv2", type=Path, required=True)
    parser.add_argument("--label2", type=str, default="predictions(2).csv (#2)")
    parser.add_argument("--csv3", type=Path, default=None)
    parser.add_argument("--label3", type=str, default="predictions(3).csv (#3)")
    parser.add_argument("--ref", type=Path, default=None, help="Optional reference .npz/.csv (e.g. TabPFN v3.5)")
    parser.add_argument("--ref-label", type=str, default="TabPFN v3.5 (Full-Fit)")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--prefix", type=str, default="pool_predictions_1_vs_2")
    parser.add_argument("--window", type=int, default=150)
    parser.add_argument("--top-k", type=int, default=100)
    args = parser.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d1 = load_predictions_file(args.csv1)
    d2 = load_predictions_file(args.csv2)
    yt1, yp1 = np.asarray(d1["y_true"], dtype=np.float64), np.asarray(d1["y_pred"], dtype=np.float64)
    yt2, yp2 = np.asarray(d2["y_true"], dtype=np.float64), np.asarray(d2["y_pred"], dtype=np.float64)
    if yt1.size != yt2.size or float(np.max(np.abs(yt1 - yt2))) > 1e-2:
        raise ValueError("CSV #1 and CSV #2 do not have matching y_loss_total rows.")

    yt = yt1
    models: list[tuple[str, np.ndarray, str, str]] = [
        (args.label1, yp1, "#2563eb", "-"),
        (args.label2, yp2, "#9333ea", "-."),
    ]
    yp3: np.ndarray | None = None
    if args.csv3 is not None and args.csv3.is_file():
        d3 = load_predictions_file(args.csv3)
        yt3, yp3 = np.asarray(d3["y_true"], dtype=np.float64), np.asarray(d3["y_pred"], dtype=np.float64)
        if yt3.size != yt.size or float(np.max(np.abs(yt3 - yt))) > 1e-2:
            raise ValueError("CSV #3 does not have matching y_loss_total rows.")
        models.append((args.label3, yp3, "#0d9488", ":"))
    if args.ref is not None and args.ref.is_file():
        dr = load_predictions_file(args.ref)
        yr_t, yr_p = np.asarray(dr["y_true"], dtype=np.float64), np.asarray(dr["y_pred"], dtype=np.float64)
        if yr_t.size == yt.size and float(np.max(np.abs(yr_t - yt))) <= 1e-2:
            models.append((args.ref_label, yr_p, "#dc2626", "-"))

    n = yt.size
    w = max(5, min(int(args.window), n // 10))
    args.out_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11.4,
            "axes.titleweight": "bold",
            "axes.edgecolor": "#cbd5e1",
            "grid.color": "#e2e8f0",
        }
    )

    stats_summary = {lbl: _al_metrics(yt, yp, top_k=args.top_k) for lbl, yp, _, _ in models}

    # =========================================================================
    # FIGURE 1: Predicted Loss (Moving Average) as a Function of EXACT Loss
    # =========================================================================
    ord_exact = np.argsort(yt)
    yt_sorted = yt[ord_exact]
    pct_exact = np.linspace(0.0, 100.0, n)
    yt_ma = _moving_avg(yt_sorted, w)

    fig1, axes1 = plt.subplots(2, 2, figsize=(17.0, 11.8), dpi=170)
    fig1.patch.set_facecolor("white")
    ax_a, ax_b, ax_c, ax_d = axes1[0, 0], axes1[0, 1], axes1[1, 0], axes1[1, 1]

    # Zoom x-axis of Panel A/C to [p0.5, p99] so extreme tail outliers don't crush the curve
    x_lo = float(np.quantile(yt_sorted, 0.005))
    x_hi = float(np.quantile(yt_sorted, 0.99))
    mask_zoom = (yt_sorted >= x_lo) & (yt_sorted <= x_hi)

    # Panel A: Predicted MA vs Exact Loss value (X = exact loss, Y = predicted loss MA)
    ax_a.plot([x_lo, x_hi], [x_lo, x_hi], color="#16a34a", linestyle="--", linewidth=2.2, label="Idéal parfait (Prédit = Exact)", zorder=5)
    for lbl, yp, col, ls in models:
        yp_s = yp[ord_exact]
        yp_ma = _moving_avg(yp_s, w)
        yp_sd = _moving_std(yp_s, w)
        st = stats_summary[lbl]
        ax_a.fill_between(
            yt_sorted[mask_zoom],
            (yp_ma - 0.5 * yp_sd)[mask_zoom],
            (yp_ma + 0.5 * yp_sd)[mask_zoom],
            color=col,
            alpha=0.11,
            zorder=2,
        )
        ax_a.plot(
            yt_sorted[mask_zoom],
            yp_ma[mask_zoom],
            color=col,
            linestyle=ls,
            linewidth=2.4,
            label=f"{lbl} (ρ={st['spearman']:.3f}, r={st['pearson']:.3f}, MAE={st['mae']:.2f})",
            zorder=6,
        )
    ax_a.set_xlim(x_lo, x_hi)
    ax_a.set_xlabel("Loss RF-DETR exacte (réelle, triée croissante)")
    ax_a.set_ylabel(f"Loss prédite — Moyenne mobile (w={w}, bande ±0.5σ)")
    ax_a.set_title("A. Loss prédite (moyenne mobile) en fonction de la loss exacte")
    ax_a.grid(True, alpha=0.55)
    ax_a.legend(loc="upper left", fontsize=8.4, framealpha=0.94)

    # Panel B: Predicted MA vs Exact Loss Percentile Rank (%)
    ax_b.plot(pct_exact, yt_ma, color="#16a34a", linestyle="--", linewidth=2.3, label=f"Loss exacte réelle (moy.={np.mean(yt):.2f})", zorder=6)
    for lbl, yp, col, ls in models:
        yp_ma = _moving_avg(yp[ord_exact], w)
        ax_b.plot(
            pct_exact,
            yp_ma,
            color=col,
            linestyle=ls,
            linewidth=2.3,
            label=f"{lbl} — préd. MA (moy.={np.mean(yp):.2f})",
            zorder=5,
        )
    ax_b.set_xlim(0.0, 100.0)
    ax_b.set_ylim(0.0, float(np.quantile(yt_sorted, 0.995)) * 1.05)
    ax_b.set_xlabel("Rang percentile de la loss exacte croissante (0% = plus facile → 100% = plus difficile)")
    ax_b.set_ylabel(f"Loss (Moyenne mobile, w={w})")
    ax_b.set_title("B. Loss prédite (MA) vs Loss exacte par rang de difficulté réelle")
    ax_b.grid(True, alpha=0.55)
    ax_b.legend(loc="upper left", fontsize=8.5, framealpha=0.94)

    # Panel C: Rolling Bias (Predicted - Exact) vs Exact Loss
    ax_c.axhline(0.0, color="#16a34a", linestyle="--", linewidth=2.0, label="Zéro biais (Prédit = Exact)", zorder=4)
    for lbl, yp, col, ls in models:
        err_ma = _moving_avg(yp[ord_exact] - yt_sorted, w)
        b_mean = float(np.mean(yp - yt))
        ax_c.plot(
            yt_sorted[mask_zoom],
            err_ma[mask_zoom],
            color=col,
            linestyle=ls,
            linewidth=2.4,
            label=f"{lbl} (biais moy.={b_mean:+.2f})",
            zorder=6,
        )
    ax_c.axhspan(0.0, 5.0, color="#fef2f2", alpha=0.25, zorder=0)
    ax_c.axhspan(-5.0, 0.0, color="#eff6ff", alpha=0.25, zorder=0)
    ax_c.set_xlim(x_lo, x_hi)
    # Keep symmetric / comfortable y-limits
    all_err = np.concatenate([_moving_avg(yp[ord_exact] - yt_sorted, w)[mask_zoom] for _, yp, _, _ in models])
    ax_c.set_ylim(float(np.min(all_err)) - 0.35, float(np.max(all_err)) + 0.45)
    ax_c.text(x_lo + (x_hi - x_lo) * 0.02, float(np.max(all_err)) + 0.28, "↑ Sur-prédiction (Prédit > Exact)", fontsize=8.4, color="#b91c1c", fontweight="bold")
    ax_c.text(x_lo + (x_hi - x_lo) * 0.02, float(np.min(all_err)) - 0.25, "↓ Sous-prédiction (Prédit < Exact)", fontsize=8.4, color="#1d4ed8", fontweight="bold")
    ax_c.set_xlabel("Loss RF-DETR exacte (réelle)")
    ax_c.set_ylabel(f"Erreur signée (Prédit − Exact, MA w={w})")
    ax_c.set_title("C. Biais de prédiction glissant en fonction de la loss exacte")
    ax_c.grid(True, alpha=0.55)
    ax_c.legend(loc="upper right", fontsize=8.5, framealpha=0.94)

    # Panel D: Mean Predicted Loss per EXACT Loss Decile (D1..D10)
    dec_idx = np.array_split(ord_exact, 10)
    xs_d = np.arange(1, 11)
    exact_dec_means = [float(np.mean(yt[idx])) for idx in dec_idx]
    ax_d.bar(xs_d, exact_dec_means, width=0.58, color="#dcfce7", edgecolor="#16a34a", linewidth=1.6, label="Loss exacte moyenne (cible)", zorder=2)
    for x_i, val in zip(xs_d, exact_dec_means):
        ax_d.text(x_i, val + 0.08, f"{val:.2f}", ha="center", va="bottom", fontsize=7.8, color="#15803d", fontweight="bold")
    for lbl, yp, col, ls in models:
        pred_dec_means = [float(np.mean(yp[idx])) for idx in dec_idx]
        ax_d.plot(
            xs_d,
            pred_dec_means,
            color=col,
            linestyle=ls,
            linewidth=2.4,
            marker="o",
            markersize=5.6,
            markeredgecolor="white",
            markeredgewidth=0.8,
            label=f"{lbl} (D1={pred_dec_means[0]:.2f} → D10={pred_dec_means[-1]:.2f})",
            zorder=5,
        )
    ax_d.set_xticks(xs_d)
    ax_d.set_xticklabels([f"D{i}" for i in range(1, 11)], fontweight="bold")
    ax_d.set_xlabel("Décile de loss EXACTE (D1 = 10% plus faciles → D10 = 10% plus difficiles)")
    ax_d.set_ylabel("Loss moyenne")
    ax_d.set_title("D. Réponse moyenne des prédicteurs par décile de loss exacte")
    ax_d.grid(True, axis="y", alpha=0.55)
    ax_d.legend(loc="upper left", fontsize=8.3, framealpha=0.94)

    subtitle_parts = [f"{lbl} (ρ={stats_summary[lbl]['spearman']:.4f})" for lbl, _, _, _ in models]
    fig1.suptitle(
        f"Loss Prédite (Moyenne Mobile w={w}) en fonction de la Loss Exacte — Pool non vu (N={n:,})\n"
        + "  vs  ".join(subtitle_parts),
        fontsize=12.2,
        fontweight="bold",
        y=0.995,
    )
    fig1.tight_layout(rect=[0.0, 0.0, 1.0, 0.945])
    out1 = args.out_dir / f"{args.prefix}_pred_vs_exact_ma.png"
    fig1.savefig(out1, bbox_inches="tight")
    plt.close(fig1)
    print(f"[saved] {out1}")

    # =========================================================================
    # FIGURE 2: Complete Active Learning Comparison (CSV #1 vs CSV #2 vs TabPFN)
    # =========================================================================
    fig2, axes2 = plt.subplots(2, 2, figsize=(17.0, 11.8), dpi=170)
    fig2.patch.set_facecolor("white")
    bx_ma, bx_cap, bx_bar, bx_agr = axes2[0, 0], axes2[0, 1], axes2[1, 0], axes2[1, 1]

    # A. Classic Moving Average of Exact Loss sorted by Predicted Loss ascending
    bx_ma.plot(pct_exact, yt_ma, color="#16a34a", linestyle="--", linewidth=2.2, label="Oracle (parfait)")
    bx_ma.axhline(float(np.mean(yt)), color="#64748b", linestyle=":", linewidth=1.6, label=f"Aléatoire (moy.={np.mean(yt):.2f})")
    for lbl, yp, col, ls in models:
        ma_y = _moving_avg(yt[np.argsort(yp)], w)
        st = stats_summary[lbl]
        bx_ma.plot(pct_exact, ma_y, color=col, linestyle=ls, linewidth=2.3, label=f"{lbl} (ρ={st['spearman']:.4f})")
    bx_ma.set_title(f"A. Loss exacte (MA w={w}) triée par loss prédite croissante")
    bx_ma.set_xlabel("Rang trié par loss prédite croissante (%)")
    bx_ma.set_ylabel("Loss RF-DETR exacte (Moving Avg)")
    bx_ma.grid(True, alpha=0.45)
    bx_ma.legend(loc="upper left", fontsize=8.5, framealpha=0.94)

    # B. Cumulative Loss Capture Curve
    total_loss = max(float(np.sum(yt)), 1e-12)
    x_cap = np.linspace(100.0 / n, 100.0, n)
    bx_cap.plot(x_cap, np.cumsum(yt[np.argsort(-yt)]) / total_loss * 100.0, color="#16a34a", linestyle="--", linewidth=2.2, label="Oracle")
    bx_cap.plot([0, 100], [0, 100], color="#64748b", linestyle=":", linewidth=1.6, label="Aléatoire")
    for lbl, yp, col, ls in models:
        cap = np.cumsum(yt[np.argsort(-yp)]) / total_loss * 100.0
        st = stats_summary[lbl]
        bx_cap.plot(x_cap, cap, color=col, linestyle=ls, linewidth=2.3, label=f"{lbl} (Top-20%={st['top20_eff']*100:.1f}%, Top-100={st['topk_mean']:.2f})")
    bx_cap.axvline(10.0, color="#ef4444", linestyle=":", alpha=0.55)
    bx_cap.axvline(20.0, color="#f59e0b", linestyle=":", alpha=0.65)
    bx_cap.set_xlim(0, 100)
    bx_cap.set_ylim(0, 100)
    bx_cap.set_title("B. Courbe de capture cumulée de la loss exacte (AL)")
    bx_cap.set_xlabel("Top-K% d'images sélectionnées (par loss prédite décroissante)")
    bx_cap.set_ylabel("% cumulé de la loss exacte capturée")
    bx_cap.grid(True, alpha=0.45)
    bx_cap.legend(loc="lower right", fontsize=8.3, framealpha=0.94)

    # C. Grouped Bar Comparison across 8 metrics
    metric_specs = [
        ("Spearman ρ", "spearman"),
        ("Kendall τ", "kendall"),
        ("Pearson r", "pearson"),
        ("NDCG@20%", "ndcg20"),
        ("Top-10% Eff.", "top10_eff"),
        ("Top-20% Eff.", "top20_eff"),
        (f"Top-{args.top_k} Eff.", "topk_eff"),
        (f"Top-{args.top_k}∈T10%", "topk_in_t10"),
    ]
    xs_m = np.arange(len(metric_specs))
    n_m = len(models)
    bw = 0.78 / n_m
    max_v = 0.0
    for mi, (lbl, _, col, _) in enumerate(models):
        vals = [stats_summary[lbl][k] for _, k in metric_specs]
        max_v = max(max_v, max(vals))
        offs = (mi - (n_m - 1) / 2.0) * bw
        bars = bx_bar.bar(xs_m + offs, vals, width=bw * 0.94, color=col, alpha=0.9, label=lbl)
        for rect in bars:
            h = rect.get_height()
            bx_bar.text(
                rect.get_x() + rect.get_width() / 2.0,
                h + 0.015,
                f"{h:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
                rotation=90,
            )
    bx_bar.set_xticks(xs_m)
    bx_bar.set_xticklabels([lbl for lbl, _ in metric_specs], rotation=20, ha="right", fontsize=8.8)
    bx_bar.set_ylim(0.0, min(1.08, max_v + 0.16))
    bx_bar.set_ylabel("Score")
    bx_bar.set_title("C. Synthèse comparative des métriques Active Learning")
    bx_bar.grid(True, axis="y", alpha=0.45)
    bx_bar.legend(loc="upper left", fontsize=8.4, framealpha=0.94)

    # D. Rank agreement scatter: latest CSV (#3 if given, else #2) vs CSV #1 colored by exact loss
    cmp_y = yp3 if yp3 is not None else yp2
    cmp_lbl = args.label3 if yp3 is not None else args.label2
    cmp_col = "#0d9488" if yp3 is not None else "#9333ea"
    pct1 = (np.argsort(np.argsort(yp1)) + 0.5) / n * 100.0
    pct2 = (np.argsort(np.argsort(cmp_y)) + 0.5) / n * 100.0
    agr12 = _spearmanr(yp1, cmp_y)
    top1_set = set(np.argsort(-yp1)[: args.top_k].tolist())
    top2_set = set(np.argsort(-cmp_y)[: args.top_k].tolist())
    ov12 = len(top1_set & top2_set)
    jacc12 = ov12 / max(1, len(top1_set | top2_set)) * 100.0

    vmax_c = float(np.quantile(yt, 0.97))
    sc = bx_agr.scatter(pct1, pct2, c=np.clip(yt, 0.0, vmax_c), cmap="turbo", s=7, alpha=0.48, rasterized=True)
    bx_agr.plot([0, 100], [0, 100], color="#0f172a", linestyle="--", linewidth=1.4)
    bx_agr.axvline(90.0, color="#2563eb", linestyle=":", alpha=0.65)
    bx_agr.axhline(90.0, color=cmp_col, linestyle=":", alpha=0.65)
    cb = fig2.colorbar(sc, ax=bx_agr, fraction=0.046, pad=0.03)
    cb.set_label("Loss RF-DETR exacte (clippée p97)", fontsize=8.6)
    bx_agr.set_xlim(0, 100)
    bx_agr.set_ylim(0, 100)
    bx_agr.set_xlabel(f"Rang percentile prédit — {args.label1} (%)")
    bx_agr.set_ylabel(f"Rang percentile prédit — {cmp_lbl} (%)")
    bx_agr.set_title(
        f"D. Accord de classement ({args.label1} vs {cmp_lbl})\n"
        f"Spearman = {agr12:.4f} | Top-{args.top_k} communs = {ov12}/{args.top_k} (Jaccard = {jacc12:.1f}%)",
        fontsize=10.5,
    )
    bx_agr.grid(True, alpha=0.45)

    title_models = " vs ".join(lbl for lbl, _, _, _ in models)
    fig2.suptitle(
        f"Comparaison Active Learning complète — {title_models} (Pool N={n:,})",
        fontsize=12.0,
        fontweight="bold",
        y=0.995,
    )
    fig2.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    out2 = args.out_dir / f"{args.prefix}_al_comparison.png"
    fig2.savefig(out2, bbox_inches="tight")
    plt.close(fig2)
    print(f"[saved] {out2}")

    summary_path = args.out_dir / "comparison_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "n": int(n),
                "window": int(w),
                "models": stats_summary,
                "agreement_csv1_vs_csv2": {
                    "spearman": agr12,
                    "top100_overlap": ov12,
                    "top100_jaccard_pct": jacc12,
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps(stats_summary, indent=2))


if __name__ == "__main__":
    main()

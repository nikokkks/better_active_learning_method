#!/usr/bin/env python3
"""Generate complete Active Learning vs Random benchmark plots from CSV logs & per-cycle metrics.

Produces up to 4 publication-grade figures in `--out-dir`:
  1. `benchmark_al_vs_random_curves.png` :
     4-panel dashboard (mAP50-95 learning curve, mAP50 & mAP75, per-cycle Delta AL-Random, FN & Loss p90)
  2. `benchmark_per_class_delta.png` :
     Per-class AP50-95 & AP75 deltas (AL minus Random) across all 20 VOC classes (last cycle & mean C2..Cn)
  3. `benchmark_predictor_diagnostics.png` :
     Loss Predictor (TabPFN v3.5 / DL) ranking stability & Top-K Oracle capture across cycles
  4. `benchmark_training_convergence.png` :
     RF-DETR epoch-by-epoch convergence (`val/ema_mAP_50_95`, `train/loss`, `train/lr`) across cycles
     when per-cycle training CSVs (`cycle_*_metrics.csv` or `metrics.csv`) are available.

Usage:
    python scripts/RF_DETR/plot_benchmark_results.py \
        --al-csv performances_bench_al_tabpfn4c.csv \
        --random-csv performances_bench_random_tabpfn4c.csv \
        --al-train-dir runs/rf_detr/training/rf_detr_bench_al_tabpfn4c \
        --random-train-dir runs/rf_detr/training/rf_detr_bench_random_tabpfn4c \
        --out-dir runs/rf_detr/benchmark_plots_tabpfn4c
"""

from __future__ import annotations

import argparse
import csv
import math
import re
from pathlib import Path
from typing import Any

import numpy as np


def _safe_float(val: Any, default: float = float("nan")) -> float:
    if val is None:
        return default
    s = str(val).strip()
    if not s:
        return default
    try:
        return float(s)
    except ValueError:
        return default


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _col_array(rows: list[dict[str, str]], key: str, scale: float = 1.0) -> np.ndarray:
    return np.array([_safe_float(r.get(key)) * scale for r in rows], dtype=np.float64)


def plot_al_vs_random_curves(
    al_rows: list[dict[str, str]],
    rnd_rows: list[dict[str, str]],
    out_path: Path,
    predictor_label: str = "TabPFN v3.5 + Hybrid",
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = min(len(al_rows), len(rnd_rows))
    if n == 0:
        return
    al_r = al_rows[:n]
    rn_r = rnd_rows[:n]

    cycles = np.arange(1, n + 1)
    labeled = np.array([int(round(_safe_float(r.get("n_labeled_images"), 0.0))) for r in al_r])
    x_labels = [f"{lbl}\n(C{c})" for lbl, c in zip(labeled, cycles)]

    al_map = _col_array(al_r, "mAP50_95", 100.0)
    rn_map = _col_array(rn_r, "mAP50_95", 100.0)
    al_map50 = _col_array(al_r, "mAP50", 100.0)
    rn_map50 = _col_array(rn_r, "mAP50", 100.0)
    al_map75 = _col_array(al_r, "mAP75", 100.0)
    rn_map75 = _col_array(rn_r, "mAP75", 100.0)
    al_fn = _col_array(al_r, "fn_at_025", 1.0)
    rn_fn = _col_array(rn_r, "fn_at_025", 1.0)
    al_p90 = _col_array(al_r, "loss_total_p90", 1.0)
    rn_p90 = _col_array(rn_r, "loss_total_p90", 1.0)

    d_map = al_map - rn_map
    d_map75 = al_map75 - rn_map75
    acq_slice = slice(1, n) if n >= 2 else slice(0, n)
    wins_map = int(np.sum(d_map[acq_slice] > 0))
    n_acq = max(1, n - 1) if n >= 2 else 1
    mean_d_map = float(np.nanmean(d_map[acq_slice]))
    mean_d_map75 = float(np.nanmean(d_map75[acq_slice]))

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.2), dpi=160)
    ax_a, ax_b, ax_c, ax_d = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    # Panel A: mAP50-95 learning curve
    ax_a.plot(cycles, al_map, color="#6d28d9", marker="o", linewidth=2.6, markersize=6.5, label=f"Active Learning ({predictor_label})")
    ax_a.plot(cycles, rn_map, color="#64748b", marker="s", linestyle="--", linewidth=2.2, markersize=6.0, label="Random Baseline")
    ax_a.fill_between(
        cycles, rn_map, al_map, where=(al_map >= rn_map), interpolate=True, color="#7c3aed", alpha=0.14,
        label=f"Avantage AL ({wins_map}/{n_acq} cycles acq., {mean_d_map:+.2f} pt moy.)",
    )
    ax_a.fill_between(
        cycles, rn_map, al_map, where=(al_map < rn_map), interpolate=True, color="#ef4444", alpha=0.12
    )
    for c, av, rv in zip(cycles, al_map, rn_map):
        if math.isfinite(av):
            ax_a.annotate(f"{av:.2f}%", (c, av), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.0, color="#5b21b6", fontweight="bold")
        if math.isfinite(rv):
            ax_a.annotate(f"{rv:.2f}%", (c, rv), textcoords="offset points", xytext=(0, -13), ha="center", fontsize=7.6, color="#475569")
    ax_a.set_xticks(cycles)
    ax_a.set_xticklabels(x_labels, fontsize=8.5)
    ax_a.set_ylabel("mAP50-95 (%)")
    ax_a.set_title("A. Courbe d'apprentissage — mAP50-95 (Frozen Test)", fontsize=11.5, fontweight="bold")
    ax_a.grid(True, alpha=0.3)
    ax_a.legend(loc="lower right", fontsize=8.3)

    # Panel B: mAP50 & mAP75
    ax_b.plot(cycles, al_map50, color="#7c3aed", marker="o", linewidth=2.4, label="AL — mAP50")
    ax_b.plot(cycles, rn_map50, color="#94a3b8", marker="s", linestyle="--", linewidth=2.0, label="Random — mAP50")
    ax_b.plot(cycles, al_map75, color="#0284c7", marker="D", linewidth=2.4, label="AL — mAP75")
    ax_b.plot(cycles, rn_map75, color="#64748b", marker="^", linestyle="--", linewidth=2.0, label="Random — mAP75")
    ax_b.set_xticks(cycles)
    ax_b.set_xticklabels(x_labels, fontsize=8.5)
    ax_b.set_ylabel("Score (%)")
    ax_b.set_title("B. Précision globale (mAP50) & Haute IoU (mAP75)", fontsize=11.5, fontweight="bold")
    ax_b.grid(True, alpha=0.3)
    ax_b.legend(loc="lower right", fontsize=8.2, ncol=2)

    # Panel C: Per-cycle Delta (AL - Random)
    bar_colors = ["#7c3aed" if v >= 0 else "#e11d48" for v in d_map]
    bars = ax_c.bar(cycles, d_map, width=0.52, color=bar_colors, alpha=0.88, label="Δ mAP50-95 (AL − Random)")
    ax_c.plot(cycles, d_map75, color="#0284c7", marker="D", linewidth=2.2, markersize=5.5, label="Δ mAP75 (AL − Random)")
    ax_c.axhline(0.0, color="#111827", linewidth=1.1)
    if n >= 2:
        ax_c.axhline(mean_d_map, color="#6d28d9", linestyle="--", linewidth=1.6, label=f"Moy. Δ mAP50-95 (C2→C{n}): {mean_d_map:+.2f} pt")
    for rect, v in zip(bars, d_map):
        if math.isfinite(v):
            va = "bottom" if v >= 0 else "top"
            off = 0.06 if v >= 0 else -0.06
            ax_c.text(rect.get_x() + rect.get_width() / 2.0, v + off, f"{v:+.2f}", ha="center", va=va, fontsize=8.3, fontweight="bold")
    ax_c.set_xticks(cycles)
    ax_c.set_xticklabels(x_labels, fontsize=8.5)
    ax_c.set_ylabel("Écart AL − Random (points de %)")
    ax_c.set_title(f"C. Avantage cycle par cycle Δ (mAP50-95: {mean_d_map:+.2f} pt | mAP75: {mean_d_map75:+.2f} pt)", fontsize=11.0, fontweight="bold")
    ax_c.grid(True, axis="y", alpha=0.3)
    ax_c.legend(loc="best", fontsize=8.2)

    # Panel D: FN@0.25 & Loss p90
    ax_d.plot(cycles, al_fn, color="#6d28d9", marker="o", linewidth=2.4, label="FN @0.25 — AL (↓)")
    ax_d.plot(cycles, rn_fn, color="#64748b", marker="s", linestyle="--", linewidth=2.0, label="FN @0.25 — Random (↓)")
    ax_d.fill_between(cycles, al_fn, rn_fn, where=(al_fn <= rn_fn), interpolate=True, color="#10b981", alpha=0.14, label="Objets sauvés par AL")
    ax_d.set_xticks(cycles)
    ax_d.set_xticklabels(x_labels, fontsize=8.5)
    ax_d.set_ylabel("Faux Négatifs @ conf ≥ 0.25 (↓)", color="#4c1d95")
    ax_d.grid(True, alpha=0.3)

    ax_d2 = ax_d.twinx()
    ax_d2.plot(cycles, al_p90, color="#d97706", marker="o", linewidth=2.1, linestyle="-.", label="Loss p90 — AL (↓)")
    ax_d2.plot(cycles, rn_p90, color="#92400e", marker="^", linewidth=1.8, linestyle=":", label="Loss p90 — Random (↓)")
    ax_d2.set_ylabel("Loss p90 — queue difficile (↓)", color="#92400e")

    h1, l1 = ax_d.get_legend_handles_labels()
    h2, l2 = ax_d2.get_legend_handles_labels()
    ax_d.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.8)
    ax_d.set_title("D. Objets manqués (FN @0.25) & Queue difficile (Loss p90)", fontsize=11.5, fontweight="bold")

    fig.suptitle(
        f"Benchmark RF-DETR sur {n} Cycles ({labeled[0]} → {labeled[-1]} images labellisées) — Active Learning ({predictor_label}) vs Random",
        fontsize=13.5,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_per_class_delta(
    al_pc_path: Path,
    rnd_pc_path: Path,
    out_path: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    al_rows = _read_csv_rows(al_pc_path)
    rn_rows = _read_csv_rows(rnd_pc_path)
    if not al_rows or not rn_rows:
        return

    def _group_by_run(rows: list[dict[str, str]]) -> dict[int, dict[str, dict[str, float]]]:
        out: dict[int, dict[str, dict[str, float]]] = {}
        for r in rows:
            rid = int(_safe_float(r.get("run_id"), 0))
            cname = str(r.get("class_name", "")).strip()
            if not cname:
                continue
            out.setdefault(rid, {})[cname] = {
                "mAP50_95": _safe_float(r.get("mAP50_95")) * 100.0,
                "mAP75": _safe_float(r.get("mAP75")) * 100.0,
            }
        return out

    al_g = _group_by_run(al_rows)
    rn_g = _group_by_run(rn_rows)
    al_rids = sorted(al_g.keys())
    rn_rids = sorted(rn_g.keys())
    n = min(len(al_rids), len(rn_rids))
    if n == 0:
        return

    classes = sorted(set(al_g[al_rids[-1]].keys()) & set(rn_g[rn_rids[-1]].keys()))
    if not classes:
        return

    acq_idx = list(range(1, n)) if n >= 2 else [0]
    last_i = n - 1

    mean_d95, mean_d75, last_d95 = [], [], []
    for c in classes:
        d95_list = [
            al_g[al_rids[i]][c]["mAP50_95"] - rn_g[rn_rids[i]][c]["mAP50_95"]
            for i in acq_idx
            if c in al_g[al_rids[i]] and c in rn_g[rn_rids[i]]
        ]
        d75_list = [
            al_g[al_rids[i]][c]["mAP75"] - rn_g[rn_rids[i]][c]["mAP75"]
            for i in acq_idx
            if c in al_g[al_rids[i]] and c in rn_g[rn_rids[i]]
        ]
        mean_d95.append(float(np.nanmean(d95_list)) if d95_list else 0.0)
        mean_d75.append(float(np.nanmean(d75_list)) if d75_list else 0.0)
        last_d95.append(al_g[al_rids[last_i]][c]["mAP50_95"] - rn_g[rn_rids[last_i]][c]["mAP50_95"])

    order = np.argsort(mean_d95)
    cls_s = [classes[i] for i in order]
    m95_s = np.array([mean_d95[i] for i in order])
    m75_s = np.array([mean_d75[i] for i in order])
    l95_s = np.array([last_d95[i] for i in order])

    y = np.arange(len(cls_s))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 7.2), dpi=160, sharey=True)

    c1 = ["#7c3aed" if v >= 0 else "#e11d48" for v in m95_s]
    ax1.barh(y, m95_s, height=0.65, color=c1, alpha=0.88)
    ax1.axvline(0.0, color="#111827", linewidth=1.1)
    for yi, v in zip(y, m95_s):
        ax1.text(v + (0.08 if v >= 0 else -0.08), yi, f"{v:+.2f}", va="center", ha="left" if v >= 0 else "right", fontsize=8.0)
    wins95 = int(np.sum(m95_s > 0))
    span_lbl = f"C2→C{n}" if n >= 2 else "C1"
    ax1.set_yticks(y)
    ax1.set_yticklabels(cls_s, fontsize=9.0)
    ax1.set_xlabel("Δ mAP50-95 (points de %, AL − Random)")
    ax1.set_title(f"Gain moyen par classe ({span_lbl}) — mAP50-95 ({wins95}/{len(cls_s)} gagnées)", fontsize=11.0, fontweight="bold")
    ax1.grid(True, axis="x", alpha=0.3)

    c2 = ["#0284c7" if v >= 0 else "#e11d48" for v in l95_s]
    ax2.barh(y, l95_s, height=0.65, color=c2, alpha=0.88)
    ax2.axvline(0.0, color="#111827", linewidth=1.1)
    for yi, v in zip(y, l95_s):
        ax2.text(v + (0.08 if v >= 0 else -0.08), yi, f"{v:+.2f}", va="center", ha="left" if v >= 0 else "right", fontsize=8.0)
    wins_last = int(np.sum(l95_s > 0))
    ax2.set_xlabel("Δ mAP50-95 (points de %, AL − Random)")
    ax2.set_title(f"Dernier cycle (C{n}) — Δ mAP50-95 ({wins_last}/{len(cls_s)} gagnées)", fontsize=11.0, fontweight="bold")
    ax2.grid(True, axis="x", alpha=0.3)

    fig.suptitle("Analyse par classe PASCAL VOC 2007 — Active Learning vs Random", fontsize=13.0, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_predictor_diagnostics(
    al_rows: list[dict[str, str]],
    out_path: Path,
    predictor_label: str = "TabPFN v3.5 (Full-Fit train+val)",
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not al_rows:
        return
    cycles = np.arange(1, len(al_rows) + 1)
    labeled = [int(round(_safe_float(r.get("n_labeled_images"), 0.0))) for r in al_rows]
    x_labels = [f"C{c}\n({lbl})" for c, lbl in zip(cycles, labeled)]

    rho_tot = _col_array(al_rows, "predictor_test_spearman_total")
    tau_tot = _col_array(al_rows, "predictor_test_kendall_total")
    pear_tot = _col_array(al_rows, "predictor_test_pearson_total")
    ndcg20 = _col_array(al_rows, "predictor_test_ndcg20")
    t10_eff = _col_array(al_rows, "predictor_test_top10_oracle_ratio", 100.0)
    t20_eff = _col_array(al_rows, "predictor_test_top20_oracle_ratio", 100.0)
    t100_in10 = _col_array(al_rows, "predictor_test_top100_in_top10pct", 100.0)
    t10_lift = _col_array(al_rows, "predictor_test_top10_lift")

    if not np.any(np.isfinite(rho_tot)):
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.2, 5.6), dpi=160)

    # Panel A: Ranking metrics across cycles
    for arr, lbl, col, mk in [
        (ndcg20, "NDCG@20% — Pool", "#0f766e", "P"),
        (rho_tot, "Spearman ρ — Loss Totale Pool", "#7c3aed", "o"),
        (pear_tot, "Pearson r — Pool", "#2563eb", "s"),
        (tau_tot, "Kendall τ — Pool", "#d97706", "^"),
    ]:
        if np.any(np.isfinite(arr)):
            ax1.plot(cycles, arr, label=lbl, color=col, marker=mk, linewidth=2.3, markersize=6.0)
            for cx, vy in zip(cycles, arr):
                if math.isfinite(vy) and lbl.startswith(("Spearman", "NDCG")):
                    ax1.annotate(f"{vy:.3f}", (cx, vy), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.0, color=col, fontweight="bold")
    ax1.set_xticks(cycles)
    ax1.set_xticklabels(x_labels, fontsize=8.5)
    ax1.set_ylabel("Score de ranking (Spearman / Kendall / Pearson / NDCG)")
    ax1.set_title("A. Qualité du ranking sur le pool non labellisé", fontsize=11.2, fontweight="bold")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="best", fontsize=8.2)

    # Panel B: Oracle Capture & Top-100 hit-rate + Top-10% lift
    w = 0.34
    if np.any(np.isfinite(t100_in10)):
        ax2.bar(cycles, t100_in10, width=w, color="#7c3aed", alpha=0.82, label="Top-100 prédits ∈ vrai Top-10% (%)")
    if np.any(np.isfinite(t20_eff)):
        ax2.plot(cycles, t20_eff, color="#059669", marker="o", linewidth=2.3, label="Capture Oracle Top-20% (%)")
    if np.any(np.isfinite(t10_eff)):
        ax2.plot(cycles, t10_eff, color="#0284c7", marker="s", linewidth=2.1, linestyle="--", label="Capture Oracle Top-10% (%)")
    ax2.axhline(10.0, color="#dc2626", linestyle=":", linewidth=1.4, label="Baseline Random (10%)")
    ax2.set_xticks(cycles)
    ax2.set_xticklabels(x_labels, fontsize=8.5)
    ax2.set_ylabel("Taux de capture / précision (%)")
    ax2.set_ylim(0, 105)
    ax2.grid(True, alpha=0.3)

    ax2_r = ax2.twinx()
    if np.any(np.isfinite(t10_lift)):
        ax2_r.plot(cycles, t10_lift, color="#ea580c", marker="D", linestyle="-.", linewidth=2.1, label="Lift Top-10% vs Random (×)")
        ax2_r.set_ylabel("Lift Top-10% (× Random)", color="#ea580c")
        ax2_r.set_ylim(1.0, max(2.2, float(np.nanmax(t10_lift)) + 0.25))

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.8)
    ax2.set_title("B. Capture Oracle & Enrichissement Top-K au fil des cycles", fontsize=11.2, fontweight="bold")

    fig.suptitle(f"Diagnostics du Prédicteur de Loss — {predictor_label}", fontsize=13.0, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _parse_epoch_metrics(csv_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract per-epoch (epochs, val_ema_map50_95, train_loss, val_loss, train_lr) from RF-DETR metrics.csv."""
    rows = _read_csv_rows(csv_path)
    by_ep: dict[int, dict[str, float]] = {}
    for r in rows:
        ep_f = _safe_float(r.get("epoch"))
        if not math.isfinite(ep_f):
            continue
        ep = int(ep_f)
        entry = by_ep.setdefault(ep, {})
        for col, dst in [
            ("val/ema_mAP_50_95", "val_map"),
            ("val/mAP_50_95", "val_map_raw"),
            ("train/loss", "train_loss"),
            ("val/loss", "val_loss"),
            ("train/lr", "train_lr"),
        ]:
            v = _safe_float(r.get(col))
            if math.isfinite(v):
                entry[dst] = v
    eps = sorted(by_ep.keys())
    if not eps:
        empty = np.array([], dtype=np.float64)
        return empty, empty, empty, empty, empty
    ep_arr = np.array(eps, dtype=np.float64)
    val_map = np.array([by_ep[e].get("val_map", by_ep[e].get("val_map_raw", float("nan"))) * 100.0 for e in eps], dtype=np.float64)
    tr_loss = np.array([by_ep[e].get("train_loss", float("nan")) for e in eps], dtype=np.float64)
    va_loss = np.array([by_ep[e].get("val_loss", float("nan")) for e in eps], dtype=np.float64)
    tr_lr = np.array([by_ep[e].get("train_lr", float("nan")) for e in eps], dtype=np.float64)
    return ep_arr, val_map, tr_loss, va_loss, tr_lr


def _discover_cycle_metric_files(train_dir: Path | None) -> list[tuple[int, Path]]:
    if train_dir is None or not train_dir.is_dir():
        return []
    found: list[tuple[int, Path]] = []
    for p in sorted(train_dir.glob("cycle_*_metrics.csv")):
        m = re.match(r"cycle_(\d+)_metrics\.csv$", p.name)
        if m:
            found.append((int(m.group(1)), p))
    if found:
        return sorted(found, key=lambda t: t[0])
    single = train_dir / "metrics.csv"
    if single.is_file():
        return [(1, single)]
    return []


def plot_training_convergence(
    al_train_dir: Path | None,
    rnd_train_dir: Path | None,
    out_path: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    al_files = _discover_cycle_metric_files(al_train_dir)
    rn_files = _discover_cycle_metric_files(rnd_train_dir)
    if not al_files and not rn_files:
        return

    cmap = plt.get_cmap("viridis")
    max_c = max([c for c, _ in al_files + rn_files], default=1)

    al_parsed = [(c, *_parse_epoch_metrics(p)) for c, p in al_files]
    rn_parsed = [(c, *_parse_epoch_metrics(p)) for c, p in rn_files]
    has_val_loss = any(np.any(np.isfinite(vl)) for _, ep, _, _, vl, _ in al_parsed + rn_parsed if ep.size > 0)

    if has_val_loss:
        fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.0), dpi=160)
        ax_val, ax_vloss, ax_loss, ax_lr = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]
    else:
        fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.2), dpi=160)
        ax_val, ax_loss, ax_lr = axes
        ax_vloss = None

    for c, ep, vm, tl, vl, lr in al_parsed:
        if ep.size == 0:
            continue
        col = cmap(0.15 + 0.75 * (c - 1) / max(1, max_c - 1)) if max_c > 1 else "#6d28d9"
        ax_val.plot(ep, vm, color=col, linewidth=2.1, label=f"AL C{c} (max {np.nanmax(vm):.1f}%)")
        if ax_vloss is not None and np.any(np.isfinite(vl)):
            ax_vloss.plot(ep, vl, color=col, linewidth=2.1, label=f"AL C{c} (min {np.nanmin(vl):.3f})")
        ax_loss.plot(ep, tl, color=col, linewidth=1.9, label=f"AL C{c}")
        if np.any(np.isfinite(lr)):
            ax_lr.plot(ep, lr, color=col, linewidth=1.7, label=f"AL C{c}")

    for c, ep, vm, tl, vl, _ in rn_parsed:
        if ep.size == 0:
            continue
        col = cmap(0.15 + 0.75 * (c - 1) / max(1, max_c - 1)) if max_c > 1 else "#64748b"
        ax_val.plot(ep, vm, color=col, linestyle="--", linewidth=1.5, alpha=0.72, label=f"RND C{c} (max {np.nanmax(vm):.1f}%)")
        if ax_vloss is not None and np.any(np.isfinite(vl)):
            ax_vloss.plot(ep, vl, color=col, linestyle="--", linewidth=1.5, alpha=0.72, label=f"RND C{c} (min {np.nanmin(vl):.3f})")
        ax_loss.plot(ep, tl, color=col, linestyle="--", linewidth=1.3, alpha=0.65)

    ax_val.set_title("Validation EMA mAP50-95 par époque", fontsize=11.0, fontweight="bold")
    ax_val.set_xlabel("Époque")
    ax_val.set_ylabel("val/ema_mAP_50_95 (%)")
    ax_val.grid(True, alpha=0.3)
    ax_val.legend(loc="lower right", fontsize=7.6)

    if ax_vloss is not None:
        ax_vloss.set_title("Validation Loss Totale (critère best checkpoint)", fontsize=11.0, fontweight="bold")
        ax_vloss.set_xlabel("Époque")
        ax_vloss.set_ylabel("val/loss (↓)")
        ax_vloss.grid(True, alpha=0.3)
        ax_vloss.legend(loc="upper right", fontsize=7.6)

    ax_loss.set_title("Train Loss RF-DETR par époque", fontsize=11.0, fontweight="bold")
    ax_loss.set_xlabel("Époque")
    ax_loss.set_ylabel("train/loss")
    ax_loss.grid(True, alpha=0.3)
    ax_loss.legend(loc="upper right", fontsize=7.8)

    ax_lr.set_title("Schedule Learning Rate (Warmup + Cosine)", fontsize=11.0, fontweight="bold")
    ax_lr.set_xlabel("Époque")
    ax_lr.set_ylabel("train/lr")
    ax_lr.grid(True, alpha=0.3)
    if ax_lr.get_legend_handles_labels()[0]:
        ax_lr.legend(loc="upper right", fontsize=7.8)

    fig.suptitle("Convergence d'entraînement RF-DETR au fil des cycles (AL plein vs Random pointillé)", fontsize=13.0, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot Active Learning vs Random benchmark curves, per-class deltas, predictor diagnostics & RF-DETR convergence."
    )
    parser.add_argument("--al-csv", type=Path, required=True, help="Path to AL performances CSV")
    parser.add_argument("--random-csv", type=Path, required=True, help="Path to Random performances CSV")
    parser.add_argument("--al-per-class-csv", type=Path, default=None, help="Optional AL per-class CSV (auto-derived if omitted)")
    parser.add_argument("--random-per-class-csv", type=Path, default=None, help="Optional Random per-class CSV (auto-derived if omitted)")
    parser.add_argument("--al-train-dir", type=Path, default=None, help="Optional AL RF-DETR training dir for epoch convergence plots")
    parser.add_argument("--random-train-dir", type=Path, default=None, help="Optional Random RF-DETR training dir for epoch convergence plots")
    parser.add_argument("--predictor-label", type=str, default="TabPFN v3.5 + Hybrid", help="Legend label for AL predictor")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for generated PNG plots")
    args = parser.parse_args()

    al_rows = _read_csv_rows(args.al_csv)
    rn_rows = _read_csv_rows(args.random_csv)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    al_pc = args.al_per_class_csv or args.al_csv.with_name(f"{args.al_csv.stem}_per_class{args.al_csv.suffix}")
    rn_pc = args.random_per_class_csv or args.random_csv.with_name(f"{args.random_csv.stem}_per_class{args.random_csv.suffix}")

    generated: list[Path] = []
    if al_rows and rn_rows:
        p1 = args.out_dir / "benchmark_al_vs_random_curves.png"
        plot_al_vs_random_curves(al_rows, rn_rows, p1, predictor_label=args.predictor_label)
        generated.append(p1)

    if al_pc.is_file() and rn_pc.is_file():
        p2 = args.out_dir / "benchmark_per_class_delta.png"
        plot_per_class_delta(al_pc, rn_pc, p2)
        generated.append(p2)

    if al_rows:
        p3 = args.out_dir / "benchmark_predictor_diagnostics.png"
        plot_predictor_diagnostics(al_rows, p3, predictor_label=args.predictor_label)
        if p3.is_file():
            generated.append(p3)

    p4 = args.out_dir / "benchmark_training_convergence.png"
    plot_training_convergence(args.al_train_dir, args.random_train_dir, p4)
    if p4.is_file():
        generated.append(p4)

    print(f"[plots] Generated {len(generated)} benchmark plot(s) in {args.out_dir.resolve()}:")
    for p in generated:
        print(f"  - {p.resolve()}")


if __name__ == "__main__":
    main()

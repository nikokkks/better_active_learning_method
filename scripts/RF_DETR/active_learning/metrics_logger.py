#!/usr/bin/env python3
"""Shared correlation metrics and iterative CSV performance logger for Active Learning runs."""

from __future__ import annotations

import csv
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

EPS = 1e-8
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DEFAULT_METRICS_CSV = Path("performances_rf_detr.csv")

PERFORMANCE_CSV_COLUMNS: list[str] = [
    # Run identification & dataset sizes
    "run_id",
    "timestamp_utc",
    "al_round",
    "n_labeled_images",
    "n_train_images",
    "n_val_images",
    "n_test_images",
    "eval_splits",
    "eval_images",
    "eval_instances",
    "eval_classes_present",
    # YOLO object detection metrics (Ultralytics DetMetrics, COCO 10-IoU)
    "mAP50_95",
    "mAP50",
    "mAP75",
    "precision",
    "recall",
    "f1",
    "fitness",
    "ap50_95_min_class",
    "ap50_95_max_class",
    "ap50_95_std_class",
    "worst_class",
    "best_class",
    # Per-image detection metrics at conf >= 0.25, IoU >= 0.50
    "img_precision_at_025",
    "img_recall_at_025",
    "img_f1_at_025",
    "tp_at_025",
    "fp_at_025",
    "fn_at_025",
    # Per-image YOLO losses (v8DetectionLoss)
    "loss_total_mean",
    "loss_total_std",
    "loss_total_median",
    "loss_total_p90",
    "loss_box_mean",
    "loss_cls_mean",
    "loss_dfl_mean",
    # Spearman rho correlations computed directly during inference
    "spearman_loss_vs_img_error",
    "spearman_best_feat_rho",
    "spearman_best_feat_name",
    "spearman_cls_bce_ent",
    "spearman_dfl_ent",
    "spearman_tta_loc",
    "spearman_novelty_1nn",
    "spearman_badge_bce",
    # Loss Predictor evaluation metrics (populated automatically by train_loss_predictor.py)
    "predictor_test_spearman_total",
    "predictor_test_spearman_box",
    "predictor_test_spearman_cls",
    "predictor_test_spearman_dfl",
    "predictor_test_pearson_total",
    "predictor_test_kendall_total",
    "predictor_test_ndcg20",
    "predictor_test_top10_lift",
    "predictor_test_top10_oracle_ratio",
    "predictor_test_top20_oracle_ratio",
    # Top-N worst predicted images quality (mean true loss, selection precision@K, hit-rate in true top-10%, oracle ratio, detector P/F1)
    "predictor_test_top50_mean_loss",
    "predictor_test_top100_mean_loss",
    "predictor_test_top200_mean_loss",
    "predictor_test_top500_mean_loss",
    "predictor_test_top50_precision",
    "predictor_test_top100_precision",
    "predictor_test_top200_precision",
    "predictor_test_top500_precision",
    "predictor_test_top50_in_top10pct",
    "predictor_test_top100_in_top10pct",
    "predictor_test_top200_in_top10pct",
    "predictor_test_top500_in_top10pct",
    "predictor_test_top50_oracle_ratio",
    "predictor_test_top100_oracle_ratio",
    "predictor_test_top200_oracle_ratio",
    "predictor_test_top500_oracle_ratio",
    "predictor_test_top100_det_precision",
    "predictor_test_top200_det_precision",
    "predictor_test_top500_det_precision",
    "predictor_test_top100_det_f1",
    "predictor_test_top200_det_f1",
    "predictor_test_top500_det_f1",
    "predictor_oof_spearman_total",
    "predictor_oof_spearman_box",
    "predictor_oof_spearman_cls",
    "predictor_oof_spearman_dfl",
    "predictor_oof_spearman_yolo_val",
    "predictor_oof_ndcg20_yolo_val",
    # Provenance
    "weights",
    "imgsz",
    "use_tta",
    "out_npz",
]

PER_CLASS_CSV_COLUMNS: list[str] = [
    "run_id",
    "timestamp_utc",
    "al_round",
    "n_labeled_images",
    "eval_splits",
    "class_name",
    "images",
    "instances",
    "precision",
    "recall",
    "f1",
    "mAP50",
    "mAP75",
    "mAP50_95",
]


# ---------------------------------------------------------------------------
# Pure-NumPy rank & correlation metrics (zero scipy dependency)
# ---------------------------------------------------------------------------


def average_ranks(x: np.ndarray) -> np.ndarray:
    """Compute 1-based average ranks with proper tie handling."""
    arr = np.asarray(x, dtype=np.float64)
    n = arr.size
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    sorted_x = arr[order]

    i = 0
    while i < n:
        j = i
        while j + 1 < n and sorted_x[j + 1] == sorted_x[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    return ranks


def spearmanr_numpy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Exact Spearman rank correlation coefficient rho (handles ties & NaNs)."""
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    valid = np.isfinite(yt) & np.isfinite(yp)
    yt, yp = yt[valid], yp[valid]
    if yt.size < 3:
        return float("nan")
    if np.std(yt) < EPS or np.std(yp) < EPS:
        return 0.0

    rt = average_ranks(yt)
    rp = average_ranks(yp)
    rt -= rt.mean()
    rp -= rp.mean()
    denom = math.sqrt(float(np.sum(rt * rt) * np.sum(rp * rp)))
    if denom < EPS:
        return 0.0
    return float(np.sum(rt * rp) / denom)


def pearsonr_numpy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Exact Pearson linear correlation coefficient r (handles NaNs)."""
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    valid = np.isfinite(yt) & np.isfinite(yp)
    yt, yp = yt[valid], yp[valid]
    if yt.size < 3:
        return float("nan")
    yt = yt - yt.mean()
    yp = yp - yp.mean()
    denom = math.sqrt(float(np.sum(yt * yt) * np.sum(yp * yp)))
    if denom < EPS:
        return 0.0
    return float(np.sum(yt * yp) / denom)


def kendalltau_b_numpy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Exact Kendall's tau-b in O(N log N) using a Fenwick tree (handles ties & NaNs)."""
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    valid = np.isfinite(yt) & np.isfinite(yp)
    yt, yp = yt[valid], yp[valid]
    n = int(yt.size)
    if n < 3:
        return float("nan")

    # Sort lexicographically by (yt, yp)
    order = np.lexsort((yp, yt))
    xs = yt[order]
    ys = yp[order]

    # Coordinate-compress ys to 1..m
    _, y_inv, y_counts = np.unique(ys, return_inverse=True, return_counts=True)
    y_comp = (y_inv + 1).astype(np.int64)
    m = int(y_counts.size)

    _, x_counts = np.unique(xs, return_counts=True)
    total_pairs = n * (n - 1) // 2
    tie_x = int(np.sum(x_counts * (x_counts - 1) // 2))
    tie_y = int(np.sum(y_counts * (y_counts - 1) // 2))

    # Count joint ties (same x and same y) and discordant pairs via Fenwick tree
    bit = [0] * (m + 1)

    def _add(idx: int, delta: int) -> None:
        while idx <= m:
            bit[idx] += delta
            idx += idx & -idx

    def _query(idx: int) -> int:
        s = 0
        while idx > 0:
            s += bit[idx]
            idx -= idx & -idx
        return s

    tie_xy = 0
    concordant = 0
    discordant = 0
    inserted = 0

    i = 0
    while i < n:
        j = i + 1
        while j < n and xs[j] == xs[i]:
            j += 1

        # Count joint ties within this x-block
        k = i
        while k < j:
            k2 = k + 1
            while k2 < j and y_comp[k2] == y_comp[k]:
                k2 += 1
            cnt = k2 - k
            tie_xy += cnt * (cnt - 1) // 2
            k = k2

        # Query against all strictly smaller x already in BIT
        for idx_in_block in range(i, j):
            yc = int(y_comp[idx_in_block])
            less_y = _query(yc - 1)
            leq_y = _query(yc)
            concordant += less_y
            discordant += inserted - leq_y

        # Insert entire x-block into BIT
        for idx_in_block in range(i, j):
            _add(int(y_comp[idx_in_block]), 1)
        inserted += j - i
        i = j

    denom_x = total_pairs - tie_x
    denom_y = total_pairs - tie_y
    if denom_x <= 0 or denom_y <= 0:
        return 0.0
    return float((concordant - discordant) / math.sqrt(float(denom_x) * float(denom_y)))


def top_k_capture_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    frac: float = 0.10,
) -> dict[str, float]:
    """Compute Active Learning Top-K% lift vs random and capture ratio vs Oracle."""
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    valid = np.isfinite(yt) & np.isfinite(yp)
    yt, yp = yt[valid], yp[valid]
    n = yt.size
    if n == 0:
        return {
            "top_mean_pred": float("nan"),
            "top_mean_oracle": float("nan"),
            "mean_baseline": float("nan"),
            "lift_vs_random": float("nan"),
            "oracle_capture_ratio": float("nan"),
        }

    k = max(1, int(round(frac * n)))
    desc_pred = yt[np.argsort(-yp)]
    desc_true = np.sort(yt)[::-1]
    mean_base = float(np.mean(yt))
    top_pred = float(np.mean(desc_pred[:k]))
    top_oracle = float(np.mean(desc_true[:k]))
    return {
        "top_mean_pred": top_pred,
        "top_mean_oracle": top_oracle,
        "mean_baseline": mean_base,
        "lift_vs_random": float(top_pred / max(mean_base, EPS)),
        "oracle_capture_ratio": float(top_pred / max(top_oracle, EPS)),
    }


def top_n_capture_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    k: int,
    img_precision: np.ndarray | None = None,
    img_f1: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute exact Top-N selection quality metrics for Active Learning.

    Returns:
      - mean_loss:        mean true loss of the top-N images predicted worst
      - oracle_mean_loss: mean true loss of the actual top-N worst images
      - oracle_ratio:     mean_loss / oracle_mean_loss
      - lift_vs_random:   mean_loss / mean(y_true)
      - precision_at_k:   fraction of predicted top-N that belong to the true top-N worst
      - in_true_top10pct: fraction of predicted top-N that fall inside the true worst 10%
      - det_precision:    mean per-image detector precision@0.25 on the selected top-N (if available)
      - det_f1:           mean per-image detector F1@0.25 on the selected top-N (if available)
    """
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    valid = np.isfinite(yt) & np.isfinite(yp)
    n = int(np.sum(valid))
    if n == 0 or k <= 0:
        return {
            "k": 0,
            "mean_loss": float("nan"),
            "oracle_mean_loss": float("nan"),
            "oracle_ratio": float("nan"),
            "lift_vs_random": float("nan"),
            "precision_at_k": float("nan"),
            "in_true_top10pct": float("nan"),
            "det_precision": float("nan"),
            "det_f1": float("nan"),
        }

    yt_v = yt[valid]
    yp_v = yp[valid]
    k_eff = min(int(k), n)
    ord_pred = np.argsort(-yp_v, kind="mergesort")
    sel_idx = ord_pred[:k_eff]
    desc_true = np.sort(yt_v)[::-1]

    mean_base = float(np.mean(yt_v))
    mean_loss = float(np.mean(yt_v[sel_idx]))
    oracle_mean = float(np.mean(desc_true[:k_eff]))
    thr_topk = float(desc_true[k_eff - 1])
    thr_top10pct = float(np.quantile(yt_v, 0.90))

    precision_at_k = float(np.mean(yt_v[sel_idx] >= thr_topk))
    in_true_top10pct = float(np.mean(yt_v[sel_idx] >= thr_top10pct))

    det_p = float("nan")
    if img_precision is not None and len(img_precision) == len(yt):
        p_sel = np.asarray(img_precision, dtype=np.float64).ravel()[valid][sel_idx]
        p_fin = p_sel[np.isfinite(p_sel)]
        if p_fin.size > 0:
            det_p = float(np.mean(p_fin))

    det_f1 = float("nan")
    if img_f1 is not None and len(img_f1) == len(yt):
        f_sel = np.asarray(img_f1, dtype=np.float64).ravel()[valid][sel_idx]
        f_fin = f_sel[np.isfinite(f_sel)]
        if f_fin.size > 0:
            det_f1 = float(np.mean(f_fin))

    return {
        "k": k_eff,
        "mean_loss": mean_loss,
        "oracle_mean_loss": oracle_mean,
        "oracle_ratio": float(mean_loss / max(oracle_mean, EPS)),
        "lift_vs_random": float(mean_loss / max(mean_base, EPS)),
        "precision_at_k": precision_at_k,
        "in_true_top10pct": in_true_top10pct,
        "det_precision": det_p,
        "det_f1": det_f1,
    }


# ---------------------------------------------------------------------------
# Dataset metadata helpers
# ---------------------------------------------------------------------------


def count_dataset_splits(data_dir: Path) -> dict[str, int]:
    """Count images currently present in train, val, and test splits under data_dir."""
    counts: dict[str, int] = {}
    for split in ("train", "val", "test"):
        img_dir = data_dir / split / "images"
        if img_dir.is_dir():
            counts[split] = sum(
                1 for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
            )
        else:
            counts[split] = 0
    counts["labeled"] = counts["train"] + counts["val"]
    return counts


def get_al_round(data_dir: Path) -> int:
    """Return current Active Learning round number from data/dispatch_history.json (0 = initial split)."""
    history_path = data_dir / "dispatch_history.json"
    if not history_path.is_file():
        return 0
    try:
        data = json.loads(history_path.read_text(encoding="utf-8"))
        rounds = data.get("rounds", [])
        return int(len(rounds)) if isinstance(rounds, list) else 0
    except Exception:
        return 0


# ---------------------------------------------------------------------------
# Iterative CSV serialization
# ---------------------------------------------------------------------------


def _format_csv_value(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    if isinstance(val, (float, np.floating)):
        fval = float(val)
        if not math.isfinite(fval):
            return ""
        return f"{fval:.6f}"
    return str(val)


def _read_existing_csv(csv_path: Path) -> tuple[list[str], list[dict[str, str]]]:
    if not csv_path.is_file():
        return [], []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        rows = [dict(r) for r in reader]
    return fieldnames, rows


def _merged_fieldnames(existing: list[str], canonical: list[str], extra_keys: list[str]) -> list[str]:
    seen: set[str] = set()
    merged: list[str] = []
    for k in canonical + existing + extra_keys:
        if k and k not in seen:
            seen.add(k)
            merged.append(k)
    return merged


def _next_run_id(rows: list[dict[str, str]]) -> int:
    max_id = 0
    for r in rows:
        raw = str(r.get("run_id", "")).strip()
        if raw.isdigit():
            max_id = max(max_id, int(raw))
    return max_id + 1


def _write_csv(csv_path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in fieldnames})


def append_performance_row(csv_path: Path, row_data: dict[str, Any]) -> int:
    """Append a new performance run row to csv_path with auto-incremented run_id."""
    existing_fields, rows = _read_existing_csv(csv_path)
    run_id = _next_run_id(rows)

    formatted = {k: _format_csv_value(v) for k, v in row_data.items()}
    formatted["run_id"] = str(run_id)
    if not formatted.get("timestamp_utc"):
        formatted["timestamp_utc"] = datetime.now(timezone.utc).isoformat()

    fieldnames = _merged_fieldnames(existing_fields, PERFORMANCE_CSV_COLUMNS, list(formatted.keys()))
    rows.append(formatted)
    _write_csv(csv_path, fieldnames, rows)
    return run_id


def update_or_append_predictor_metrics(
    csv_path: Path,
    test_npz_resolved: str | None,
    predictor_metrics: dict[str, Any],
    fallback_row_meta: dict[str, Any] | None = None,
) -> tuple[int, str]:
    """Attach Loss Predictor metrics to the latest matching test run row, or append a new row.

    Behavior:
      - Searches `csv_path` from the bottom for a row whose `out_npz` matches `test_npz_resolved`.
      - If found and its `predictor_test_spearman_total` & `predictor_oof_spearman_total` are empty,
        updates that row in-place so inference metrics + loss predictor Spearman sit on one clean row.
      - If found and already populated (e.g., a second predictor training run on the same .npz),
        appends a new row cloning the YOLO detection/loss columns with a new `run_id`.
      - If not found, appends a new row using `fallback_row_meta` + `predictor_metrics`.
    """
    existing_fields, rows = _read_existing_csv(csv_path)
    formatted_pred = {k: _format_csv_value(v) for k, v in predictor_metrics.items()}

    match_idx: int | None = None
    if test_npz_resolved:
        target_norm = str(Path(test_npz_resolved).resolve())
        for idx in range(len(rows) - 1, -1, -1):
            row_npz = rows[idx].get("out_npz", "").strip()
            if row_npz and str(Path(row_npz).resolve()) == target_norm:
                match_idx = idx
                break

    # In 4-split frozen-test mode, inference logs frozen test_eval.npz while the loss predictor
    # scores the separate pool.npz; attach predictor metrics cleanly to the latest pending row.
    if match_idx is None and rows:
        last_row = rows[-1]
        last_has_pred = bool(
            last_row.get("predictor_test_spearman_total", "").strip()
            or last_row.get("predictor_oof_spearman_total", "").strip()
        )
        if not last_has_pred:
            match_idx = len(rows) - 1

    if match_idx is not None:
        target_row = rows[match_idx]
        already_has_pred = bool(
            target_row.get("predictor_test_spearman_total", "").strip()
            or target_row.get("predictor_oof_spearman_total", "").strip()
        )
        if not already_has_pred:
            target_row.update(formatted_pred)
            fieldnames = _merged_fieldnames(
                existing_fields, PERFORMANCE_CSV_COLUMNS, list(target_row.keys())
            )
            _write_csv(csv_path, fieldnames, rows)
            run_id = int(target_row["run_id"]) if target_row.get("run_id", "").isdigit() else match_idx + 1
            return run_id, "updated"

        # Clone detection/loss fields into a new row so previous predictor run is preserved
        new_row = dict(target_row)
        run_id = _next_run_id(rows)
        new_row["run_id"] = str(run_id)
        new_row["timestamp_utc"] = datetime.now(timezone.utc).isoformat()
        new_row.update(formatted_pred)
        fieldnames = _merged_fieldnames(existing_fields, PERFORMANCE_CSV_COLUMNS, list(new_row.keys()))
        rows.append(new_row)
        _write_csv(csv_path, fieldnames, rows)
        return run_id, "appended"

    # No matching inference row in CSV yet -> append fresh row (merging fallback metadata if any)
    new_row_raw: dict[str, Any] = {}
    if fallback_row_meta:
        new_row_raw.update(fallback_row_meta)
    new_row_raw.update(predictor_metrics)
    if test_npz_resolved and not new_row_raw.get("out_npz"):
        new_row_raw["out_npz"] = str(Path(test_npz_resolved).resolve())
    run_id = append_performance_row(csv_path, new_row_raw)
    return run_id, "appended"


def per_class_csv_path_for(metrics_csv: Path) -> Path:
    """Derive companion per-class CSV path alongside the main metrics CSV."""
    return metrics_csv.with_name(f"{metrics_csv.stem}_per_class{metrics_csv.suffix}")


def append_per_class_rows(
    metrics_csv: Path,
    run_id: int,
    timestamp_utc: str,
    al_round: int,
    n_labeled_images: int,
    eval_splits: str,
    per_class_summary: list[dict[str, Any]],
) -> Path:
    """Append per-class detection metrics for `run_id` into `<stem>_per_class.csv`."""
    out_path = per_class_csv_path_for(metrics_csv)
    existing_fields, rows = _read_existing_csv(out_path)

    for entry in per_class_summary:
        rows.append(
            {
                "run_id": str(run_id),
                "timestamp_utc": timestamp_utc,
                "al_round": str(al_round),
                "n_labeled_images": str(n_labeled_images),
                "eval_splits": eval_splits,
                "class_name": str(entry.get("Class", "")),
                "images": _format_csv_value(entry.get("Images")),
                "instances": _format_csv_value(entry.get("Instances")),
                "precision": _format_csv_value(entry.get("Box-P")),
                "recall": _format_csv_value(entry.get("Box-R")),
                "f1": _format_csv_value(entry.get("Box-F1")),
                "mAP50": _format_csv_value(entry.get("mAP50")),
                "mAP75": _format_csv_value(entry.get("mAP75")),
                "mAP50_95": _format_csv_value(entry.get("mAP50-95")),
            }
        )

    fieldnames = _merged_fieldnames(existing_fields, PER_CLASS_CSV_COLUMNS, [])
    _write_csv(out_path, fieldnames, rows)
    return out_path

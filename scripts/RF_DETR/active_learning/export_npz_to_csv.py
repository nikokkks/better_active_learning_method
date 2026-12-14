#!/usr/bin/env python3
"""Export RF-DETR Active Learning .npz files to ready-to-train CSVs (features + y_loss_total).

Default mode (`--mode predictor`):
  Exports ONLY the exact 263 features fed into the TabPFN v3.5 loss predictor
  (171 raw RF-DETR features + 72 Ultra-V2 engineered features fit on train+val
  + 20 class_max_conf) plus the single target label column `y_loss_total`.
  No metadata or auxiliary label columns are included.

Optional raw mode (`--mode raw`):
  Exports raw `X_tabular` + `class_max_conf` + metadata/losses per .npz file.

Usage:
    python scripts/RF_DETR/active_learning/export_npz_to_csv.py --data-dir data_bench_al_tabpfn_4add
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any

import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))


def _fmt(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, (np.floating, float)):
        v = float(val)
        return "" if not np.isfinite(v) else f"{v:.6g}"
    if isinstance(val, (np.integer, int)):
        return str(int(val))
    return str(val)


def _write_matrix_csv(X: np.ndarray, y: np.ndarray, feat_names: list[str], out_csv: Path, target_col: str = "y_loss_total") -> Path:
    n, d = X.shape
    header = list(feat_names) + [target_col]
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for i in range(n):
            row = [_fmt(v) for v in X[i]]
            row.append(_fmt(y[i]))
            writer.writerow(row)
    size_mb = out_csv.stat().st_size / (1024 * 1024)
    print(f"[export] -> {out_csv} | rows={n} | features={d} + 1 label ({target_col}) = {len(header)} cols | {size_mb:.2f} MB")
    return out_csv


def export_predictor_csvs(
    trainval_npz: Path,
    pool_npz: Path | None = None,
    test_eval_npz: Path | None = None,
    feature_set: str = "ultra",
) -> list[Path]:
    """Export exact loss-predictor feature matrices + y_loss_total label to CSV."""
    from shift_proof_models import build_stateless_features
    from train_loss_predictor_tabpfn import (
        _align_feature_columns,
        _build_features_for_split,
        _reindex_extra_dataset,
        load_al_npz,
    )

    tv_raw = load_al_npz(trainval_npz)
    te_raw = load_al_npz(pool_npz) if (pool_npz is not None and pool_npz.is_file()) else None
    tv, te = _align_feature_columns(tv_raw, te_raw)

    extra = (
        _reindex_extra_dataset(tv["feature_names"], load_al_npz(test_eval_npz))
        if (test_eval_npz is not None and test_eval_npz.is_file())
        else None
    )

    stateless_tv = build_stateless_features(tv) if feature_set in ("ultra", "mono42") else None
    stateless_te = build_stateless_features(te) if (te is not None and feature_set in ("ultra", "mono42")) else None
    stateless_ex = build_stateless_features(extra) if (extra is not None and feature_set in ("ultra", "mono42")) else None

    all_idx = np.arange(tv["X_tabular"].shape[0], dtype=np.int64)
    dummy_va = np.array([0], dtype=np.int64)

    X_tv, _, X_te, feat_names = _build_features_for_split(
        tv=tv,
        te=te,
        tr_idx=all_idx,
        va_idx=dummy_va,
        feature_set=feature_set,
        add_split_feature=False,
        stateless_tv=stateless_tv,
        stateless_te=stateless_te,
    )

    written: list[Path] = []
    written.append(_write_matrix_csv(X_tv, tv["y_mat"][:, 0], feat_names, trainval_npz.with_suffix(".csv")))

    if te is not None and X_te is not None and pool_npz is not None:
        written.append(_write_matrix_csv(X_te, te["y_mat"][:, 0], feat_names, pool_npz.with_suffix(".csv")))

    if extra is not None and test_eval_npz is not None:
        _, _, X_ex, _ = _build_features_for_split(
            tv=tv,
            te=extra,
            tr_idx=all_idx,
            va_idx=dummy_va,
            feature_set=feature_set,
            add_split_feature=False,
            stateless_tv=stateless_tv,
            stateless_te=stateless_ex,
        )
        if X_ex is not None:
            written.append(_write_matrix_csv(X_ex, extra["y_mat"][:, 0], feat_names, test_eval_npz.with_suffix(".csv")))

    return written


def export_raw_features_csv(npz_path: Path, out_csv: Path | None = None) -> Path:
    """Export only raw X_tabular + class_max_conf + y_loss_total from a single .npz."""
    d = np.load(npz_path, allow_pickle=True)
    X_tab = d["X_tabular"]
    feat_names = [str(x) for x in d["feature_names"].tolist()]
    if "class_max_conf" in d and d["class_max_conf"].shape[1] > 0:
        cls_c = d["class_max_conf"]
        X = np.concatenate([X_tab, cls_c], axis=1)
        feat_names = feat_names + [f"cls_max_conf_{i}" for i in range(cls_c.shape[1])]
    else:
        X = X_tab
    y = d["y_loss_total"] if "y_loss_total" in d else np.full((X.shape[0],), np.nan, dtype=np.float32)
    return _write_matrix_csv(X, y, feat_names, out_csv or npz_path.with_suffix(".csv"))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert RF-DETR AL .npz files to CSV containing ONLY loss-predictor features + y_loss_total."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Directory containing al_features_rf_detr_{trainval,pool,test_eval}.npz",
    )
    parser.add_argument("--trainval-npz", type=Path, default=None, help="Explicit train+val .npz path")
    parser.add_argument("--pool-npz", type=Path, default=None, help="Explicit pool .npz path")
    parser.add_argument("--test-eval-npz", type=Path, default=None, help="Explicit frozen test .npz path")
    parser.add_argument(
        "--feature-set",
        type=str,
        default="ultra",
        choices=["ultra", "raw", "raw_only", "mono42"],
        help="Loss-predictor feature set to export (default: ultra = 263 features)",
    )
    parser.add_argument(
        "--raw-single-npz",
        type=Path,
        default=None,
        help="Export a single .npz with raw X_tabular + class_max_conf + y_loss_total only",
    )
    args = parser.parse_args()

    if args.raw_single_npz is not None:
        export_raw_features_csv(args.raw_single_npz)
        return

    tv_p = args.trainval_npz or (args.data_dir / "al_features_rf_detr_trainval.npz" if args.data_dir else None)
    pl_p = args.pool_npz or (args.data_dir / "al_features_rf_detr_pool.npz" if args.data_dir else None)
    te_p = args.test_eval_npz or (args.data_dir / "al_features_rf_detr_test_eval.npz" if args.data_dir else None)

    if tv_p is None or not tv_p.is_file():
        raise SystemExit("trainval .npz not found. Pass --data-dir or --trainval-npz.")

    export_predictor_csvs(
        trainval_npz=tv_p,
        pool_npz=pl_p if (pl_p is not None and pl_p.is_file()) else None,
        test_eval_npz=te_p if (te_p is not None and te_p.is_file()) else None,
        feature_set=args.feature_set,
    )


if __name__ == "__main__":
    main()

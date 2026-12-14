#!/usr/bin/env python3
"""TabPFN 3.5 Loss Predictor (local `tabpfn` library) + Direct Comparison vs train_loss_predictor.py.

Uses the local `tabpfn` package by default (`--backend local`, `ModelVersion.V3_5`, optional `--backend client`),
fits TabPFN 3.5 on 100% of extracted `train + val` data, predicts on ALL available data (`train`, `val`,
`test`/`pool`, optional `--extra-eval-npz`, and combined `all_data`), optionally computes leak-free
K-Fold Out-Of-Fold (OOF) predictions on `train + val` for an honest comparison against
`train_loss_predictor.py`, and generates:
  1. Individual Moving Average + Active Learning Gain Curve plots matching `train_loss_predictor.py`:
     - `moving_average_sorted_trainval_fullfit.png` (full-fit on train+val)
     - `moving_average_sorted_train_fullfit.png` & `moving_average_sorted_val_fullfit.png`
     - `moving_average_sorted_oof.png` & `moving_average_sorted_yolo_val.png` (when `--oof-folds >= 2`)
     - `moving_average_sorted_test.png` (full-fit on test/pool)
     - `moving_average_sorted_all_data.png` (full-fit across train + val + test/pool combined)
     - `tabpfn_fits_overview.png` (multi-fit overview + predicted-vs-true calibration with q10-q90 band)
  2. Direct overlay comparison plots against an existing `train_loss_predictor.py` run (`--compare-dir`):
     - `comparison_moving_average_test.png` (Shift-Proof DL vs TabPFN 3.5 Full-Fit vs K-Fold vs Oracle)
     - `comparison_moving_average_trainval_fits.png` (DL OOF vs TabPFN OOF vs TabPFN Full-Fit on train+val & val)
     - `comparison_metrics_and_agreement.png` (Bar chart of AL metrics + DL vs TabPFN rank agreement & Top-K overlap)
     - `comparison_summary.json` & `comparison_summary.csv`

Usage:
    # Fit TabPFN 3.5 on all train+val, predict on all splits, and compare to DL predictor
    python scripts/RF_DETR/active_learning/train_loss_predictor_tabpfn.py \
        --trainval-npz data_bench_al/al_features_rf_detr_trainval.npz \
        --test-npz data_bench_al/al_features_rf_detr_pool.npz \
        --out-dir runs/rf_detr/compare_dl_vs_tabpfn/tabpfn_v3_5 \
        --compare-dir runs/rf_detr/compare_dl_vs_tabpfn/dl_shift_proof \
        --compare-out-dir runs/rf_detr/compare_dl_vs_tabpfn/comparison

    # Re-generate comparison plots only (no retraining)
    python scripts/RF_DETR/active_learning/train_loss_predictor_tabpfn.py \
        --compare-only \
        --out-dir runs/rf_detr/compare_dl_vs_tabpfn/tabpfn_v3_5 \
        --compare-dir runs/rf_detr/compare_dl_vs_tabpfn/dl_shift_proof \
        --compare-out-dir runs/rf_detr/compare_dl_vs_tabpfn/comparison
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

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
        build_stateless_features,
        build_ultra_features_per_fold,
    )
    from scripts.RF_DETR.active_learning.train_loss_predictor import (
        load_al_npz,
        make_stratified_folds,
        moving_average_and_std,
        ndcg_at_frac,
        plot_moving_average_sorted,
        spearmanr_score,
        standardize_targets_intra_split,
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
        build_stateless_features,
        build_ultra_features_per_fold,
    )
    from train_loss_predictor import (
        load_al_npz,
        make_stratified_folds,
        moving_average_and_std,
        ndcg_at_frac,
        plot_moving_average_sorted,
        spearmanr_score,
        standardize_targets_intra_split,
    )

EPS = 1e-8
# Gaussian scale connecting 80% central interval (q90 - q10) to 1 sigma: 2 * Phi^{-1}(0.90)
Q90_Q10_TO_STD = 2.5631031311


# ---------------------------------------------------------------------------
# Feature matrix construction & alignment
# ---------------------------------------------------------------------------


def _sanitize_matrix(X: np.ndarray) -> np.ndarray:
    """Replace +/-inf with NaN (TabPFN handles NaN natively, rejects inf) and cast to float32."""
    out = np.asarray(X, dtype=np.float32).copy()
    out[~np.isfinite(out)] = np.nan
    return out


def _align_feature_columns(
    tv: dict[str, Any],
    te: dict[str, Any] | None,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Ensure trainval and test share identical feature_names order (intersection if mismatched)."""
    if te is None:
        return tv, None
    tv_names = list(tv["feature_names"])
    te_names = list(te["feature_names"])
    if tv_names == te_names:
        return tv, te

    te_map = {name: i for i, name in enumerate(te_names)}
    shared = [name for name in tv_names if name in te_map]
    if not shared:
        raise ValueError("No overlapping feature_names between trainval .npz and test .npz!")

    tv_map = {name: i for i, name in enumerate(tv_names)}
    tv_idx = [tv_map[name] for name in shared]
    te_idx = [te_map[name] for name in shared]
    print(
        f"[align] Feature count mismatch (trainval={len(tv_names)} vs test={len(te_names)}) "
        f"-> aligned to {len(shared)} shared features."
    )
    tv_aligned = dict(tv)
    tv_aligned["X_tabular"] = tv["X_tabular"][:, tv_idx]
    tv_aligned["feature_names"] = shared

    te_aligned = dict(te)
    te_aligned["X_tabular"] = te["X_tabular"][:, te_idx]
    te_aligned["feature_names"] = shared
    return tv_aligned, te_aligned


def _reindex_extra_dataset(
    ref_feature_names: list[str],
    extra: dict[str, Any],
) -> dict[str, Any]:
    """Reindex an extra evaluation dataset onto ref_feature_names (missing columns -> NaN for TabPFN)."""
    ex_names = list(extra["feature_names"])
    if ex_names == ref_feature_names:
        return extra
    ex_map = {name: i for i, name in enumerate(ex_names)}
    n = extra["X_tabular"].shape[0]
    X_new = np.full((n, len(ref_feature_names)), np.nan, dtype=np.float32)
    matched = 0
    for j, name in enumerate(ref_feature_names):
        if name in ex_map:
            X_new[:, j] = extra["X_tabular"][:, ex_map[name]]
            matched += 1
    print(
        f"[align] Extra eval dataset has {len(ex_names)} features -> mapped {matched}/{len(ref_feature_names)} "
        f"columns ({len(ref_feature_names) - matched} missing set to NaN for TabPFN native handling)."
    )
    out = dict(extra)
    out["X_tabular"] = X_new
    out["feature_names"] = list(ref_feature_names)
    return out


def _build_features_for_split(
    tv: dict[str, Any],
    te: dict[str, Any] | None,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    feature_set: str,
    add_split_feature: bool,
    stateless_tv: dict[str, tuple[np.ndarray, list[str]]] | None = None,
    stateless_te: dict[str, tuple[np.ndarray, list[str]]] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, list[str]]:
    """Build TabPFN input matrices strictly fit on tr_idx (zero leakage)."""
    if feature_set in ("ultra", "mono42"):
        assert stateless_tv is not None
        X_tr_u, X_va_u, X_te_u, u_names = build_ultra_features_per_fold(
            tv, te, tr_idx, va_idx, stateless_tv, stateless_te
        )
        if feature_set == "mono42":
            mono_idx = [u_names.index(f) for f in MONOTONIC_RISK_FEATURES if f in u_names]
            if len(mono_idx) < 3:
                mono_idx = list(range(X_tr_u.shape[1]))
            X_tr = X_tr_u[:, mono_idx]
            X_va = X_va_u[:, mono_idx]
            X_te = X_te_u[:, mono_idx] if X_te_u is not None else None
            names = [u_names[i] for i in mono_idx]
        else:
            # Ultra-V2 + class_max_conf (full tabular context seen by DL predictor)
            cls_names = [f"cls_max_conf_{c}" for c in range(tv["class_max_conf"].shape[1])]
            X_tr = np.concatenate([X_tr_u, tv["class_max_conf"][tr_idx]], axis=1)
            X_va = np.concatenate([X_va_u, tv["class_max_conf"][va_idx]], axis=1)
            X_te = (
                np.concatenate([X_te_u, te["class_max_conf"]], axis=1)
                if (X_te_u is not None and te is not None)
                else None
            )
            names = u_names + cls_names
    elif feature_set == "raw":
        cls_names = [f"cls_max_conf_{c}" for c in range(tv["class_max_conf"].shape[1])]
        X_tr = np.concatenate([tv["X_tabular"][tr_idx], tv["class_max_conf"][tr_idx]], axis=1)
        X_va = np.concatenate([tv["X_tabular"][va_idx], tv["class_max_conf"][va_idx]], axis=1)
        X_te = (
            np.concatenate([te["X_tabular"], te["class_max_conf"]], axis=1)
            if te is not None
            else None
        )
        names = list(tv["feature_names"]) + cls_names
    elif feature_set == "raw_only":
        X_tr = tv["X_tabular"][tr_idx].copy()
        X_va = tv["X_tabular"][va_idx].copy()
        X_te = te["X_tabular"].copy() if te is not None else None
        names = list(tv["feature_names"])
    else:
        raise ValueError(f"Unsupported feature_set: {feature_set}")

    if add_split_feature:
        # 0 = RF-DETR train (seen by detector), 1 = unseen by detector (val / pool / test)
        s_tr = (tv["split_ids"][tr_idx] != 0).astype(np.float32)[:, None]
        s_va = (tv["split_ids"][va_idx] != 0).astype(np.float32)[:, None]
        X_tr = np.concatenate([X_tr, s_tr], axis=1)
        X_va = np.concatenate([X_va, s_va], axis=1)
        if X_te is not None:
            s_te = np.ones((X_te.shape[0], 1), dtype=np.float32)
            X_te = np.concatenate([X_te, s_te], axis=1)
        names = names + ["is_unseen_split"]

    return (
        _sanitize_matrix(X_tr),
        _sanitize_matrix(X_va),
        _sanitize_matrix(X_te) if X_te is not None else None,
        names,
    )


# ---------------------------------------------------------------------------
# TabPFN 3.5 instantiation, target transforms & chunked prediction
# ---------------------------------------------------------------------------


def _resolve_device(device_str: str) -> str:
    d = (device_str or "").strip().lower()
    if not d or d == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if d.isdigit():
        return f"cuda:{d}" if torch.cuda.is_available() else "cpu"
    return d


def _resolve_backend(backend: str) -> str:
    """Resolve 'local' | 'client' | 'auto' into concrete backend ('local' or 'client')."""
    b = (backend or "local").strip().lower()
    if b == "auto":
        try:
            import tabpfn  # noqa: F401

            return "local"
        except ImportError:
            return "client"
    if b in ("local", "client"):
        return b
    raise ValueError(f"Unsupported --backend '{backend}'. Choices: local, client, auto")


def _init_tabpfn_client(
    access_token: str | None = None,
    interactive_login: bool = False,
) -> None:
    """Initialize tabpfn_client authentication once (token arg / TABPFN_TOKEN / cached / interactive)."""
    import tabpfn_client

    tok = (access_token or os.environ.get("TABPFN_TOKEN") or "").strip()
    if tok:
        tabpfn_client.set_access_token(tok)
        return

    if interactive_login:
        try:
            tabpfn_client.init()
            return
        except RuntimeError:
            print("[auth] Lancement de tabpfn_client.interactive_login()...")
            tabpfn_client.interactive_login()
            tabpfn_client.init()
            return

    tabpfn_client.init()


def _build_tabpfn_regressor(
    backend: str,
    model_version: str,
    model_path: str | None,
    device: str,
    n_estimators: str | int,
    fit_mode: str,
    seed: int,
) -> Any:
    """Instantiate TabPFN 3.5 regressor via `tabpfn_client` (cloud API) or local `tabpfn`."""
    resolved_backend = _resolve_backend(backend)

    if resolved_backend == "client":
        try:
            from tabpfn_client import TabPFNRegressor as ClientTabPFNRegressor
            from tabpfn_client.constants import ModelVersion as ClientModelVersion
        except ImportError as exc:
            raise ImportError(
                "Le package `tabpfn-client` n'est pas installé dans cet environnement Python.\n"
                "Installez-le via :\n"
                "    uv pip install tabpfn-client\n"
                "ou :\n"
                "    pip install tabpfn-client"
            ) from exc

        client_version_map = {
            "v3.5": ClientModelVersion.V3_5,
            "v3.5-fast": ClientModelVersion.V3_5_FAST,
            "v3": ClientModelVersion.V3,
            "v2.5": ClientModelVersion.V2_5,
            "v2.6": ClientModelVersion.V2_6,
            "v4": ClientModelVersion.V4,
        }
        if model_version not in client_version_map:
            raise ValueError(
                f"Unsupported --model-version '{model_version}' for tabpfn-client. "
                f"Choices: {list(client_version_map)}"
            )

        n_est_client: int | None = None
        if isinstance(n_estimators, int):
            n_est_client = n_estimators
        elif isinstance(n_estimators, str) and n_estimators.lower() not in ("auto", "none", ""):
            n_est_client = int(n_estimators)

        client_fit_mode: str | None = (
            fit_mode if fit_mode in ("fit_preprocessors", "fit_with_cache") else None
        )
        kwargs: dict[str, Any] = {
            "n_estimators": n_est_client,
            "fit_mode": client_fit_mode,
            "ignore_pretraining_limits": True,
            "random_state": int(seed),
        }
        if model_path:
            kwargs["model_path"] = model_path
            return ClientTabPFNRegressor(**kwargs)
        return ClientTabPFNRegressor.create_default_for_version(
            client_version_map[model_version], **kwargs
        )

    # Local `tabpfn` backend
    if "SKB_DATA_DIRECTORY" not in os.environ and not os.access(Path.home(), os.W_OK):
        os.environ["SKB_DATA_DIRECTORY"] = "/tmp/skrub_data"
    try:
        from tabpfn import TabPFNRegressor as LocalTabPFNRegressor
        from tabpfn.constants import ModelVersion as LocalModelVersion
    except ImportError as exc:
        raise ImportError(
            "Le package local `tabpfn` n'est pas installé dans cet environnement Python.\n"
            "Utilisez `--backend client` (tabpfn-client) ou installez `tabpfn` via :\n"
            "    uv pip install tabpfn"
        ) from exc

    local_version_map = {
        "v3.5": LocalModelVersion.V3_5,
        "v3.5-fast": LocalModelVersion.V3_5_FAST,
        "v3": LocalModelVersion.V3,
        "v2.5": LocalModelVersion.V2_5,
    }
    if model_version not in local_version_map:
        raise ValueError(
            f"Unsupported --model-version '{model_version}' for local tabpfn. "
            f"Choices: {list(local_version_map)}"
        )

    n_est_val: str | int = n_estimators
    if isinstance(n_estimators, str) and n_estimators.lower() != "auto":
        n_est_val = int(n_estimators)

    kwargs_local: dict[str, Any] = {
        "device": device,
        "n_estimators": n_est_val,
        "fit_mode": fit_mode,
        "memory_saving_mode": "auto",
        "ignore_pretraining_limits": True,
        "random_state": int(seed),
    }
    if model_path:
        kwargs_local["model_path"] = model_path
        return LocalTabPFNRegressor(**kwargs_local)

    return LocalTabPFNRegressor.create_default_for_version(
        local_version_map[model_version], **kwargs_local
    )


def _transform_target(
    y_mat: np.ndarray,
    split_ids: np.ndarray,
    target_transform: str,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Transform training targets [N, 4] before fitting TabPFN."""
    if target_transform == "raw":
        return np.maximum(y_mat, 0.0).astype(np.float32), {"mode": "raw"}
    if target_transform == "log1p":
        return np.log1p(np.maximum(y_mat, 0.0)).astype(np.float32), {"mode": "log1p"}
    if target_transform == "intra_split_z":
        y_z, stats = standardize_targets_intra_split(y_mat, split_ids, ref_stats=None, use_log=False)
        return y_z.astype(np.float32), {"mode": "intra_split_z", "stats": stats}
    raise ValueError(f"Unsupported target_transform: {target_transform}")


def _invert_target_1d(arr: np.ndarray, target_info: dict[str, Any]) -> np.ndarray:
    """Invert 1D predicted values back to original scale where applicable."""
    mode = target_info["mode"]
    if mode == "log1p":
        return np.expm1(np.clip(arr, -20.0, 20.0)).astype(np.float32)
    return arr.astype(np.float32)


def _extract_three_quantiles(qs: Any, n_rows: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Handle quantiles returned as list[np.ndarray] (local tabpfn) or 2D ndarray (tabpfn_client)."""
    if isinstance(qs, (list, tuple)) and len(qs) >= 3:
        return (
            np.asarray(qs[0], dtype=np.float32).ravel(),
            np.asarray(qs[1], dtype=np.float32).ravel(),
            np.asarray(qs[2], dtype=np.float32).ravel(),
        )
    arr = np.asarray(qs, dtype=np.float32)
    if arr.ndim == 2:
        if arr.shape[0] == 3 and arr.shape[1] == n_rows:
            return arr[0].ravel(), arr[1].ravel(), arr[2].ravel()
        if arr.shape[1] == 3 and arr.shape[0] == n_rows:
            return arr[:, 0].ravel(), arr[:, 1].ravel(), arr[:, 2].ravel()
        if arr.shape[0] >= 3:
            return arr[0].ravel(), arr[1].ravel(), arr[2].ravel()
    raise ValueError(f"Unexpected quantiles output shape from TabPFN: {type(qs)} shape={getattr(arr, 'shape', None)}")


def _predict_tabpfn_chunked(
    reg: Any,
    X: np.ndarray,
    batch_size: int = 1024,
    pred_stat: str = "mean",
    target_info: dict[str, Any] | None = None,
) -> dict[str, np.ndarray]:
    """Predict in memory-safe chunks returning point estimate, std proxy, and q10/q50/q90."""
    n = X.shape[0]
    bs = max(1, int(batch_size)) if batch_size and batch_size > 0 else n
    t_info = target_info or {"mode": "raw"}

    means: list[np.ndarray] = []
    medians: list[np.ndarray] = []
    q10s: list[np.ndarray] = []
    q50s: list[np.ndarray] = []
    q90s: list[np.ndarray] = []

    for lo in range(0, n, bs):
        hi = min(n, lo + bs)
        out = reg.predict(X[lo:hi], output_type="main", quantiles=[0.1, 0.5, 0.9])
        m = np.asarray(out["mean"], dtype=np.float32).ravel()
        med = np.asarray(out["median"], dtype=np.float32).ravel()
        q10, q50, q90 = _extract_three_quantiles(out["quantiles"], hi - lo)

        means.append(_invert_target_1d(m, t_info))
        medians.append(_invert_target_1d(med, t_info))
        q10s.append(_invert_target_1d(q10, t_info))
        q50s.append(_invert_target_1d(q50, t_info))
        q90s.append(_invert_target_1d(q90, t_info))

    mean_arr = np.concatenate(means, axis=0)
    med_arr = np.concatenate(medians, axis=0)
    q10_arr = np.concatenate(q10s, axis=0)
    q50_arr = np.concatenate(q50s, axis=0)
    q90_arr = np.concatenate(q90s, axis=0)
    std_arr = np.maximum(0.0, (q90_arr - q10_arr) / Q90_Q10_TO_STD).astype(np.float32)
    point = med_arr if pred_stat == "median" else mean_arr

    return {
        "pred": point.astype(np.float32),
        "mean": mean_arr.astype(np.float32),
        "median": med_arr.astype(np.float32),
        "std": std_arr,
        "q10": q10_arr.astype(np.float32),
        "q50": q50_arr.astype(np.float32),
        "q90": q90_arr.astype(np.float32),
    }


def _fit_and_predict_single_target(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    predict_blocks: dict[str, np.ndarray],
    backend: str,
    model_version: str,
    model_path: str | None,
    device: str,
    n_estimators: str | int,
    fit_mode: str,
    predict_batch_size: int,
    pred_stat: str,
    target_info: dict[str, Any],
    seed: int,
) -> dict[str, dict[str, np.ndarray]]:
    """Fit one TabPFNRegressor and predict all requested blocks, freeing GPU memory after."""
    reg = _build_tabpfn_regressor(
        backend=backend,
        model_version=model_version,
        model_path=model_path,
        device=device,
        n_estimators=n_estimators,
        fit_mode=fit_mode,
        seed=seed,
    )
    reg.fit(X_tr, y_tr)
    results: dict[str, dict[str, np.ndarray]] = {}
    for key, X_q in predict_blocks.items():
        results[key] = _predict_tabpfn_chunked(
            reg=reg,
            X=X_q,
            batch_size=predict_batch_size,
            pred_stat=pred_stat,
            target_info=target_info,
        )
    del reg
    if backend == "local" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    return results


# ---------------------------------------------------------------------------
# Metrics computation helpers
# ---------------------------------------------------------------------------


def compute_prediction_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_true_mat: np.ndarray | None = None,
    y_pred_mat: np.ndarray | None = None,
    img_precision: np.ndarray | None = None,
    img_f1: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute the full suite of Active Learning ranking & upper-tail capture metrics."""
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    valid = np.isfinite(yt) & np.isfinite(yp)
    if int(np.sum(valid)) < 3:
        return {}

    yt_v = yt[valid]
    yp_v = yp[valid]
    ip_v = img_precision[valid] if img_precision is not None else None
    if1_v = img_f1[valid] if img_f1 is not None else None

    rho_tot = spearmanr_score(yt_v, yp_v)
    pearson_tot = pearsonr_numpy(yt_v, yp_v)
    kendall_tot = kendalltau_b_numpy(yt_v, yp_v)
    ndcg20 = ndcg_at_frac(yt_v, yp_v, frac=0.20)
    top5 = top_k_capture_metrics(yt_v, yp_v, frac=0.05)
    top10 = top_k_capture_metrics(yt_v, yp_v, frac=0.10)
    top20 = top_k_capture_metrics(yt_v, yp_v, frac=0.20)

    top_n: dict[int, dict[str, float]] = {
        k_n: top_n_capture_metrics(yt_v, yp_v, k=k_n, img_precision=ip_v, img_f1=if1_v)
        for k_n in (50, 100, 200, 500)
    }

    k100 = min(100, len(yt_v))
    ord_p = np.argsort(-yp_v)
    t95_thr = float(np.quantile(yt_v, 0.95))
    top100_in_true_top5 = float(np.mean(yt_v[ord_p[:k100]] >= t95_thr))

    rmse = float(math.sqrt(float(np.mean((yt_v - yp_v) ** 2))))
    mae = float(np.mean(np.abs(yt_v - yp_v)))

    out: dict[str, Any] = {
        "n_valid": int(yt_v.size),
        "spearman_total": rho_tot,
        "pearson_total": pearson_tot,
        "kendall_total": kendall_tot,
        "ndcg20_total": ndcg20,
        "rmse_total": rmse,
        "mae_total": mae,
        "top5_oracle_capture_ratio": top5["oracle_capture_ratio"],
        "top10_lift": top10["lift_vs_random"],
        "top10_oracle_capture_ratio": top10["oracle_capture_ratio"],
        "top20_oracle_capture_ratio": top20["oracle_capture_ratio"],
        "top50": top_n[50],
        "top100": top_n[100],
        "top200": top_n[200],
        "top500": top_n[500],
        "top100_mean_true_loss": top_n[100]["mean_loss"],
        "top100_oracle_capture_ratio": top_n[100]["oracle_ratio"],
        "top100_in_true_top5_rate": top100_in_true_top5,
    }

    if y_true_mat is not None and y_pred_mat is not None and y_true_mat.shape[1] >= 4 and y_pred_mat.shape[1] >= 4:
        out["spearman_box"] = spearmanr_score(y_true_mat[:, 1], y_pred_mat[:, 1])
        out["spearman_cls"] = spearmanr_score(y_true_mat[:, 2], y_pred_mat[:, 2])
        out["spearman_dfl"] = spearmanr_score(y_true_mat[:, 3], y_pred_mat[:, 3])
    else:
        out["spearman_box"] = float("nan")
        out["spearman_cls"] = float("nan")
        out["spearman_dfl"] = float("nan")
    return out


# ---------------------------------------------------------------------------
# Export helpers (matching train_loss_predictor.py schema)
# ---------------------------------------------------------------------------


def _save_predictions_bundle(
    out_npz: Path,
    out_csv: Path,
    image_ids: list[str],
    splits: list[str],
    pred_mat: np.ndarray,
    pred_std: np.ndarray,
    q10: np.ndarray,
    q50: np.ndarray,
    q90: np.ndarray,
    y_mat: np.ndarray,
    extra_arrays: dict[str, np.ndarray] | None = None,
) -> None:
    """Save predictions to .npz and human-readable descending-rank .csv."""
    sorted_desc_idx = np.argsort(-pred_mat[:, 0])
    payload: dict[str, Any] = {
        "image_ids": np.array(image_ids),
        "splits": np.array(splits),
        "pred_loss_total": pred_mat[:, 0].astype(np.float32),
        "pred_loss_total_std": pred_std.astype(np.float32),
        "pred_loss_q10": q10.astype(np.float32),
        "pred_loss_q50": q50.astype(np.float32),
        "pred_loss_q90": q90.astype(np.float32),
        "pred_loss_box": pred_mat[:, 1].astype(np.float32),
        "pred_loss_cls": pred_mat[:, 2].astype(np.float32),
        "pred_loss_dfl": pred_mat[:, 3].astype(np.float32),
        "sorted_desc_indices": sorted_desc_idx.astype(np.int64),
        "y_loss_total_true": y_mat[:, 0].astype(np.float32),
        "y_loss_box_true": y_mat[:, 1].astype(np.float32),
        "y_loss_cls_true": y_mat[:, 2].astype(np.float32),
        "y_loss_dfl_true": y_mat[:, 3].astype(np.float32),
    }
    if extra_arrays:
        payload.update(extra_arrays)

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, **payload)

    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "rank",
                "image_id",
                "split",
                "pred_loss_total",
                "pred_loss_total_std",
                "pred_loss_q10",
                "pred_loss_q50",
                "pred_loss_q90",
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
                    image_ids[i],
                    splits[i],
                    f"{float(pred_mat[i, 0]):.6f}",
                    f"{float(pred_std[i]):.6f}",
                    f"{float(q10[i]):.6f}",
                    f"{float(q50[i]):.6f}",
                    f"{float(q90[i]):.6f}",
                    f"{float(pred_mat[i, 1]):.6f}" if np.isfinite(pred_mat[i, 1]) else "",
                    f"{float(pred_mat[i, 2]):.6f}" if np.isfinite(pred_mat[i, 2]) else "",
                    f"{float(pred_mat[i, 3]):.6f}" if np.isfinite(pred_mat[i, 3]) else "",
                    f"{float(y_mat[i, 0]):.6f}" if np.isfinite(y_mat[i, 0]) else "",
                    f"{float(y_mat[i, 1]):.6f}" if np.isfinite(y_mat[i, 1]) else "",
                    f"{float(y_mat[i, 2]):.6f}" if np.isfinite(y_mat[i, 2]) else "",
                    f"{float(y_mat[i, 3]):.6f}" if np.isfinite(y_mat[i, 3]) else "",
                ]
            )


# ---------------------------------------------------------------------------
# Visualization: TabPFN-specific plots + Direct Comparison vs DL plots
# ---------------------------------------------------------------------------


def plot_all_data_moving_average(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    splits: list[str],
    out_path: Path,
    title_prefix: str = "TabPFN 3.5 — Toutes les données (train + val + pool/test)",
    window: int | None = None,
) -> dict[str, float]:
    """Plot Moving Average + Gain Curve on ALL data combined, coloring raw points by split."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    sp = np.array(splits)
    valid = np.isfinite(yt) & np.isfinite(yp)
    yt, yp, sp = yt[valid], yp[valid], sp[valid]
    n = yt.size
    if n < 5:
        return {}

    w = window if (window is not None and window >= 2) else max(5, min(150, n // 12))
    rho = spearmanr_score(yt, yp)
    order_pred = np.argsort(yp)
    order_true = np.argsort(yt)

    yt_by_pred = yt[order_pred]
    sp_by_pred = sp[order_pred]
    yt_by_true = yt[order_true]

    ma_by_pred, sd_by_pred = moving_average_and_std(yt_by_pred, window=w)
    ma_oracle, _ = moving_average_and_std(yt_by_true, window=w)
    mean_baseline = float(np.mean(yt))
    percentiles = np.linspace(0.0, 100.0, n)

    desc_pred = yt[order_pred[::-1]]
    desc_true = yt[order_true[::-1]]
    total_sum = float(np.sum(yt)) + EPS
    k10 = max(1, int(round(0.10 * n)))
    k20 = max(1, int(round(0.20 * n)))
    top10_mean_pred = float(np.mean(desc_pred[:k10]))
    top10_mean_oracle = float(np.mean(desc_true[:k10]))
    top20_capture_ratio = float(np.sum(desc_pred[:k20]) / (np.sum(desc_true[:k20]) + EPS))

    split_colors = {
        "train": "#3b82f6",
        "val": "#f59e0b",
        "pool": "#dc2626",
        "test": "#9333ea",
        "extra_test": "#0d9488",
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.8), dpi=150)

    # Panel 1: Moving Average with split-colored raw scatter
    for sp_name in dict.fromkeys(sp_by_pred.tolist()):
        m = sp_by_pred == sp_name
        ax1.scatter(
            percentiles[m],
            yt_by_pred[m],
            s=5,
            alpha=0.14,
            color=split_colors.get(sp_name, "#64748b"),
            label=f"Split '{sp_name}' (N={int(m.sum())})",
            rasterized=True,
        )
    ax1.fill_between(
        percentiles,
        np.maximum(0.0, ma_by_pred - sd_by_pred),
        ma_by_pred + sd_by_pred,
        color="#dc2626",
        alpha=0.14,
        label=f"Bande ±1σ glissante (w={w})",
    )
    ax1.plot(
        percentiles,
        ma_by_pred,
        color="#b91c1c",
        linewidth=2.5,
        label=f"Moving Avg — TabPFN 3.5 (w={w})",
    )
    ax1.plot(
        percentiles,
        ma_oracle,
        color="#16a34a",
        linewidth=2.2,
        linestyle="--",
        label=f"Oracle — trié par loss réelle (w={w})",
    )
    ax1.axhline(
        mean_baseline,
        color="#6b7280",
        linestyle=":",
        linewidth=1.8,
        label=f"Aléatoire (moyenne = {mean_baseline:.3f})",
    )
    ax1.set_title(
        f"{title_prefix}\nMoving Average glissante (Spearman ρ = {rho:.4f}, N = {n})",
        fontsize=11,
        fontweight="bold",
    )
    ax1.set_xlabel("Rang trié par loss prédite croissante (percentile %)")
    ax1.set_ylabel("Loss RF-DETR réelle")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper left", fontsize=8.0, ncol=1)

    # Panel 2: Cumulative gain curve
    frac_sel = np.arange(1, n + 1, dtype=np.float64) / n * 100.0
    cum_pred = np.cumsum(desc_pred) / total_sum * 100.0
    cum_oracle = np.cumsum(desc_true) / total_sum * 100.0

    ax2.plot(frac_sel, cum_pred, color="#b91c1c", linewidth=2.5, label="TabPFN 3.5 (Top-K% prédit)")
    ax2.plot(frac_sel, cum_oracle, color="#16a34a", linewidth=2.2, linestyle="--", label="Oracle (Top-K% réel)")
    ax2.plot([0, 100], [0, 100], color="#6b7280", linestyle=":", linewidth=1.6, label="Sélection aléatoire")
    ax2.axvline(10.0, color="#dc2626", linestyle=":", alpha=0.55)
    ax2.axvline(20.0, color="#f59e0b", linestyle=":", alpha=0.55)

    split_rhos = []
    for sp_name in dict.fromkeys(sp.tolist()):
        m = sp == sp_name
        if int(m.sum()) >= 3:
            split_rhos.append(f"ρ({sp_name})={spearmanr_score(yt[m], yp[m]):.4f}")
    info_box = (
        f"Global Spearman ρ: {rho:.4f}\n"
        + " | ".join(split_rhos)
        + f"\nTop-10% loss moy.: {top10_mean_pred:.3f} (Oracle: {top10_mean_oracle:.3f}, Rand: {mean_baseline:.3f})\n"
        f"Efficacité Top-20% vs Oracle: {top20_capture_ratio * 100:.1f}%"
    )
    ax2.text(
        0.97,
        0.05,
        info_box,
        transform=ax2.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.2,
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "white", "edgecolor": "#cbd5e1", "alpha": 0.93},
    )
    ax2.set_title("Courbe de capture de loss — Toutes les données", fontsize=11, fontweight="bold")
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


def plot_tabpfn_fits_overview(
    tv_y: np.ndarray,
    tv_splits: np.ndarray,
    tv_full_pred: np.ndarray,
    tv_oof_pred: np.ndarray | None,
    te_y: np.ndarray | None,
    te_full_pred: np.ndarray | None,
    te_q10: np.ndarray | None,
    te_q90: np.ndarray | None,
    te_kfold_pred: np.ndarray | None,
    out_path: Path,
    model_label: str = "TabPFN 3.5",
    window: int | None = None,
) -> None:
    """Plot a 2x2 overview comparing all TabPFN 3.5 fits (Full-Fit vs OOF vs Test + calibration)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 11.0), dpi=150)
    ax_tv, ax_val, ax_te, ax_cal = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    def _ma_panel(ax: Any, y_true: np.ndarray, curves: list[tuple[str, np.ndarray, str, str]], title: str) -> None:
        valid_base = np.isfinite(y_true)
        yt = y_true[valid_base]
        n = yt.size
        if n < 5:
            ax.text(0.5, 0.5, "Données insuffisantes", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(title, fontsize=11, fontweight="bold")
            return
        w = window if (window is not None and window >= 2) else max(5, min(150, n // 12))
        pct = np.linspace(0.0, 100.0, n)
        ma_orc, _ = moving_average_and_std(np.sort(yt), window=w)
        ax.plot(pct, ma_orc, color="#16a34a", linestyle="--", linewidth=2.1, label="Oracle")
        ax.axhline(float(np.mean(yt)), color="#6b7280", linestyle=":", linewidth=1.6, label=f"Aléatoire ({np.mean(yt):.2f})")
        for lbl, yp_raw, color, ls in curves:
            yp = yp_raw[valid_base]
            if not np.all(np.isfinite(yp)):
                continue
            rho = spearmanr_score(yt, yp)
            ma_p, _ = moving_average_and_std(yt[np.argsort(yp)], window=w)
            ax.plot(pct, ma_p, color=color, linestyle=ls, linewidth=2.3, label=f"{lbl} (ρ={rho:.4f})")
        ax.set_title(f"{title} (N={n}, w={w})", fontsize=11, fontweight="bold")
        ax.set_xlabel("Rang trié par loss prédite croissante (%)")
        ax.set_ylabel("Loss RF-DETR réelle (Moving Avg)")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper left", fontsize=8.3)

    # Panel 1: train+val (Full-Fit vs OOF)
    tv_curves: list[tuple[str, np.ndarray, str, str]] = [
        (f"{model_label} Full-Fit (in-sample)", tv_full_pred, "#dc2626", "-"),
    ]
    if tv_oof_pred is not None and np.any(np.isfinite(tv_oof_pred)):
        tv_curves.append((f"{model_label} K-Fold OOF", tv_oof_pred, "#2563eb", "-"))
    _ma_panel(ax_tv, tv_y, tv_curves, "Train + Val — Full-Fit vs K-Fold OOF")

    # Panel 2: RF-DETR unseen val only
    val_mask = tv_splits == 1
    if int(np.sum(val_mask)) >= 5:
        val_curves: list[tuple[str, np.ndarray, str, str]] = [
            (f"{model_label} Full-Fit (vu au fit)", tv_full_pred[val_mask], "#dc2626", "-"),
        ]
        if tv_oof_pred is not None and np.any(np.isfinite(tv_oof_pred[val_mask])):
            val_curves.append((f"{model_label} K-Fold OOF (non vu)", tv_oof_pred[val_mask], "#2563eb", "-"))
        _ma_panel(ax_val, tv_y[val_mask], val_curves, "RF-DETR Val — Full-Fit vs K-Fold OOF")
    else:
        ax_val.text(0.5, 0.5, "Split val absent", ha="center", va="center", transform=ax_val.transAxes)
        ax_val.set_title("RF-DETR Val", fontsize=11, fontweight="bold")

    # Panel 3: Test / Pool (Full-Fit vs K-Fold Ensemble)
    if te_y is not None and te_full_pred is not None and np.any(np.isfinite(te_y)):
        te_curves: list[tuple[str, np.ndarray, str, str]] = [
            (f"{model_label} Full-Fit (100% train+val)", te_full_pred, "#dc2626", "-"),
        ]
        if te_kfold_pred is not None and np.any(np.isfinite(te_kfold_pred)):
            te_curves.append((f"{model_label} K-Fold Ensemble", te_kfold_pred, "#7c3aed", "-."))
        _ma_panel(ax_te, te_y, te_curves, "Test / Pool — Full-Fit vs K-Fold Ensemble")
    else:
        ax_te.text(0.5, 0.5, "Labels test absents", ha="center", va="center", transform=ax_te.transAxes)
        ax_te.set_title("Test / Pool", fontsize=11, fontweight="bold")

    # Panel 4: Calibration scatter (Predicted vs True + q10-q90 uncertainty on Test/Pool or train+val)
    if te_y is not None and te_full_pred is not None and np.any(np.isfinite(te_y)):
        cal_yt, cal_yp = te_y, te_full_pred
        cal_q10, cal_q90 = te_q10, te_q90
        cal_title = f"Calibration sur Test / Pool ({model_label} Full-Fit)"
    else:
        cal_yt, cal_yp = tv_y, tv_full_pred
        cal_q10, cal_q90 = None, None
        cal_title = f"Calibration sur Train + Val ({model_label} Full-Fit)"

    valid_c = np.isfinite(cal_yt) & np.isfinite(cal_yp)
    yt_c, yp_c = cal_yt[valid_c], cal_yp[valid_c]
    if yt_c.size >= 5:
        ax_cal.scatter(yp_c, yt_c, s=6, alpha=0.18, color="#dc2626", rasterized=True, label="Images (prédit vs réel)")
        lo_v = float(np.percentile(np.concatenate([yt_c, yp_c]), 1))
        hi_v = float(np.percentile(np.concatenate([yt_c, yp_c]), 99))
        ax_cal.plot([lo_v, hi_v], [lo_v, hi_v], color="#16a34a", linestyle="--", linewidth=2.0, label="Idéal (y = x)")

        # Binned calibration curve (15 quantile bins of predicted loss)
        n_bins = min(15, max(5, yt_c.size // 40))
        edges = np.quantile(yp_c, np.linspace(0.0, 1.0, n_bins + 1))
        bx, by, bq10, bq90 = [], [], [], []
        for bi in range(n_bins):
            m = (yp_c >= edges[bi]) & (yp_c <= edges[bi + 1] if bi == n_bins - 1 else yp_c < edges[bi + 1])
            if int(m.sum()) >= 3:
                bx.append(float(np.mean(yp_c[m])))
                by.append(float(np.mean(yt_c[m])))
                if cal_q10 is not None and cal_q90 is not None:
                    bq10.append(float(np.mean(cal_q10[valid_c][m])))
                    bq90.append(float(np.mean(cal_q90[valid_c][m])))
        ax_cal.plot(bx, by, color="#1d4ed8", marker="o", linewidth=2.2, markersize=5, label="Moyenne réelle par bin prédit")
        if bq10 and bq90:
            cov80 = float(np.mean((yt_c >= cal_q10[valid_c]) & (yt_c <= cal_q90[valid_c]))) * 100.0
            ax_cal.fill_between(bx, bq10, bq90, color="#f59e0b", alpha=0.16, label=f"Intervalle prédit q10–q90 (couv. réelle={cov80:.1f}%)")
        r_p = pearsonr_numpy(yt_c, yp_c)
        r_s = spearmanr_score(yt_c, yp_c)
        ax_cal.set_title(f"{cal_title}\nSpearman ρ={r_s:.4f} | Pearson r={r_p:.4f}", fontsize=11, fontweight="bold")
        ax_cal.set_xlabel("Loss prédite (TabPFN 3.5)")
        ax_cal.set_ylabel("Loss RF-DETR réelle")
        ax_cal.set_xlim(lo_v, hi_v)
        ax_cal.set_ylim(lo_v, hi_v)
        ax_cal.grid(True, alpha=0.3)
        ax_cal.legend(loc="upper left", fontsize=8.2)

    fig.suptitle(f"Diagnostic complet des fits — {model_label}", fontsize=13.5, fontweight="bold", y=0.995)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Direct Comparison Suite: Shift-Proof DL (train_loss_predictor.py) vs TabPFN 3.5
# ---------------------------------------------------------------------------


def _load_pred_npz_aligned(npz_path: Path) -> dict[str, Any] | None:
    if not npz_path.is_file():
        return None
    d = np.load(npz_path, allow_pickle=False)
    return {k: d[k] for k in d.files}


def _align_two_prediction_dicts(
    dl_d: dict[str, Any],
    tab_d: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], np.ndarray | None]:
    """Align DL and TabPFN predictions by exact image_ids order."""
    dl_ids = [str(x) for x in dl_d["image_ids"].tolist()]
    tab_ids = [str(x) for x in tab_d["image_ids"].tolist()]
    tab_map = {img_id: i for i, img_id in enumerate(tab_ids)}

    common_ids: list[str] = []
    dl_idx: list[int] = []
    tab_idx: list[int] = []
    for i, img_id in enumerate(dl_ids):
        if img_id in tab_map:
            common_ids.append(img_id)
            dl_idx.append(i)
            tab_idx.append(tab_map[img_id])

    if len(common_ids) < 5:
        raise ValueError(
            f"Too few common image_ids between DL ({len(dl_ids)}) and TabPFN ({len(tab_ids)}): {len(common_ids)}"
        )

    yt = dl_d["y_loss_total_true"][dl_idx].astype(np.float64)
    if not np.any(np.isfinite(yt)) and "y_loss_total_true" in tab_d:
        yt = tab_d["y_loss_total_true"][tab_idx].astype(np.float64)
    yp_dl = dl_d["pred_loss_total"][dl_idx].astype(np.float64)
    yp_tab = tab_d["pred_loss_total"][tab_idx].astype(np.float64)
    yp_tab_kf = (
        tab_d["pred_loss_total_kfold_ens"][tab_idx].astype(np.float64)
        if "pred_loss_total_kfold_ens" in tab_d
        else None
    )
    return yt, yp_dl, yp_tab, common_ids, yp_tab_kf


def generate_comparison_suite(
    dl_dir: Path,
    tabpfn_dir: Path,
    compare_out_dir: Path,
    window: int | None = None,
    dl_label: str = "Shift-Proof DL (train_loss_predictor.py)",
    tab_label: str = "TabPFN 3.5 (Full-Fit train+val)",
) -> dict[str, Any]:
    """Generate direct overlay comparison plots, CSV & JSON metrics comparing DL vs TabPFN 3.5."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    compare_out_dir.mkdir(parents=True, exist_ok=True)

    dl_hist_path = dl_dir / "history_and_metrics.json"
    tab_hist_path = tabpfn_dir / "history_and_metrics.json"
    dl_hist = json.loads(dl_hist_path.read_text(encoding="utf-8")) if dl_hist_path.is_file() else {}
    tab_hist = json.loads(tab_hist_path.read_text(encoding="utf-8")) if tab_hist_path.is_file() else {}

    dl_te = _load_pred_npz_aligned(dl_dir / "test_predictions.npz")
    tab_te = _load_pred_npz_aligned(tabpfn_dir / "test_predictions.npz")
    dl_oof = _load_pred_npz_aligned(dl_dir / "oof_predictions.npz")
    tab_oof = _load_pred_npz_aligned(tabpfn_dir / "oof_predictions.npz")
    tab_tv_full = _load_pred_npz_aligned(tabpfn_dir / "trainval_fullfit_predictions.npz")

    comparison_report: dict[str, Any] = {
        "dl_dir": str(dl_dir.resolve()),
        "tabpfn_dir": str(tabpfn_dir.resolve()),
        "compare_out_dir": str(compare_out_dir.resolve()),
        "plots": [],
    }

    # ------------------------------------------------------------------
    # Plot 1: Test / Pool Overlay (Moving Average + Cumulative AL Gain)
    # ------------------------------------------------------------------
    if dl_te is not None and tab_te is not None:
        yt, yp_dl, yp_tab, common_ids, yp_tab_kf = _align_two_prediction_dicts(dl_te, tab_te)
        valid = np.isfinite(yt) & np.isfinite(yp_dl) & np.isfinite(yp_tab)
        yt, yp_dl, yp_tab = yt[valid], yp_dl[valid], yp_tab[valid]
        yp_tab_kf_v = (
            yp_tab_kf[valid] if (yp_tab_kf is not None and np.all(np.isfinite(yp_tab_kf[valid]))) else None
        )
        n = yt.size

        if n >= 5:
            m_dl = compute_prediction_metrics(yt, yp_dl)
            m_tab = compute_prediction_metrics(yt, yp_tab)
            m_tab_kf = compute_prediction_metrics(yt, yp_tab_kf_v) if yp_tab_kf_v is not None else None

            # Rank agreement & Top-K overlap between DL and TabPFN 3.5
            rank_agreement_rho = spearmanr_score(yp_dl, yp_tab)
            top100_dl = set(np.argsort(-yp_dl)[: min(100, n)].tolist())
            top100_tab = set(np.argsort(-yp_tab)[: min(100, n)].tolist())
            top200_dl = set(np.argsort(-yp_dl)[: min(200, n)].tolist())
            top200_tab = set(np.argsort(-yp_tab)[: min(200, n)].tolist())
            jacc100 = len(top100_dl & top100_tab) / max(1, len(top100_dl | top100_tab))
            jacc200 = len(top200_dl & top200_tab) / max(1, len(top200_dl | top200_tab))
            overlap100 = len(top100_dl & top100_tab)

            comparison_report["test_comparison"] = {
                "n_common_images": n,
                "dl": m_dl,
                "tabpfn_fullfit": m_tab,
                "tabpfn_kfold_ens": m_tab_kf,
                "delta_tabpfn_minus_dl": {
                    "spearman_total": m_tab["spearman_total"] - m_dl["spearman_total"],
                    "kendall_total": m_tab["kendall_total"] - m_dl["kendall_total"],
                    "pearson_total": m_tab["pearson_total"] - m_dl["pearson_total"],
                    "ndcg20_total": m_tab["ndcg20_total"] - m_dl["ndcg20_total"],
                    "top10_oracle_capture_ratio": m_tab["top10_oracle_capture_ratio"] - m_dl["top10_oracle_capture_ratio"],
                    "top20_oracle_capture_ratio": m_tab["top20_oracle_capture_ratio"] - m_dl["top20_oracle_capture_ratio"],
                    "top100_mean_true_loss": m_tab["top100_mean_true_loss"] - m_dl["top100_mean_true_loss"],
                    "top100_oracle_capture_ratio": m_tab["top100_oracle_capture_ratio"] - m_dl["top100_oracle_capture_ratio"],
                },
                "agreement": {
                    "spearman_dl_vs_tabpfn": rank_agreement_rho,
                    "top100_overlap_count": overlap100,
                    "top100_jaccard": jacc100,
                    "top200_jaccard": jacc200,
                },
            }

            w = window if (window is not None and window >= 2) else max(5, min(150, n // 12))
            percentiles = np.linspace(0.0, 100.0, n)
            mean_base = float(np.mean(yt))

            ord_dl = np.argsort(yp_dl)
            ord_tab = np.argsort(yp_tab)
            ord_orc = np.argsort(yt)

            ma_dl, sd_dl = moving_average_and_std(yt[ord_dl], window=w)
            ma_tab, sd_tab = moving_average_and_std(yt[ord_tab], window=w)
            ma_orc, _ = moving_average_and_std(yt[ord_orc], window=w)

            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.0, 6.0), dpi=160)

            # Left: Moving Average Overlay
            ax1.fill_between(
                percentiles, np.maximum(0.0, ma_dl - sd_dl), ma_dl + sd_dl, color="#2563eb", alpha=0.09
            )
            ax1.fill_between(
                percentiles, np.maximum(0.0, ma_tab - sd_tab), ma_tab + sd_tab, color="#dc2626", alpha=0.09
            )
            ax1.plot(
                percentiles,
                ma_dl,
                color="#1d4ed8",
                linewidth=2.5,
                label=f"{dl_label} (ρ={m_dl['spearman_total']:.4f})",
            )
            ax1.plot(
                percentiles,
                ma_tab,
                color="#dc2626",
                linewidth=2.5,
                label=f"{tab_label} (ρ={m_tab['spearman_total']:.4f})",
            )
            if yp_tab_kf_v is not None and m_tab_kf is not None:
                ma_kf, _ = moving_average_and_std(yt[np.argsort(yp_tab_kf_v)], window=w)
                ax1.plot(
                    percentiles,
                    ma_kf,
                    color="#7c3aed",
                    linewidth=2.0,
                    linestyle="-.",
                    label=f"TabPFN 3.5 K-Fold Ens (ρ={m_tab_kf['spearman_total']:.4f})",
                )
            ax1.plot(
                percentiles,
                ma_orc,
                color="#16a34a",
                linewidth=2.2,
                linestyle="--",
                label=f"Oracle (w={w})",
            )
            ax1.axhline(
                mean_base,
                color="#6b7280",
                linestyle=":",
                linewidth=1.7,
                label=f"Aléatoire (moy.={mean_base:.3f})",
            )
            ax1.set_title(
                f"Comparaison Test / Pool — Moving Average glissante (N={n}, w={w})",
                fontsize=11.5,
                fontweight="bold",
            )
            ax1.set_xlabel("Rang trié par loss prédite croissante (percentile %)")
            ax1.set_ylabel("Loss RF-DETR réelle")
            ax1.grid(True, alpha=0.3)
            ax1.legend(loc="upper left", fontsize=8.3)

            # Right: Cumulative Gain Curve Overlay
            frac_sel = np.arange(1, n + 1, dtype=np.float64) / n * 100.0
            total_sum = float(np.sum(yt)) + EPS
            cum_dl = np.cumsum(yt[ord_dl[::-1]]) / total_sum * 100.0
            cum_tab = np.cumsum(yt[ord_tab[::-1]]) / total_sum * 100.0
            cum_orc = np.cumsum(yt[ord_orc[::-1]]) / total_sum * 100.0

            ax2.plot(frac_sel, cum_dl, color="#1d4ed8", linewidth=2.5, label=f"{dl_label}")
            ax2.plot(frac_sel, cum_tab, color="#dc2626", linewidth=2.5, label=f"{tab_label}")
            if yp_tab_kf_v is not None:
                cum_kf = np.cumsum(yt[np.argsort(yp_tab_kf_v)[::-1]]) / total_sum * 100.0
                ax2.plot(frac_sel, cum_kf, color="#7c3aed", linewidth=2.0, linestyle="-.", label="TabPFN 3.5 K-Fold Ens")
            ax2.plot(frac_sel, cum_orc, color="#16a34a", linewidth=2.2, linestyle="--", label="Oracle")
            ax2.plot([0, 100], [0, 100], color="#6b7280", linestyle=":", linewidth=1.6, label="Aléatoire")
            ax2.axvline(10.0, color="#dc2626", linestyle=":", alpha=0.45)
            ax2.axvline(20.0, color="#f59e0b", linestyle=":", alpha=0.45)

            d_rho = m_tab["spearman_total"] - m_dl["spearman_total"]
            d_ndcg = m_tab["ndcg20_total"] - m_dl["ndcg20_total"]
            d_t100 = m_tab["top100_mean_true_loss"] - m_dl["top100_mean_true_loss"]
            info = (
                f"DL     : ρ={m_dl['spearman_total']:.4f} | NDCG@20={m_dl['ndcg20_total']:.4f} | "
                f"Top-100={m_dl['top100_mean_true_loss']:.3f} ({m_dl['top100_oracle_capture_ratio']*100:.1f}%)\n"
                f"TabPFN : ρ={m_tab['spearman_total']:.4f} | NDCG@20={m_tab['ndcg20_total']:.4f} | "
                f"Top-100={m_tab['top100_mean_true_loss']:.3f} ({m_tab['top100_oracle_capture_ratio']*100:.1f}%)\n"
                f"Δ(TabPFN−DL): ρ={d_rho:+.4f} | NDCG@20={d_ndcg:+.4f} | Top-100={d_t100:+.3f}\n"
                f"Accord DL↔TabPFN: ρ={rank_agreement_rho:.3f} | Top-100 communs: {overlap100}/100"
            )
            ax2.text(
                0.98,
                0.04,
                info,
                transform=ax2.transAxes,
                ha="right",
                va="bottom",
                fontsize=8.0,
                family="monospace",
                bbox={"boxstyle": "round,pad=0.45", "facecolor": "white", "edgecolor": "#cbd5e1", "alpha": 0.94},
            )
            ax2.set_title("Comparaison Test / Pool — Courbe de capture de loss (AL)", fontsize=11.5, fontweight="bold")
            ax2.set_xlabel("Top-K% d'images sélectionnées (par loss prédite décroissante)")
            ax2.set_ylabel("% cumulé de la loss réelle capturée")
            ax2.set_xlim(0, 100)
            ax2.set_ylim(0, 100)
            ax2.grid(True, alpha=0.3)
            ax2.legend(loc="upper left", fontsize=8.3)

            fig.tight_layout()
            p1 = compare_out_dir / "comparison_moving_average_test.png"
            fig.savefig(p1, bbox_inches="tight")
            plt.close(fig)
            comparison_report["plots"].append(str(p1.resolve()))

            # ------------------------------------------------------------------
            # Plot 3: Bar chart of metrics + DL vs TabPFN rank agreement scatter
            # ------------------------------------------------------------------
            fig, (ax_bar, ax_sc) = plt.subplots(1, 2, figsize=(16.0, 5.8), dpi=160)

            metric_specs = [
                ("Spearman ρ", m_dl["spearman_total"], m_tab["spearman_total"], m_tab_kf["spearman_total"] if m_tab_kf else None),
                ("Kendall τ", m_dl["kendall_total"], m_tab["kendall_total"], m_tab_kf["kendall_total"] if m_tab_kf else None),
                ("Pearson r", m_dl["pearson_total"], m_tab["pearson_total"], m_tab_kf["pearson_total"] if m_tab_kf else None),
                ("NDCG@20%", m_dl["ndcg20_total"], m_tab["ndcg20_total"], m_tab_kf["ndcg20_total"] if m_tab_kf else None),
                ("Top-10% Eff.", m_dl["top10_oracle_capture_ratio"], m_tab["top10_oracle_capture_ratio"], m_tab_kf["top10_oracle_capture_ratio"] if m_tab_kf else None),
                ("Top-20% Eff.", m_dl["top20_oracle_capture_ratio"], m_tab["top20_oracle_capture_ratio"], m_tab_kf["top20_oracle_capture_ratio"] if m_tab_kf else None),
                ("Top-100 Eff.", m_dl["top100_oracle_capture_ratio"], m_tab["top100_oracle_capture_ratio"], m_tab_kf["top100_oracle_capture_ratio"] if m_tab_kf else None),
                ("Top-500 Eff.", m_dl["top500"]["oracle_ratio"], m_tab["top500"]["oracle_ratio"], m_tab_kf["top500"]["oracle_ratio"] if m_tab_kf else None),
            ]
            labels_m = [s[0] for s in metric_specs]
            vals_dl = [s[1] for s in metric_specs]
            vals_tab = [s[2] for s in metric_specs]
            vals_kf = [s[3] for s in metric_specs] if m_tab_kf is not None else None

            x = np.arange(len(labels_m))
            width = 0.27 if vals_kf is not None else 0.36
            if vals_kf is not None:
                b1 = ax_bar.bar(x - width, vals_dl, width, label=dl_label, color="#2563eb", alpha=0.88)
                b2 = ax_bar.bar(x, vals_tab, width, label=tab_label, color="#dc2626", alpha=0.88)
                b3 = ax_bar.bar(x + width, vals_kf, width, label="TabPFN 3.5 K-Fold Ens", color="#7c3aed", alpha=0.85)
                bar_groups = [b1, b2, b3]
            else:
                b1 = ax_bar.bar(x - width / 2, vals_dl, width, label=dl_label, color="#2563eb", alpha=0.88)
                b2 = ax_bar.bar(x + width / 2, vals_tab, width, label=tab_label, color="#dc2626", alpha=0.88)
                bar_groups = [b1, b2]

            for grp in bar_groups:
                for rect in grp:
                    h = rect.get_height()
                    if np.isfinite(h):
                        ax_bar.text(
                            rect.get_x() + rect.get_width() / 2.0,
                            h + 0.012,
                            f"{h:.3f}",
                            ha="center",
                            va="bottom",
                            fontsize=6.8,
                            rotation=90,
                        )
            ax_bar.set_xticks(x)
            ax_bar.set_xticklabels(labels_m, rotation=22, ha="right", fontsize=8.8)
            ax_bar.set_ylim(0.0, min(1.15, max(vals_dl + vals_tab) + 0.16))
            ax_bar.set_ylabel("Score")
            ax_bar.set_title("Synthèse comparative des métriques Active Learning (Test / Pool)", fontsize=11.2, fontweight="bold")
            ax_bar.grid(True, axis="y", alpha=0.3)
            ax_bar.legend(loc="lower right", fontsize=8.0)

            # Right: Rank percentile scatter (DL vs TabPFN 3.5) colored by true loss
            rk_dl = np.argsort(np.argsort(yp_dl)) / max(1, n - 1) * 100.0
            rk_tab = np.argsort(np.argsort(yp_tab)) / max(1, n - 1) * 100.0
            vmax_c = float(np.percentile(yt, 97))
            sc = ax_sc.scatter(
                rk_dl,
                rk_tab,
                c=np.clip(yt, 0.0, vmax_c),
                cmap="turbo",
                s=7,
                alpha=0.38,
                rasterized=True,
            )
            cbar = fig.colorbar(sc, ax=ax_sc, pad=0.02)
            cbar.set_label("Loss RF-DETR réelle (clippée p97)", fontsize=8.5)
            ax_sc.plot([0, 100], [0, 100], color="#111827", linestyle="--", linewidth=1.4, alpha=0.7)
            ax_sc.axvline(90.0, color="#2563eb", linestyle=":", alpha=0.55)
            ax_sc.axhline(90.0, color="#dc2626", linestyle=":", alpha=0.55)
            ax_sc.set_title(
                f"Accord de classement DL vs TabPFN 3.5\n"
                f"Spearman(DL, TabPFN)={rank_agreement_rho:.4f} | Top-100 communs={overlap100}/100 (Jaccard={jacc100*100:.1f}%)",
                fontsize=10.8,
                fontweight="bold",
            )
            ax_sc.set_xlabel("Rang percentile prédit — Shift-Proof DL (%)")
            ax_sc.set_ylabel("Rang percentile prédit — TabPFN 3.5 Full-Fit (%)")
            ax_sc.set_xlim(0, 100)
            ax_sc.set_ylim(0, 100)
            ax_sc.grid(True, alpha=0.3)

            fig.tight_layout()
            p3 = compare_out_dir / "comparison_metrics_and_agreement.png"
            fig.savefig(p3, bbox_inches="tight")
            plt.close(fig)
            comparison_report["plots"].append(str(p3.resolve()))

    # ------------------------------------------------------------------
    # Plot 2: Train+Val & Unseen Val Fits Overlay (DL OOF vs TabPFN OOF vs TabPFN Full-Fit)
    # ------------------------------------------------------------------
    if tab_tv_full is not None:
        yt_tv = tab_tv_full["y_loss_total_true"].astype(np.float64)
        yp_tab_full = tab_tv_full["pred_loss_total"].astype(np.float64)
        sp_tv = np.array([str(s) for s in tab_tv_full["splits"].tolist()])
        ids_tv = [str(x) for x in tab_tv_full["image_ids"].tolist()]
        n_tv = yt_tv.size

        yp_tab_oof_aligned: np.ndarray | None = None
        if tab_oof is not None and "pred_loss_total" in tab_oof:
            tab_oof_map = {str(x): i for i, x in enumerate(tab_oof["image_ids"].tolist())}
            if all(k in tab_oof_map for k in ids_tv):
                yp_tab_oof_aligned = np.array(
                    [float(tab_oof["pred_loss_total"][tab_oof_map[k]]) for k in ids_tv], dtype=np.float64
                )

        yp_dl_oof_aligned: np.ndarray | None = None
        if dl_oof is not None and "pred_loss_total" in dl_oof:
            dl_oof_map = {str(x): i for i, x in enumerate(dl_oof["image_ids"].tolist())}
            if all(k in dl_oof_map for k in ids_tv):
                yp_dl_oof_aligned = np.array(
                    [float(dl_oof["pred_loss_total"][dl_oof_map[k]]) for k in ids_tv], dtype=np.float64
                )

        fig, (ax_all_tv, ax_unseen_val) = plt.subplots(1, 2, figsize=(16.0, 5.8), dpi=160)

        def _plot_fit_overlay(
            ax: Any,
            mask: np.ndarray,
            title: str,
            dl_scalar_rho: float | None = None,
        ) -> None:
            yt_m = yt_tv[mask]
            valid_m = np.isfinite(yt_m)
            yt_m = yt_m[valid_m]
            nm = yt_m.size
            if nm < 5:
                ax.text(0.5, 0.5, "Split indisponible", ha="center", va="center", transform=ax.transAxes)
                ax.set_title(title, fontsize=11, fontweight="bold")
                return
            w_m = window if (window is not None and window >= 2) else max(5, min(150, nm // 10))
            pct_m = np.linspace(0.0, 100.0, nm)
            ma_orc_m, _ = moving_average_and_std(np.sort(yt_m), window=w_m)
            ax.plot(pct_m, ma_orc_m, color="#16a34a", linestyle="--", linewidth=2.2, label=f"Oracle (w={w_m})")
            ax.axhline(float(np.mean(yt_m)), color="#6b7280", linestyle=":", linewidth=1.6, label=f"Aléatoire ({np.mean(yt_m):.3f})")

            # TabPFN Full-Fit (in-sample)
            yp_tf = yp_tab_full[mask][valid_m]
            rho_tf = spearmanr_score(yt_m, yp_tf)
            ma_tf, _ = moving_average_and_std(yt_m[np.argsort(yp_tf)], window=w_m)
            ax.plot(pct_m, ma_tf, color="#dc2626", linewidth=2.4, label=f"TabPFN 3.5 Full-Fit in-sample (ρ={rho_tf:.4f})")

            # TabPFN K-Fold OOF
            if yp_tab_oof_aligned is not None:
                yp_to = yp_tab_oof_aligned[mask][valid_m]
                if np.all(np.isfinite(yp_to)):
                    rho_to = spearmanr_score(yt_m, yp_to)
                    ma_to, _ = moving_average_and_std(yt_m[np.argsort(yp_to)], window=w_m)
                    ax.plot(pct_m, ma_to, color="#7c3aed", linewidth=2.3, linestyle="-.", label=f"TabPFN 3.5 K-Fold OOF (ρ={rho_to:.4f})")

            # Shift-Proof DL OOF
            if yp_dl_oof_aligned is not None:
                yp_do = yp_dl_oof_aligned[mask][valid_m]
                if np.all(np.isfinite(yp_do)):
                    rho_do = spearmanr_score(yt_m, yp_do)
                    ma_do, _ = moving_average_and_std(yt_m[np.argsort(yp_do)], window=w_m)
                    ax.plot(pct_m, ma_do, color="#1d4ed8", linewidth=2.4, label=f"Shift-Proof DL OOF (ρ={rho_do:.4f})")
            elif dl_scalar_rho is not None and math.isfinite(dl_scalar_rho):
                ax.text(
                    0.98,
                    0.04,
                    f"Note: oof_predictions.npz absent du run DL.\nDL OOF Spearman ρ (JSON) = {dl_scalar_rho:.4f}",
                    transform=ax.transAxes,
                    ha="right",
                    va="bottom",
                    fontsize=8.2,
                    bbox={"boxstyle": "round,pad=0.4", "facecolor": "#eff6ff", "edgecolor": "#93c5fd"},
                )

            ax.set_title(f"{title} (N={nm})", fontsize=11.2, fontweight="bold")
            ax.set_xlabel("Rang trié par loss prédite croissante (percentile %)")
            ax.set_ylabel("Loss RF-DETR réelle (Moving Avg)")
            ax.grid(True, alpha=0.3)
            ax.legend(loc="upper left", fontsize=8.3)

        dl_oof_json = dl_hist.get("oof_spearman", {}) if isinstance(dl_hist, dict) else {}
        _plot_fit_overlay(
            ax_all_tv,
            np.ones(n_tv, dtype=bool),
            "Comparaison des fits — Train + Val (Full-Fit vs OOF)",
            dl_scalar_rho=dl_oof_json.get("total"),
        )
        _plot_fit_overlay(
            ax_unseen_val,
            sp_tv == "val",
            "Comparaison des fits — RF-DETR Val (images non vues par RF-DETR)",
            dl_scalar_rho=dl_oof_json.get("yolo_val_only"),
        )

        fig.tight_layout()
        p2 = compare_out_dir / "comparison_moving_average_trainval_fits.png"
        fig.savefig(p2, bbox_inches="tight")
        plt.close(fig)
        comparison_report["plots"].append(str(p2.resolve()))

        comparison_report["trainval_comparison"] = {
            "tabpfn_fullfit_spearman_trainval": spearmanr_score(yt_tv, yp_tab_full),
            "tabpfn_fullfit_spearman_val": spearmanr_score(yt_tv[sp_tv == "val"], yp_tab_full[sp_tv == "val"])
            if int(np.sum(sp_tv == "val")) >= 3
            else float("nan"),
            "tabpfn_oof_spearman_trainval": spearmanr_score(yt_tv, yp_tab_oof_aligned)
            if yp_tab_oof_aligned is not None
            else float("nan"),
            "tabpfn_oof_spearman_val": spearmanr_score(yt_tv[sp_tv == "val"], yp_tab_oof_aligned[sp_tv == "val"])
            if (yp_tab_oof_aligned is not None and int(np.sum(sp_tv == "val")) >= 3)
            else float("nan"),
            "dl_oof_spearman_trainval": spearmanr_score(yt_tv, yp_dl_oof_aligned)
            if yp_dl_oof_aligned is not None
            else float(dl_oof_json.get("total", float("nan"))),
            "dl_oof_spearman_val": spearmanr_score(yt_tv[sp_tv == "val"], yp_dl_oof_aligned[sp_tv == "val"])
            if (yp_dl_oof_aligned is not None and int(np.sum(sp_tv == "val")) >= 3)
            else float(dl_oof_json.get("yolo_val_only", float("nan"))),
        }

    # Save comparison JSON & CSV summary
    json_path = compare_out_dir / "comparison_summary.json"
    json_path.write_text(json.dumps(comparison_report, indent=2) + "\n", encoding="utf-8")

    csv_path = compare_out_dir / "comparison_summary.csv"
    rows: list[tuple[str, Any, Any, Any]] = []
    if "trainval_comparison" in comparison_report:
        tvc = comparison_report["trainval_comparison"]
        rows.extend(
            [
                ("OOF Spearman (train+val)", tvc["dl_oof_spearman_trainval"], tvc["tabpfn_oof_spearman_trainval"], tvc["tabpfn_fullfit_spearman_trainval"]),
                ("OOF Spearman (RF-DETR val)", tvc["dl_oof_spearman_val"], tvc["tabpfn_oof_spearman_val"], tvc["tabpfn_fullfit_spearman_val"]),
            ]
        )
    if "test_comparison" in comparison_report:
        tc = comparison_report["test_comparison"]
        md, mt, mk = tc["dl"], tc["tabpfn_fullfit"], tc.get("tabpfn_kfold_ens")
        for name, key in [
            ("Test Spearman total", "spearman_total"),
            ("Test Kendall tau", "kendall_total"),
            ("Test Pearson r", "pearson_total"),
            ("Test NDCG@20%", "ndcg20_total"),
            ("Test Top-5% Oracle Eff.", "top5_oracle_capture_ratio"),
            ("Test Top-10% Oracle Eff.", "top10_oracle_capture_ratio"),
            ("Test Top-10% Lift", "top10_lift"),
            ("Test Top-20% Oracle Eff.", "top20_oracle_capture_ratio"),
            ("Test Top-100 Mean Loss", "top100_mean_true_loss"),
            ("Test Top-100 Oracle Eff.", "top100_oracle_capture_ratio"),
            ("Test Top-100 in True Top-5%", "top100_in_true_top5_rate"),
        ]:
            rows.append((name, md.get(key, ""), mk.get(key, "") if mk else "", mt.get(key, "")))

    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w_csv = csv.writer(f)
        w_csv.writerow(["metric", "shift_proof_dl", "tabpfn_3_5_kfold_oof_ens", "tabpfn_3_5_fullfit"])
        for r in rows:
            w_csv.writerow(
                [
                    r[0],
                    f"{r[1]:.6f}" if isinstance(r[1], float) and math.isfinite(r[1]) else r[1],
                    f"{r[2]:.6f}" if isinstance(r[2], float) and math.isfinite(r[2]) else r[2],
                    f"{r[3]:.6f}" if isinstance(r[3], float) and math.isfinite(r[3]) else r[3],
                ]
            )

    print("\n========================================================================")
    print(" COMPARAISON DIRECTE : Shift-Proof DL vs TabPFN 3.5")
    print("========================================================================")
    print(f"{'Métrique':<32s} | {'DL (K-Fold)':>12s} | {'TabPFN OOF/KF':>13s} | {'TabPFN FullFit':>14s}")
    print("-" * 80)
    for m_name, v_dl, v_kf, v_tf in rows:
        s_dl = f"{v_dl:.4f}" if isinstance(v_dl, float) and math.isfinite(v_dl) else "—"
        s_kf = f"{v_kf:.4f}" if isinstance(v_kf, float) and math.isfinite(v_kf) else "—"
        s_tf = f"{v_tf:.4f}" if isinstance(v_tf, float) and math.isfinite(v_tf) else "—"
        print(f"{m_name:<32s} | {s_dl:>12s} | {s_kf:>13s} | {s_tf:>14s}")
    print("-" * 80)
    print(f"Comparison JSON : {json_path.resolve()}")
    print(f"Comparison CSV  : {csv_path.resolve()}")
    for p in comparison_report["plots"]:
        print(f"Comparison Plot : {p}")

    return comparison_report


# ---------------------------------------------------------------------------
# Main TabPFN 3.5 training & prediction pipeline
# ---------------------------------------------------------------------------


def train_and_evaluate_tabpfn(
    trainval_npz: Path,
    out_dir: Path,
    test_npz: Path | None = None,
    extra_eval_npz: Path | None = None,
    backend: str = "local",
    tabpfn_token: str | None = None,
    interactive_login: bool = False,
    model_version: str = "v3.5",
    model_path: str | None = None,
    feature_set: str = "ultra",
    target_transform: str = "raw",
    pred_stat: str = "mean",
    add_split_feature: bool = False,
    predict_sublosses: bool = False,
    n_estimators: str | int = "auto",
    fit_mode: str = "fit_preprocessors",
    predict_batch_size: int | None = None,
    oof_folds: int = 0,
    seed: int = 42,
    ma_window: int | None = None,
    device_str: str = "auto",
    compare_dir: Path | None = None,
    compare_out_dir: Path | None = None,
    metrics_csv: Path | None = None,
    disable_metrics_csv: bool = False,
) -> dict[str, Any]:
    """Fit TabPFN 3.5 on all train+val (+ optional K-fold OOF), predict all splits, plot & compare."""
    t0 = time.perf_counter()
    np.random.seed(seed)
    torch.manual_seed(seed)
    resolved_backend = _resolve_backend(backend)
    device = _resolve_device(device_str) if resolved_backend == "local" else "tabpfn-client-cloud"
    eff_predict_bs = (
        predict_batch_size
        if predict_batch_size is not None
        else (0 if resolved_backend == "client" else 1024)
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    if resolved_backend == "client":
        _init_tabpfn_client(access_token=tabpfn_token, interactive_login=interactive_login)

    tv_raw = load_al_npz(trainval_npz)
    te_raw = load_al_npz(test_npz) if test_npz is not None else None
    tv, te = _align_feature_columns(tv_raw, te_raw)

    extra: dict[str, Any] | None = None
    if extra_eval_npz is not None:
        extra = _reindex_extra_dataset(tv["feature_names"], load_al_npz(extra_eval_npz))

    n_tv = len(tv["image_ids"])
    n_te = len(te["image_ids"]) if te is not None else 0
    n_ex = len(extra["image_ids"]) if extra is not None else 0
    has_test_labels = te is not None and bool(np.all(np.isfinite(te["y_mat"][:, 0])))
    has_extra_labels = extra is not None and bool(np.all(np.isfinite(extra["y_mat"][:, 0])))

    stateless_tv = build_stateless_features(tv) if feature_set in ("ultra", "mono42") else None
    stateless_te = (
        build_stateless_features(te) if (te is not None and feature_set in ("ultra", "mono42")) else None
    )
    stateless_ex = (
        build_stateless_features(extra) if (extra is not None and feature_set in ("ultra", "mono42")) else None
    )

    model_label = f"TabPFN {model_version} ({resolved_backend})"
    print("========================================================================")
    print(f" {model_label} Loss Predictor — Full-Fit (train+val) + Prediction All Data")
    print("========================================================================")
    print(
        f"[init] train+val={n_tv} (train={int(np.sum(tv['split_ids']==0))}, val={int(np.sum(tv['split_ids']==1))})"
        f" | test/pool={n_te} | extra_eval={n_ex}"
    )
    print(
        f"[init] backend={resolved_backend} | version={model_version} | feature_set={feature_set} "
        f"| target_transform={target_transform} | pred_stat={pred_stat} "
        f"| n_estimators={n_estimators} | fit_mode={fit_mode} | device={device}"
    )
    print(
        f"[init] oof_folds={oof_folds} | add_split_feature={add_split_feature} "
        f"| predict_sublosses={predict_sublosses} | predict_batch_size={eff_predict_bs}"
    )

    # ------------------------------------------------------------------
    # Step 1: Full-Fit on 100% of train + val -> predict ALL splits
    # ------------------------------------------------------------------
    print("\n--- [1/2] Full-Fit TabPFN on 100% of train+val ---")
    all_idx = np.arange(n_tv, dtype=np.int64)
    dummy_va = np.array([0], dtype=np.int64)
    X_tv_full, _, X_te_full, feat_names_used = _build_features_for_split(
        tv=tv,
        te=te,
        tr_idx=all_idx,
        va_idx=dummy_va,
        feature_set=feature_set,
        add_split_feature=add_split_feature,
        stateless_tv=stateless_tv,
        stateless_te=stateless_te,
    )
    X_ex_full: np.ndarray | None = None
    if extra is not None:
        _, _, X_ex_full, _ = _build_features_for_split(
            tv=tv,
            te=extra,
            tr_idx=all_idx,
            va_idx=dummy_va,
            feature_set=feature_set,
            add_split_feature=add_split_feature,
            stateless_tv=stateless_tv,
            stateless_te=stateless_ex,
        )

    print(f"[full-fit] Feature matrix: X_trainval={X_tv_full.shape}" + (f", X_test={X_te_full.shape}" if X_te_full is not None else ""))

    y_tv_tr, target_info = _transform_target(tv["y_mat"], tv["split_ids"], target_transform)

    predict_blocks: dict[str, np.ndarray] = {"trainval": X_tv_full}
    if X_te_full is not None:
        predict_blocks["test"] = X_te_full
    if X_ex_full is not None:
        predict_blocks["extra"] = X_ex_full

    n_targets = 4 if predict_sublosses else 1
    target_names = ["total", "box", "cls", "dfl"]

    tv_pred_mat = np.full((n_tv, 4), np.nan, dtype=np.float32)
    te_pred_mat = np.full((n_te, 4), np.nan, dtype=np.float32) if te is not None else None
    ex_pred_mat = np.full((n_ex, 4), np.nan, dtype=np.float32) if extra is not None else None

    tv_total_out: dict[str, np.ndarray] = {}
    te_total_out: dict[str, np.ndarray] = {}
    ex_total_out: dict[str, np.ndarray] = {}

    for t_i in range(n_targets):
        t_sub = time.perf_counter()
        print(f"  -> Fitting {model_label} on y_loss_{target_names[t_i]} (N={n_tv}, D={X_tv_full.shape[1]})...")
        res = _fit_and_predict_single_target(
            X_tr=X_tv_full,
            y_tr=y_tv_tr[:, t_i],
            predict_blocks=predict_blocks,
            backend=resolved_backend,
            model_version=model_version,
            model_path=model_path,
            device=device,
            n_estimators=n_estimators,
            fit_mode=fit_mode,
            predict_batch_size=eff_predict_bs,
            pred_stat=pred_stat,
            target_info=target_info,
            seed=seed + t_i * 17,
        )
        tv_pred_mat[:, t_i] = res["trainval"]["pred"]
        if te_pred_mat is not None and "test" in res:
            te_pred_mat[:, t_i] = res["test"]["pred"]
        if ex_pred_mat is not None and "extra" in res:
            ex_pred_mat[:, t_i] = res["extra"]["pred"]
        if t_i == 0:
            tv_total_out = res["trainval"]
            if "test" in res:
                te_total_out = res["test"]
            if "extra" in res:
                ex_total_out = res["extra"]
        print(f"     done in {time.perf_counter() - t_sub:.1f}s")

    # ------------------------------------------------------------------
    # Step 2 (Optional): Stratified K-Fold OOF CV on train+val (leak-free)
    # ------------------------------------------------------------------
    oof_pred_total: np.ndarray | None = None
    oof_pred_std: np.ndarray | None = None
    te_kfold_pred_total: np.ndarray | None = None
    te_kfold_pred_std: np.ndarray | None = None
    fold_metrics_list: list[dict[str, Any]] = []

    if oof_folds >= 2:
        print(f"\n--- [2/2] Stratified {oof_folds}-Fold OOF CV ({model_label}, leak-free) ---")
        folds = make_stratified_folds(tv["split_ids"], tv["y_mat"][:, 0], n_folds=oof_folds, seed=seed)
        oof_pred_total = np.full(n_tv, np.nan, dtype=np.float32)
        oof_pred_std = np.full(n_tv, np.nan, dtype=np.float32)
        te_fold_preds: list[np.ndarray] = []

        for f_idx, (tr_idx, va_idx) in enumerate(folds, start=1):
            t_f = time.perf_counter()
            X_tr_f, X_va_f, X_te_f, _ = _build_features_for_split(
                tv=tv,
                te=te,
                tr_idx=tr_idx,
                va_idx=va_idx,
                feature_set=feature_set,
                add_split_feature=add_split_feature,
                stateless_tv=stateless_tv,
                stateless_te=stateless_te,
            )
            y_tr_f, t_info_f = _transform_target(tv["y_mat"][tr_idx], tv["split_ids"][tr_idx], target_transform)
            f_blocks: dict[str, np.ndarray] = {"val": X_va_f}
            if X_te_f is not None:
                f_blocks["test"] = X_te_f

            f_res = _fit_and_predict_single_target(
                X_tr=X_tr_f,
                y_tr=y_tr_f[:, 0],
                predict_blocks=f_blocks,
                backend=resolved_backend,
                model_version=model_version,
                model_path=model_path,
                device=device,
                n_estimators=n_estimators,
                fit_mode=fit_mode,
                predict_batch_size=eff_predict_bs,
                pred_stat=pred_stat,
                target_info=t_info_f,
                seed=seed + f_idx * 31,
            )
            oof_pred_total[va_idx] = f_res["val"]["pred"]
            oof_pred_std[va_idx] = f_res["val"]["std"]
            if "test" in f_res:
                te_fold_preds.append(f_res["test"]["pred"])

            rho_va_all = spearmanr_score(tv["y_mat"][va_idx, 0], f_res["val"]["pred"])
            va_is_yv = tv["split_ids"][va_idx] == 1
            rho_va_yv = (
                spearmanr_score(tv["y_mat"][va_idx[va_is_yv], 0], f_res["val"]["pred"][va_is_yv])
                if int(np.sum(va_is_yv)) >= 3
                else float("nan")
            )
            rho_te_f = (
                spearmanr_score(te["y_mat"][:, 0], f_res["test"]["pred"])
                if (has_test_labels and "test" in f_res)
                else float("nan")
            )
            fold_metrics_list.append(
                {
                    "fold": f_idx,
                    "val_spearman": rho_va_all,
                    "yolo_val_spearman": rho_va_yv,
                    "test_spearman": rho_te_f,
                    "elapsed_sec": time.perf_counter() - t_f,
                }
            )
            te_msg = f" | test_ρ={rho_te_f:.4f}" if math.isfinite(rho_te_f) else ""
            print(
                f"  Fold {f_idx}/{oof_folds}: val_ρ={rho_va_all:.4f} | unseen_val_ρ={rho_va_yv:.4f}"
                f"{te_msg} ({time.perf_counter() - t_f:.1f}s)"
            )

        if te_fold_preds:
            stacked = np.stack(te_fold_preds, axis=0)
            te_kfold_pred_total = stacked.mean(axis=0).astype(np.float32)
            te_kfold_pred_std = stacked.std(axis=0).astype(np.float32)

        np.savez_compressed(
            out_dir / "oof_predictions.npz",
            image_ids=np.array(tv["image_ids"]),
            splits=np.array(tv["splits_str"]),
            split_ids=tv["split_ids"].astype(np.int64),
            pred_loss_total=oof_pred_total.astype(np.float32),
            pred_loss_total_std=oof_pred_std.astype(np.float32),
            y_loss_total_true=tv["y_mat"][:, 0].astype(np.float32),
        )
    else:
        print("\n--- [2/2] K-Fold OOF skipped (--oof-folds 0) ---")

    # ------------------------------------------------------------------
    # Save predictions for every split + combined ALL DATA
    # ------------------------------------------------------------------
    _save_predictions_bundle(
        out_npz=out_dir / "trainval_fullfit_predictions.npz",
        out_csv=out_dir / "trainval_fullfit_predictions.csv",
        image_ids=tv["image_ids"],
        splits=tv["splits_str"],
        pred_mat=tv_pred_mat,
        pred_std=tv_total_out["std"],
        q10=tv_total_out["q10"],
        q50=tv_total_out["q50"],
        q90=tv_total_out["q90"],
        y_mat=tv["y_mat"],
    )

    test_extra_arrays: dict[str, np.ndarray] = {}
    if te_kfold_pred_total is not None and te_kfold_pred_std is not None:
        test_extra_arrays["pred_loss_total_kfold_ens"] = te_kfold_pred_total
        test_extra_arrays["pred_loss_total_kfold_std"] = te_kfold_pred_std

    if te is not None and te_pred_mat is not None:
        _save_predictions_bundle(
            out_npz=out_dir / "test_predictions.npz",
            out_csv=out_dir / "test_predictions.csv",
            image_ids=te["image_ids"],
            splits=te["splits_str"],
            pred_mat=te_pred_mat,
            pred_std=te_total_out["std"],
            q10=te_total_out["q10"],
            q50=te_total_out["q50"],
            q90=te_total_out["q90"],
            y_mat=te["y_mat"],
            extra_arrays=test_extra_arrays,
        )

    if extra is not None and ex_pred_mat is not None:
        _save_predictions_bundle(
            out_npz=out_dir / "extra_eval_predictions.npz",
            out_csv=out_dir / "extra_eval_predictions.csv",
            image_ids=extra["image_ids"],
            splits=["extra_test"] * len(extra["image_ids"]),
            pred_mat=ex_pred_mat,
            pred_std=ex_total_out["std"],
            q10=ex_total_out["q10"],
            q50=ex_total_out["q50"],
            q90=ex_total_out["q90"],
            y_mat=extra["y_mat"],
        )

    # Combine ALL data (train + val + test/pool + disjoint extra_eval)
    all_ids = list(tv["image_ids"])
    all_splits = list(tv["splits_str"])
    all_pred_mats = [tv_pred_mat]
    all_stds = [tv_total_out["std"]]
    all_q10s = [tv_total_out["q10"]]
    all_q50s = [tv_total_out["q50"]]
    all_q90s = [tv_total_out["q90"]]
    all_ymats = [tv["y_mat"]]
    seen_ids = set(all_ids)

    if te is not None and te_pred_mat is not None:
        keep_te = [i for i, img_id in enumerate(te["image_ids"]) if img_id not in seen_ids]
        if keep_te:
            all_ids.extend([te["image_ids"][i] for i in keep_te])
            all_splits.extend([te["splits_str"][i] for i in keep_te])
            all_pred_mats.append(te_pred_mat[keep_te])
            all_stds.append(te_total_out["std"][keep_te])
            all_q10s.append(te_total_out["q10"][keep_te])
            all_q50s.append(te_total_out["q50"][keep_te])
            all_q90s.append(te_total_out["q90"][keep_te])
            all_ymats.append(te["y_mat"][keep_te])
            seen_ids.update(te["image_ids"][i] for i in keep_te)

    if extra is not None and ex_pred_mat is not None:
        keep_ex = [i for i, img_id in enumerate(extra["image_ids"]) if img_id not in seen_ids]
        if keep_ex:
            all_ids.extend([extra["image_ids"][i] for i in keep_ex])
            all_splits.extend(["extra_test"] * len(keep_ex))
            all_pred_mats.append(ex_pred_mat[keep_ex])
            all_stds.append(ex_total_out["std"][keep_ex])
            all_q10s.append(ex_total_out["q10"][keep_ex])
            all_q50s.append(ex_total_out["q50"][keep_ex])
            all_q90s.append(ex_total_out["q90"][keep_ex])
            all_ymats.append(extra["y_mat"][keep_ex])

    all_pred_mat = np.concatenate(all_pred_mats, axis=0)
    all_std = np.concatenate(all_stds, axis=0)
    all_q10 = np.concatenate(all_q10s, axis=0)
    all_q50 = np.concatenate(all_q50s, axis=0)
    all_q90 = np.concatenate(all_q90s, axis=0)
    all_ymat = np.concatenate(all_ymats, axis=0)

    _save_predictions_bundle(
        out_npz=out_dir / "all_data_predictions.npz",
        out_csv=out_dir / "all_data_predictions.csv",
        image_ids=all_ids,
        splits=all_splits,
        pred_mat=all_pred_mat,
        pred_std=all_std,
        q10=all_q10,
        q50=all_q50,
        q90=all_q90,
        y_mat=all_ymat,
    )

    # ------------------------------------------------------------------
    # Generate all individual plots (matching train_loss_predictor.py)
    # ------------------------------------------------------------------
    train_mask = tv["split_ids"] == 0
    val_mask = tv["split_ids"] == 1

    ma_tv_full = plot_moving_average_sorted(
        y_true=tv["y_mat"][:, 0],
        y_pred=tv_pred_mat[:, 0],
        out_path=out_dir / "moving_average_sorted_trainval_fullfit.png",
        title_prefix=f"{model_label} Full-Fit (train+val in-sample)",
        window=ma_window,
    )
    if int(np.sum(train_mask)) >= 5:
        plot_moving_average_sorted(
            y_true=tv["y_mat"][train_mask, 0],
            y_pred=tv_pred_mat[train_mask, 0],
            out_path=out_dir / "moving_average_sorted_train_fullfit.png",
            title_prefix=f"{model_label} Full-Fit (train in-sample)",
            window=ma_window,
        )
    if int(np.sum(val_mask)) >= 5:
        plot_moving_average_sorted(
            y_true=tv["y_mat"][val_mask, 0],
            y_pred=tv_pred_mat[val_mask, 0],
            out_path=out_dir / "moving_average_sorted_val_fullfit.png",
            title_prefix=f"{model_label} Full-Fit (val in-sample)",
            window=min(ma_window, 15) if ma_window else max(5, int(np.sum(val_mask)) // 6),
        )

    ma_oof_stats: dict[str, float] = {}
    oof_rho_total = float("nan")
    oof_rho_val = float("nan")
    oof_ndcg_val = float("nan")
    if oof_pred_total is not None:
        valid_oof = np.isfinite(oof_pred_total)
        oof_rho_total = spearmanr_score(tv["y_mat"][valid_oof, 0], oof_pred_total[valid_oof])
        ma_oof_stats = plot_moving_average_sorted(
            y_true=tv["y_mat"][valid_oof, 0],
            y_pred=oof_pred_total[valid_oof],
            out_path=out_dir / "moving_average_sorted_oof.png",
            title_prefix=f"{model_label} Out-Of-Fold (train+val)",
            window=ma_window,
        )
        yv_mask = valid_oof & val_mask
        if int(np.sum(yv_mask)) >= 5:
            oof_rho_val = spearmanr_score(tv["y_mat"][yv_mask, 0], oof_pred_total[yv_mask])
            oof_ndcg_val = ndcg_at_frac(tv["y_mat"][yv_mask, 0], oof_pred_total[yv_mask], frac=0.20)
            plot_moving_average_sorted(
                y_true=tv["y_mat"][yv_mask, 0],
                y_pred=oof_pred_total[yv_mask],
                out_path=out_dir / "moving_average_sorted_yolo_val.png",
                title_prefix=f"{model_label} OOF — RF-DETR Val (images non vues)",
                window=min(ma_window, 15) if ma_window else max(5, int(np.sum(yv_mask)) // 6),
            )

    test_summary: dict[str, Any] | None = None
    if te is not None and te_pred_mat is not None:
        test_summary = {
            "num_test_images": n_te,
            "predictions_npz": str((out_dir / "test_predictions.npz").resolve()),
            "predictions_csv": str((out_dir / "test_predictions.csv").resolve()),
        }
        if has_test_labels:
            te_metrics = compute_prediction_metrics(
                y_true=te["y_mat"][:, 0],
                y_pred=te_pred_mat[:, 0],
                y_true_mat=te["y_mat"],
                y_pred_mat=te_pred_mat,
                img_precision=te.get("img_precision_at_025"),
                img_f1=te.get("img_f1_at_025"),
            )
            ma_te_stats = plot_moving_average_sorted(
                y_true=te["y_mat"][:, 0],
                y_pred=te_pred_mat[:, 0],
                out_path=out_dir / "moving_average_sorted_test.png",
                title_prefix=f"{model_label} Full-Fit — Test / Pool",
                window=ma_window,
            )
            test_summary.update(te_metrics)
            test_summary["moving_average_stats"] = ma_te_stats
            if te_kfold_pred_total is not None:
                test_summary["kfold_ensemble"] = compute_prediction_metrics(
                    y_true=te["y_mat"][:, 0],
                    y_pred=te_kfold_pred_total,
                    img_precision=te.get("img_precision_at_025"),
                    img_f1=te.get("img_f1_at_025"),
                )

    extra_summary: dict[str, Any] | None = None
    if extra is not None and ex_pred_mat is not None and has_extra_labels:
        extra_summary = compute_prediction_metrics(
            y_true=extra["y_mat"][:, 0],
            y_pred=ex_pred_mat[:, 0],
            y_true_mat=extra["y_mat"],
            y_pred_mat=ex_pred_mat,
            img_precision=extra.get("img_precision_at_025"),
            img_f1=extra.get("img_f1_at_025"),
        )
        plot_moving_average_sorted(
            y_true=extra["y_mat"][:, 0],
            y_pred=ex_pred_mat[:, 0],
            out_path=out_dir / "moving_average_sorted_extra_eval.png",
            title_prefix=f"{model_label} Full-Fit — Frozen Test Eval",
            window=ma_window,
        )

    ma_all_stats = plot_all_data_moving_average(
        y_true=all_ymat[:, 0],
        y_pred=all_pred_mat[:, 0],
        splits=all_splits,
        out_path=out_dir / "moving_average_sorted_all_data.png",
        title_prefix=f"{model_label} Full-Fit — Toutes les données",
        window=ma_window,
    )

    plot_tabpfn_fits_overview(
        tv_y=tv["y_mat"][:, 0],
        tv_splits=tv["split_ids"],
        tv_full_pred=tv_pred_mat[:, 0],
        tv_oof_pred=oof_pred_total,
        te_y=te["y_mat"][:, 0] if (te is not None and has_test_labels) else None,
        te_full_pred=te_pred_mat[:, 0] if te_pred_mat is not None else None,
        te_q10=te_total_out.get("q10") if te_total_out else None,
        te_q90=te_total_out.get("q90") if te_total_out else None,
        te_kfold_pred=te_kfold_pred_total,
        out_path=out_dir / "tabpfn_fits_overview.png",
        model_label=model_label,
        window=ma_window,
    )

    tv_full_metrics = compute_prediction_metrics(
        y_true=tv["y_mat"][:, 0],
        y_pred=tv_pred_mat[:, 0],
        y_true_mat=tv["y_mat"],
        y_pred_mat=tv_pred_mat,
    )
    all_data_metrics = compute_prediction_metrics(
        y_true=all_ymat[:, 0],
        y_pred=all_pred_mat[:, 0],
    )

    elapsed_total = time.perf_counter() - t0
    summary: dict[str, Any] = {
        "model": f"TabPFNRegressor({model_version}, backend={resolved_backend})",
        "backend": resolved_backend,
        "model_version": model_version,
        "model_path": model_path,
        "feature_set": feature_set,
        "num_features": len(feat_names_used),
        "target_transform": target_transform,
        "pred_stat": pred_stat,
        "add_split_feature": add_split_feature,
        "predict_sublosses": predict_sublosses,
        "n_estimators": n_estimators,
        "fit_mode": fit_mode,
        "oof_folds": oof_folds,
        "seed": seed,
        "device": device,
        "elapsed_sec": elapsed_total,
        "trainval_npz": str(trainval_npz.resolve()),
        "test_npz": str(test_npz.resolve()) if test_npz is not None else None,
        "extra_eval_npz": str(extra_eval_npz.resolve()) if extra_eval_npz is not None else None,
        "out_dir": str(out_dir.resolve()),
        "fullfit_trainval": tv_full_metrics,
        "fullfit_trainval_moving_average": ma_tv_full,
        "oof_spearman": {
            "total": oof_rho_total,
            "yolo_val_only": oof_rho_val,
            "yolo_val_ndcg20": oof_ndcg_val,
        },
        "oof_moving_average_stats": ma_oof_stats,
        "fold_metrics": fold_metrics_list,
        "test_evaluation": test_summary,
        "extra_eval_evaluation": extra_summary,
        "all_data_evaluation": all_data_metrics,
        "all_data_moving_average": ma_all_stats,
    }
    (out_dir / "history_and_metrics.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )

    print(f"\n=== {model_label} Summary (elapsed {elapsed_total:.1f}s) ===")
    print(
        f"Full-Fit train+val (in-sample): Spearman ρ={tv_full_metrics.get('spearman_total', float('nan')):.4f} "
        f"| NDCG@20%={tv_full_metrics.get('ndcg20_total', float('nan')):.4f}"
    )
    if oof_folds >= 2:
        print(
            f"OOF {oof_folds}-Fold (train+val):       Spearman ρ={oof_rho_total:.4f} "
            f"| Unseen Val ρ={oof_rho_val:.4f} | Unseen Val NDCG@20%={oof_ndcg_val:.4f}"
        )
    if test_summary and "spearman_total" in test_summary:
        print(
            f"Test/Pool Full-Fit:             Spearman ρ={test_summary['spearman_total']:.4f} "
            f"| Kendall τ={test_summary['kendall_total']:.4f} "
            f"| Pearson r={test_summary['pearson_total']:.4f} "
            f"| NDCG@20%={test_summary['ndcg20_total']:.4f}"
        )
        print(
            f"Test/Pool Upper-Tail Capture:   Top-10%={test_summary['top10_oracle_capture_ratio']*100:.1f}% "
            f"(lift={test_summary['top10_lift']:.2f}x) | "
            f"Top-20%={test_summary['top20_oracle_capture_ratio']*100:.1f}% | "
            f"Top-100 mean_loss={test_summary['top100_mean_true_loss']:.3f} "
            f"({test_summary['top100_oracle_capture_ratio']*100:.1f}%)"
        )
        if "kfold_ensemble" in test_summary:
            ke = test_summary["kfold_ensemble"]
            print(
                f"Test/Pool {oof_folds}-Fold Ensemble:     Spearman ρ={ke['spearman_total']:.4f} "
                f"| NDCG@20%={ke['ndcg20_total']:.4f} | Top-100 mean_loss={ke['top100_mean_true_loss']:.3f}"
            )
    if extra_summary and "spearman_total" in extra_summary:
        print(
            f"Extra Frozen Test Full-Fit:     Spearman ρ={extra_summary['spearman_total']:.4f} "
            f"| NDCG@20%={extra_summary['ndcg20_total']:.4f}"
        )
    print(
        f"All Data Combined (N={len(all_ids)}):     Spearman ρ={all_data_metrics.get('spearman_total', float('nan')):.4f}"
    )
    print(f"Outputs & plots saved in:       {out_dir.resolve()}")

    if not disable_metrics_csv:
        csv_target = metrics_csv if metrics_csv is not None else DEFAULT_METRICS_CSV
        predictor_row: dict[str, Any] = {
            "predictor_oof_spearman_total": oof_rho_total,
            "predictor_oof_spearman_box": float("nan"),
            "predictor_oof_spearman_cls": float("nan"),
            "predictor_oof_spearman_dfl": float("nan"),
            "predictor_oof_spearman_yolo_val": oof_rho_val,
            "predictor_oof_ndcg20_yolo_val": oof_ndcg_val,
        }
        if test_summary and "spearman_total" in test_summary:
            t50 = test_summary["top50"]
            t100 = test_summary["top100"]
            t200 = test_summary["top200"]
            t500 = test_summary["top500"]
            predictor_row.update(
                {
                    "predictor_test_spearman_total": test_summary["spearman_total"],
                    "predictor_test_spearman_box": test_summary.get("spearman_box", float("nan")),
                    "predictor_test_spearman_cls": test_summary.get("spearman_cls", float("nan")),
                    "predictor_test_spearman_dfl": test_summary.get("spearman_dfl", float("nan")),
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

    if compare_dir is not None:
        comp_out = compare_out_dir if compare_out_dir is not None else (out_dir / "comparison_vs_dl")
        summary["comparison"] = generate_comparison_suite(
            dl_dir=compare_dir,
            tabpfn_dir=out_dir,
            compare_out_dir=comp_out,
            window=ma_window,
            tab_label=f"{model_label} (Full-Fit train+val)",
        )

    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Train TabPFN 3.5 Loss Predictor (full-fit on train+val + optional K-fold OOF), "
            "predict on all extracted splits, plot Moving Average / Gain Curves, and compare to train_loss_predictor.py."
        )
    )
    parser.add_argument(
        "--trainval-npz",
        type=Path,
        default=Path("data_bench_al/al_features_rf_detr_trainval.npz"),
        help="Input .npz with train+val extracted features & losses",
    )
    parser.add_argument(
        "--test-npz",
        type=Path,
        default=Path("data_bench_al/al_features_rf_detr_pool.npz"),
        help="Primary test/pool .npz to predict & evaluate (set 'none' to disable)",
    )
    parser.add_argument(
        "--extra-eval-npz",
        type=Path,
        default=None,
        help="Optional additional test .npz (e.g. frozen al_features_rf_detr_test_eval.npz)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("runs/rf_detr/loss_predictor_tabpfn"),
        help="Output directory for TabPFN predictions, JSON metrics and plots",
    )
    parser.add_argument(
        "--backend",
        type=str,
        default="local",
        choices=("local", "client", "auto"),
        help="TabPFN backend: local (tabpfn GPU/CPU, default) | client (tabpfn-client API) | auto",
    )
    parser.add_argument(
        "--tabpfn-token",
        type=str,
        default=None,
        help="Optional PriorLabs access token for tabpfn-client (otherwise reads TABPFN_TOKEN env or cache)",
    )
    parser.add_argument(
        "--interactive-login",
        action="store_true",
        help="Run tabpfn_client.interactive_login() if no valid token is cached",
    )
    parser.add_argument(
        "--model-version",
        type=str,
        default="v3.5",
        choices=("v3.5", "v3.5-fast", "v3", "v2.6", "v2.5", "v4"),
        help="TabPFN model version (default: v3.5)",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=None,
        help="Optional explicit model_path (e.g. 'v3.5_default' for client or .safetensors path for local)",
    )
    parser.add_argument(
        "--feature-set",
        type=str,
        default="ultra",
        choices=("ultra", "raw", "raw_only", "mono42"),
        help="Feature representation: ultra (Ultra-V2+class_conf, default) | raw (X_tabular+class_conf) | raw_only | mono42",
    )
    parser.add_argument(
        "--target-transform",
        type=str,
        default="raw",
        choices=("raw", "log1p", "intra_split_z"),
        help="Target transform before fitting TabPFN: raw (default) | log1p | intra_split_z",
    )
    parser.add_argument(
        "--pred-stat",
        type=str,
        default="mean",
        choices=("mean", "median"),
        help="Point summary extracted from TabPFN predictive distribution: mean (default) | median",
    )
    parser.add_argument(
        "--add-split-feature",
        action="store_true",
        help="Add binary indicator is_unseen_split (0=train, 1=val/pool/test) to model train-vs-unseen shift",
    )
    parser.add_argument(
        "--predict-sublosses",
        action="store_true",
        help="Also fit TabPFN on box, cls, and giou sub-losses (4x fits on full-fit; off by default for speed)",
    )
    parser.add_argument(
        "--n-estimators",
        type=str,
        default="auto",
        help="Number of TabPFN ensemble forward passes ('auto' or integer, e.g. 4 or 8)",
    )
    parser.add_argument(
        "--fit-mode",
        type=str,
        default="fit_preprocessors",
        choices=("low_memory", "fit_preprocessors", "fit_with_cache"),
        help="TabPFN fit_mode (default: fit_preprocessors, safe for 8 GB VRAM)",
    )
    parser.add_argument(
        "--predict-batch-size",
        type=int,
        default=None,
        help="Chunk size for predict() (default: 0 for tabpfn-client parallel server chunking, 1024 for local GPU)",
    )
    parser.add_argument(
        "--oof-folds",
        type=int,
        default=0,
        help="Optional stratified K-folds for leak-free OOF diagnostics on train+val (default: 0 = full-fit only on 100%% train+val)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--ma-window", type=int, default=None, help="Sliding moving-average window (default: auto)")
    parser.add_argument("--device", type=str, default="auto", help="Device: auto | cuda | cuda:0 | cpu (default: auto)")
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
    parser.add_argument(
        "--compare-dir",
        type=Path,
        default=None,
        help="Output directory of train_loss_predictor.py to generate direct comparison plots against",
    )
    parser.add_argument(
        "--compare-out-dir",
        type=Path,
        default=None,
        help="Directory for comparison plots/tables (default: <out-dir>/comparison_vs_dl)",
    )
    parser.add_argument(
        "--compare-only",
        action="store_true",
        help="Skip TabPFN training and only build comparison plots from existing --out-dir and --compare-dir",
    )
    args = parser.parse_args()

    if args.compare_only:
        if args.compare_dir is None:
            raise ValueError("--compare-only requires --compare-dir pointing to train_loss_predictor.py outputs.")
        comp_out = args.compare_out_dir if args.compare_out_dir is not None else (args.out_dir / "comparison_vs_dl")
        generate_comparison_suite(
            dl_dir=args.compare_dir,
            tabpfn_dir=args.out_dir,
            compare_out_dir=comp_out,
            window=args.ma_window,
            tab_label=f"TabPFN {args.model_version} (Full-Fit train+val)",
        )
        return

    test_npz: Path | None = args.test_npz
    if test_npz is not None and str(test_npz).lower() in ("none", ""):
        test_npz = None

    train_and_evaluate_tabpfn(
        trainval_npz=args.trainval_npz,
        out_dir=args.out_dir,
        test_npz=test_npz,
        extra_eval_npz=args.extra_eval_npz,
        backend=args.backend,
        tabpfn_token=args.tabpfn_token,
        interactive_login=args.interactive_login,
        model_version=args.model_version,
        model_path=args.model_path,
        feature_set=args.feature_set,
        target_transform=args.target_transform,
        pred_stat=args.pred_stat,
        add_split_feature=args.add_split_feature,
        predict_sublosses=args.predict_sublosses,
        n_estimators=args.n_estimators,
        fit_mode=args.fit_mode,
        predict_batch_size=args.predict_batch_size,
        oof_folds=args.oof_folds,
        seed=args.seed,
        ma_window=args.ma_window,
        device_str=args.device,
        compare_dir=args.compare_dir,
        compare_out_dir=args.compare_out_dir,
        metrics_csv=args.metrics_csv,
        disable_metrics_csv=args.no_metrics_csv,
    )


if __name__ == "__main__":
    main()

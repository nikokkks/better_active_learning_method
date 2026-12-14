#!/usr/bin/env python3
"""Production Right-Tail Loss Predictor: ENS_Tail3_LSE15 on 382 Champion Features (ABCGFH + sharpD).

Integrates our #1 verified Active Learning feature set & right-tail model architecture directly
into the RF-DETR Active Learning pipeline:

  1. Features (382 total, 100% inference-time & label-free — zero target leakage):
     - 263 Ultra-V2 + per-class confidence features (100% of existing features preserved)
     - 84 Unified GPU Literature V3 features (Families A 15 + B 25 + C 16 + G 28:
       High-Res 512px TTA, 512px Mirror, 320px Scale-Cliff, SAHI 2x2 Tiling, LAAL Noise/Photo,
       ViT Half-Patch Shift, 5-View BALD MI, Box-Edge Alignment, Clutter, NMS & DETR Competition)
     - 13 Sharp Embedding Manifold OOD features (sharpD: ASH, ReAct, Hoyer, ViM, RMD, LID, Norms)
     - 12 Unsupervised Calibrated Physics / PPAL / Upper-Tail interactions (Family F, zero Family E)
     - 10 8-View Multi-Scale SetCriterion & FN-Risk composite interactions (Family H)

  2. Right-Tail 3-Paradigm Full-Fit Ensemble (`ENS_Tail3_LSE15`):
     - TabM + PLR (`Tweedie Deviance p=1.5` + `0.20 * LambdaNDCG(y^2)` + `is_unseen_split` + SWA,
       8 seeds x K=32 heads = 256 heads, RobustScaler, colsample=0.75)
     - TabPFN v3.5 Full-Fit (`is_unseen_split` + `val x 3` oversampling, local GPU offline checkpoint)
     - LightGBM (`objective="gamma"` + `is_unseen_split` + `val x 4`, 5 seeds)
     - Fused via `LogSumExp(beta=1.5)` on per-paradigm standardized scores, then affinely mapped
       onto the unseen-regime RF-DETR loss scale (strictly monotonic: 100% rank-preserving) with
       inter-paradigm epistemic disagreement as `pred_loss_total_std` for UCB acquisition.

Outputs 100% pipeline-compatible `test_predictions.npz` (`allow_pickle=False` clean),
`test_predictions.csv`, `oof_predictions.npz`, `history_and_metrics.json`, 3 diagnostic plots,
and updates `--metrics-csv` automatically.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from benchmark_right_tail_models import (  # noqa: E402
    SHARP_D_NAMES,
    _gamma_tweedie_loss_1d,
    _lambda_ndcg_pow_loss_1d,
    _zscore,
    compute_tail_metrics,
    fuse_models,
)
from extract_literature_v3_gpu import FAMILY_G_NAMES  # noqa: E402
from literature_features_v3 import (  # noqa: E402
    FAMILY_A_NAMES,
    FAMILY_B_NAMES,
    FAMILY_C_NAMES,
    _select_cols,
    build_family_d,
    build_family_f,
)
from metrics_logger import (  # noqa: E402
    DEFAULT_METRICS_CSV,
    update_or_append_predictor_metrics,
)
from plot_pred_vs_true_loss import plot_pred_vs_true_loss_highlight  # noqa: E402
from shift_proof_models import (  # noqa: E402
    build_stateless_features,
    build_ultra_features_per_fold,
)
from train_loss_predictor import (  # noqa: E402
    load_al_npz,
    moving_average_and_std,
    plot_moving_average_sorted,
)
from train_loss_predictor_tabm import (  # noqa: E402
    TabMPLRModel,
    _fit_transform_fold,
)
from train_loss_predictor_tabpfn import (  # noqa: E402
    Q90_Q10_TO_STD,
    _build_tabpfn_regressor,
    _predict_tabpfn_chunked,
    _reindex_extra_dataset,
    _sanitize_matrix,
    compute_prediction_metrics,
)

DEFAULT_TABPFN_LOCAL_CKPT = Path("/home/nicolas/.cache/tabpfn/tabpfn-v3.5-20260909.safetensors")
EPS = 1e-8


# ---------------------------------------------------------------------------
# Companion GPU Feature Discovery, Alignment & Family H Builder
# ---------------------------------------------------------------------------


def _infer_split_suffix(npz_path: Path) -> str:
    stem = npz_path.stem
    if stem.startswith("al_features_rf_detr_"):
        return stem[len("al_features_rf_detr_") :]
    return stem


def _align_gpu_npz_to_ids(
    npz_path: Path,
    target_ids: list[str],
    target_splits: list[str],
) -> tuple[np.ndarray, list[str]]:
    """Load GPU extra features .npz and align rows strictly by (split, image_id)."""
    try:
        d = np.load(npz_path, allow_pickle=False)
    except ValueError:
        d = np.load(npz_path, allow_pickle=True)
    X = np.nan_to_num(np.asarray(d["X_extra"], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    fnames = [str(x) for x in d["feature_names"].tolist()]
    src_ids = [str(x) for x in d["image_ids"].tolist()]
    src_splits = [str(x) for x in d["splits"].tolist()] if "splits" in d else [""] * len(src_ids)

    if len(src_ids) == len(target_ids) and src_ids == target_ids and src_splits == target_splits:
        return X, fnames

    key_to_row = {(sp, iid): i for i, (sp, iid) in enumerate(zip(src_splits, src_ids))}
    id_to_row = {iid: i for i, iid in enumerate(src_ids)}
    rows = []
    for sp, iid in zip(target_splits, target_ids):
        r = key_to_row.get((sp, iid))
        if r is None:
            r = id_to_row.get(iid)
        if r is None:
            raise KeyError(
                f"Companion GPU feature file {npz_path} is missing sample ({sp}, {iid}). "
                f"Re-run extract_literature_v3_gpu.py for this split."
            )
        rows.append(r)
    return X[np.asarray(rows, dtype=np.int64)], fnames


def _load_companion_gpu_features(
    ref_npz: Path,
    target_ids: list[str],
    target_splits: list[str],
    explicit_lit_npz: Path | None = None,
) -> tuple[np.ndarray | None, list[str]]:
    """Load 84 unified GPU v3 features (or fallback to legacy lit_extra + lit_sahi pair)."""
    if explicit_lit_npz is not None:
        if not explicit_lit_npz.is_file():
            raise FileNotFoundError(f"Explicit literature GPU feature file not found: {explicit_lit_npz}")
        return _align_gpu_npz_to_ids(explicit_lit_npz, target_ids, target_splits)

    suffix = _infer_split_suffix(ref_npz)
    parent = ref_npz.parent

    # 1. Preferred: unified single-pass 84-feature cache
    unified_p = parent / f"lit_v3_gpu_features_{suffix}.npz"
    if unified_p.is_file():
        return _align_gpu_npz_to_ids(unified_p, target_ids, target_splits)

    # 2. Backwards-compatible fallback: legacy split caches (lit_extra 56 + lit_sahi 28)
    extra_p = parent / f"lit_extra_features_{suffix}.npz"
    sahi_p = parent / f"lit_sahi_features_{suffix}.npz"
    if extra_p.is_file() and sahi_p.is_file():
        X_abc, n_abc = _align_gpu_npz_to_ids(extra_p, target_ids, target_splits)
        X_g, n_g = _align_gpu_npz_to_ids(sahi_p, target_ids, target_splits)
        return np.concatenate([X_abc, X_g], axis=1).astype(np.float32), n_abc + n_g

    if extra_p.is_file():
        return _align_gpu_npz_to_ids(extra_p, target_ids, target_splits)

    return None, []


def _build_family_h(
    X_tab: np.ndarray,
    raw_fn: list[str],
    X_gpu: np.ndarray,
    gpu_names: list[str],
) -> tuple[np.ndarray, list[str]]:
    """Build Family H (10 strictly unsupervised 8-view multi-scale & SetCriterion interactions)."""
    def _c(X: np.ndarray, ns: list[str], k: str) -> np.ndarray:
        if k in ns:
            return np.nan_to_num(X[:, ns.index(k)], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        return np.zeros(X.shape[0], dtype=np.float32)

    inv_obj = _c(X_tab, raw_fn, "rf_inv_soft_obj_count")
    fe_base = _c(X_tab, raw_fn, "rf_free_energy_cw")
    iabce_base = _c(X_tab, raw_fn, "rf_final_exp_iabce")
    l1_st = _c(X_tab, raw_fn, "rf_l1_sum_stages_cw")
    giou_st = _c(X_tab, raw_fn, "rf_giou_sum_stages_cw")
    flip_giou = _c(X_tab, raw_fn, "tta_rf_final_giou_instab_cw")
    flip_l1 = _c(X_tab, raw_fn, "tta_rf_final_box_l1_cw")
    sc_giou = _c(X_tab, raw_fn, "tta_scale_final_giou_instab_cw")
    sc_l1 = _c(X_tab, raw_fn, "tta_scale_final_box_l1_cw")

    hi_fe = _c(X_gpu, gpu_names, "lit_hi_free_energy_cw")
    hi_iabce = _c(X_gpu, gpu_names, "lit_hi_expected_iabce")
    hi_giou = _c(X_gpu, gpu_names, "lit_hi_giou_instab_cw")
    hi_l1 = _c(X_gpu, gpu_names, "lit_hi_box_l1_cw")
    hi_unm = _c(X_gpu, gpu_names, "lit_hi_unmatched_prob_sum")
    n_fe = _c(X_gpu, gpu_names, "lit_noise_free_energy_cw")
    n_iabce = _c(X_gpu, gpu_names, "lit_noise_expected_iabce")
    n_giou = _c(X_gpu, gpu_names, "lit_noise_giou_instab_cw")
    n_l1 = _c(X_gpu, gpu_names, "lit_noise_box_l1_cw")
    sh_iabce = _c(X_gpu, gpu_names, "lit_shift_expected_iabce")
    sh_giou = _c(X_gpu, gpu_names, "lit_shift_giou_instab_cw")
    sh_l1 = _c(X_gpu, gpu_names, "lit_shift_box_l1_cw")
    mv_std = _c(X_gpu, gpu_names, "lit_mv_box_coord_std_cw")

    sahi_fe = _c(X_gpu, gpu_names, "lit_sahi_free_energy_cw")
    sahi_iabce = _c(X_gpu, gpu_names, "lit_sahi_expected_iabce")
    sahi_giou = _c(X_gpu, gpu_names, "lit_sahi_giou_instab_cw")
    sahi_l1 = _c(X_gpu, gpu_names, "lit_sahi_box_l1_cw")
    sahi_unm = _c(X_gpu, gpu_names, "lit_sahi_unmatched_prob_sum")
    sahi_unm_sm = _c(X_gpu, gpu_names, "lit_sahi_unmatched_small_prob_sum")
    hif_fe = _c(X_gpu, gpu_names, "lit_hi512_flip_free_energy_cw")
    hif_iabce = _c(X_gpu, gpu_names, "lit_hi512_flip_expected_iabce")
    hif_giou = _c(X_gpu, gpu_names, "lit_hi512_flip_giou_instab_cw")
    hif_l1 = _c(X_gpu, gpu_names, "lit_hi512_flip_box_l1_cw")
    lo_fe = _c(X_gpu, gpu_names, "lit_lo320_free_energy_cw")
    lo_iabce = _c(X_gpu, gpu_names, "lit_lo320_expected_iabce")
    lo_giou = _c(X_gpu, gpu_names, "lit_lo320_giou_instab_cw")
    lo_l1 = _c(X_gpu, gpu_names, "lit_lo320_box_l1_cw")

    fe_8v = (fe_base + hi_fe + hif_fe + n_fe + lo_fe + sahi_fe) / 6.0
    iabce_8v = (iabce_base + hi_iabce + hif_iabce + n_iabce + sh_iabce + lo_iabce + sahi_iabce) / 7.0
    giou_all = (flip_giou + sc_giou + hi_giou + hif_giou + n_giou + sh_giou + lo_giou + sahi_giou) / 8.0
    l1_all = (flip_l1 + sc_l1 + hi_l1 + hif_l1 + n_l1 + sh_l1 + lo_l1 + sahi_l1) / 8.0
    fn_ms = hi_unm + sahi_unm + sahi_unm_sm
    sc_8v = (
        5.0 * (l1_st + 2.5 * l1_all + 2.0 * mv_std)
        + 2.0 * (giou_st + 2.0 * giou_all)
        + 2.0 * iabce_8v
        + fe_8v
        + 0.4 * fn_ms
    )

    hd = {
        "lit_v2_8view_free_energy_mean": fe_8v,
        "lit_v2_8view_iabce_mean": iabce_8v,
        "lit_v2_8view_giou_instab_mean": giou_all,
        "lit_v2_8view_box_l1_mean": l1_all,
        "lit_v2_fn_multiscale_mass": fn_ms,
        "lit_v2_setcrit_8view_proxy": sc_8v,
        "lit_v2_tail_exp_8view_fe": np.exp(0.28 * np.clip(fe_8v, -6.0, 6.0)) * (1.0 + giou_all),
        "lit_v2_sahi_unmatched_x_inv_obj": sahi_unm * inv_obj,
        "lit_v2_hi512_mean_fe": 0.5 * (hi_fe + hif_fe),
        "lit_v2_hi512_mean_iabce": 0.5 * (hi_iabce + hif_iabce),
    }
    hn = list(hd.keys())
    mat = np.nan_to_num(np.stack([hd[k] for k in hn], axis=1), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return mat, hn


def build_champion_feature_matrices(
    trainval_npz: Path,
    test_npz: Path | None,
    extra_eval_npz: Path | None,
    use_lit_v3: bool = True,
    trainval_lit_npz: Path | None = None,
    test_lit_npz: Path | None = None,
    extra_lit_npz: Path | None = None,
) -> dict[str, Any]:
    """Assemble exact 382 ABCGFH+sharpD feature matrices (or graceful 288 fallback if GPU cache absent)."""
    tv = load_al_npz(trainval_npz)
    raw_fn = list(tv["feature_names"])

    te = _reindex_extra_dataset(raw_fn, load_al_npz(test_npz)) if test_npz is not None else None
    ex = _reindex_extra_dataset(raw_fn, load_al_npz(extra_eval_npz)) if extra_eval_npz is not None else None

    def _load_raw_dict(p: Path, aligned_ds: dict[str, Any]) -> dict[str, Any]:
        try:
            d = {k: v for k, v in np.load(p, allow_pickle=False).items()}
        except ValueError:
            d = {k: v for k, v in np.load(p, allow_pickle=True).items()}
        d["X_tabular"] = aligned_ds["X_tabular"]
        d["feature_names"] = np.asarray(aligned_ds["feature_names"])
        return d

    tv_raw = _load_raw_dict(trainval_npz, tv)
    extra_raw_list: list[dict[str, Any]] = []
    if te is not None and test_npz is not None:
        extra_raw_list.append(_load_raw_dict(test_npz, te))
    if ex is not None and extra_eval_npz is not None:
        extra_raw_list.append(_load_raw_dict(extra_eval_npz, ex))

    # 1. Baseline 263 Ultra-V2 + class_max_conf features (100% of original features preserved!)
    st_tv = build_stateless_features(tv)
    tr_idx = np.arange(tv["X_tabular"].shape[0], dtype=np.int64)
    va_dummy = tr_idx[: min(2, len(tr_idx))]

    cls_names = [f"cls_max_conf_{c}" for c in range(tv["class_max_conf"].shape[1])]
    if te is not None:
        st_te = build_stateless_features(te)
        X_tv_u, _, X_te_u, u_names = build_ultra_features_per_fold(tv, te, tr_idx, va_dummy, st_tv, st_te)
    else:
        X_tv_u, _, _, u_names = build_ultra_features_per_fold(tv, tv, tr_idx, va_dummy, st_tv, st_tv)
        X_te_u = None

    if ex is not None:
        st_ex = build_stateless_features(ex)
        _, _, X_ex_u, _ = build_ultra_features_per_fold(tv, ex, tr_idx, va_dummy, st_tv, st_ex)
    else:
        X_ex_u = None

    X_tv_parts: list[np.ndarray] = [np.concatenate([X_tv_u, tv["class_max_conf"]], axis=1).astype(np.float32)]
    X_te_parts: list[np.ndarray] = (
        [np.concatenate([X_te_u, te["class_max_conf"]], axis=1).astype(np.float32)]
        if (te is not None and X_te_u is not None)
        else []
    )
    X_ex_parts: list[np.ndarray] = (
        [np.concatenate([X_ex_u, ex["class_max_conf"]], axis=1).astype(np.float32)]
        if (ex is not None and X_ex_u is not None)
        else []
    )
    feat_names: list[str] = u_names + cls_names

    # 2. Companion GPU V3 Features (A 15 + B 25 + C 16 + G 28 = 84) + F (12) + H (10)
    gpu_tv_X: np.ndarray | None = None
    gpu_te_X: np.ndarray | None = None
    gpu_ex_X: np.ndarray | None = None
    gpu_names: list[str] = []

    if use_lit_v3:
        gpu_tv_X, gpu_names = _load_companion_gpu_features(
            trainval_npz, tv["image_ids"], tv["splits_str"], explicit_lit_npz=trainval_lit_npz
        )
        if gpu_tv_X is not None and te is not None and test_npz is not None:
            gpu_te_X, g_te_n = _load_companion_gpu_features(
                test_npz, te["image_ids"], te["splits_str"], explicit_lit_npz=test_lit_npz
            )
            if gpu_te_X is None:
                print(
                    f"[warn] Companion GPU features found for trainval but NOT for {test_npz.name}; "
                    f"falling back to Ultra-V2 + sharpD + F (no GPU A/B/C/G/H).",
                    flush=True,
                )
                gpu_tv_X = None
            elif g_te_n != gpu_names:
                gpu_te_X, _ = _select_cols(gpu_te_X, g_te_n, gpu_names)
        if gpu_tv_X is not None and ex is not None and extra_eval_npz is not None:
            gpu_ex_X, g_ex_n = _load_companion_gpu_features(
                extra_eval_npz, ex["image_ids"], ex["splits_str"], explicit_lit_npz=extra_lit_npz
            )
            if gpu_ex_X is None:
                print(
                    f"[warn] Companion GPU features missing for extra eval {extra_eval_npz.name}; "
                    f"extra eval will be skipped.",
                    flush=True,
                )
                ex = None
                X_ex_parts = []
                extra_raw_list = extra_raw_list[:1] if te is not None else []
            elif g_ex_n != gpu_names:
                gpu_ex_X, _ = _select_cols(gpu_ex_X, g_ex_n, gpu_names)

    has_gpu_abc = gpu_tv_X is not None and all(c in gpu_names for c in FAMILY_A_NAMES[:3])
    has_gpu_g = gpu_tv_X is not None and all(c in gpu_names for c in FAMILY_G_NAMES[:3])

    if has_gpu_abc and gpu_tv_X is not None:
        abc_cols = FAMILY_A_NAMES + FAMILY_B_NAMES + FAMILY_C_NAMES
        tv_abc, n_abc = _select_cols(gpu_tv_X, gpu_names, abc_cols)
        X_tv_parts.append(tv_abc)
        if te is not None and gpu_te_X is not None:
            X_te_parts.append(_select_cols(gpu_te_X, gpu_names, abc_cols)[0])
        if ex is not None and gpu_ex_X is not None:
            X_ex_parts.append(_select_cols(gpu_ex_X, gpu_names, abc_cols)[0])
        feat_names.extend(n_abc)

    # Family F (12 strictly unsupervised interactions; zero Family E)
    tv_f, n_f = build_family_f(tv["X_tabular"], raw_fn, gpu_tv_X, gpu_names if has_gpu_abc else None, None, None)
    X_tv_parts.append(tv_f)
    if te is not None:
        X_te_parts.append(
            build_family_f(te["X_tabular"], raw_fn, gpu_te_X, gpu_names if has_gpu_abc else None, None, None)[0]
        )
    if ex is not None:
        X_ex_parts.append(
            build_family_f(ex["X_tabular"], raw_fn, gpu_ex_X, gpu_names if has_gpu_abc else None, None, None)[0]
        )
    feat_names.extend(n_f)

    if has_gpu_g and gpu_tv_X is not None:
        tv_g, n_g = _select_cols(gpu_tv_X, gpu_names, FAMILY_G_NAMES)
        X_tv_parts.append(tv_g)
        if te is not None and gpu_te_X is not None:
            X_te_parts.append(_select_cols(gpu_te_X, gpu_names, FAMILY_G_NAMES)[0])
        if ex is not None and gpu_ex_X is not None:
            X_ex_parts.append(_select_cols(gpu_ex_X, gpu_names, FAMILY_G_NAMES)[0])
        feat_names.extend(n_g)

        tv_h, n_h = _build_family_h(tv["X_tabular"], raw_fn, gpu_tv_X, gpu_names)
        X_tv_parts.append(tv_h)
        if te is not None and gpu_te_X is not None:
            X_te_parts.append(_build_family_h(te["X_tabular"], raw_fn, gpu_te_X, gpu_names)[0])
        if ex is not None and gpu_ex_X is not None:
            X_ex_parts.append(_build_family_h(ex["X_tabular"], raw_fn, gpu_ex_X, gpu_names)[0])
        feat_names.extend(n_h)

    # 3. sharpD (13 strictly unsupervised deep embedding manifold OOD features)
    d_mats, fam_d_names = build_family_d(tv_raw, extra_raw_list, tr_idx)
    sd_tv, sd_names = _select_cols(d_mats[0], fam_d_names, SHARP_D_NAMES)
    X_tv_parts.append(sd_tv)
    idx_extra = 1
    if te is not None:
        X_te_parts.append(_select_cols(d_mats[idx_extra], fam_d_names, SHARP_D_NAMES)[0])
        idx_extra += 1
    if ex is not None:
        X_ex_parts.append(_select_cols(d_mats[idx_extra], fam_d_names, SHARP_D_NAMES)[0])
    feat_names.extend(sd_names)

    X_tv = np.nan_to_num(np.concatenate(X_tv_parts, axis=1), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    X_te = (
        np.nan_to_num(np.concatenate(X_te_parts, axis=1), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        if X_te_parts
        else None
    )
    X_ex = (
        np.nan_to_num(np.concatenate(X_ex_parts, axis=1), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        if X_ex_parts
        else None
    )

    feature_mode = "ABCGFH+sharpD" if (has_gpu_abc and has_gpu_g) else (
        "ABCF+sharpD" if has_gpu_abc else "UltraV2+F+sharpD"
    )
    return {
        "tv": tv,
        "te": te,
        "ex": ex,
        "X_tv": X_tv,
        "X_te": X_te,
        "X_ex": X_ex,
        "feature_names": feat_names,
        "feature_mode": feature_mode,
    }


# ---------------------------------------------------------------------------
# Champion Member 1: TabM + PLR (Tweedie p=1.5 + LambdaNDCG(y^2) + is_unseen_split)
# ---------------------------------------------------------------------------


def _fit_predict_tabm_tweedie(
    X_tv_raw: np.ndarray,
    y_tv: np.ndarray,
    sp_tv: np.ndarray,
    X_te_raw: np.ndarray | None,
    X_ex_raw: np.ndarray | None,
    seeds: int = 8,
    epochs: int = 20,
    colsample: float = 0.75,
    base_seed: int = 42,
    device: torch.device = torch.device("cuda"),
) -> dict[str, np.ndarray | None]:
    """Train Full-Fit TabM+PLR (Tweedie Deviance p=1.5 + 0.20*LambdaNDCG(y^2), SWA, is_unseen_split)."""
    has_val = bool(np.any(sp_tv != 0) and np.any(sp_tv == 0))
    if has_val:
        u_tv = (sp_tv != 0).astype(np.float32)[:, None]
        X_tv_in = np.concatenate([X_tv_raw, u_tv], axis=1)
        X_te_in = (
            np.concatenate([X_te_raw, np.ones((len(X_te_raw), 1), dtype=np.float32)], axis=1)
            if X_te_raw is not None
            else None
        )
        X_ex_in = (
            np.concatenate([X_ex_raw, np.ones((len(X_ex_raw), 1), dtype=np.float32)], axis=1)
            if X_ex_raw is not None
            else None
        )
    else:
        X_tv_in, X_te_in, X_ex_in = X_tv_raw, X_te_raw, X_ex_raw

    dummy_te = X_te_in if X_te_in is not None else X_tv_in[:2]
    X_tr_all, _, X_te_all_raw, X_ex_all = _fit_transform_fold(
        X_tv_in, X_tv_in[: min(2, len(X_tv_in))], dummy_te, X_ex_in, scaler_mode="robust", seed=base_seed
    )
    X_te_all = X_te_all_raw if X_te_in is not None else None

    n_tv, d_total = X_tr_all.shape
    y_tr_t = torch.from_numpy(np.maximum(y_tv, 0.05).astype(np.float32)).to(device)
    eff_bs = min(256, max(64, n_tv // 5))
    min_last_bs = min(32, max(16, eff_bs // 3))
    warmup_ep = max(2, epochs // 6)
    swa_start = max(warmup_ep + 1, int(round(epochs * 0.65)))

    tv_preds, te_preds, ex_preds = [], [], []
    for s_i in range(seeds):
        seed_s = base_seed + s_i * 1009
        np.random.seed(seed_s)
        torch.manual_seed(seed_s)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed_s)
        rng = np.random.default_rng(seed_s)

        cols = np.sort(rng.choice(d_total, size=max(16, int(round(d_total * colsample))), replace=False))
        X_tr = X_tr_all[:, cols]
        X_tr_t = torch.from_numpy(X_tr).to(device=device, dtype=torch.float32)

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
                if idx.size < min_last_bs and steps > 0:
                    continue
                idx_t = torch.from_numpy(idx).to(device=device, dtype=torch.long)
                xb = X_tr_t[idx_t] + torch.randn_like(X_tr_t[idx_t]) * 0.05
                yb = y_tr_t[idx_t]
                opt.zero_grad(set_to_none=True)

                out = model(xb)  # [B, K]
                k_dim = out.shape[1]
                head_idx = rng.choice(k_dim, size=min(8, k_dim), replace=False)
                pred_mean = out.mean(dim=1)
                l_tw_m = _gamma_tweedie_loss_1d(pred_mean, yb, p=1.5)
                l_tw_h = sum(_gamma_tweedie_loss_1d(out[:, hi], yb, p=1.5) for hi in head_idx) / len(head_idx)
                l_nd = _lambda_ndcg_pow_loss_1d(pred_mean, yb, power=2.0)
                loss = 0.45 * l_tw_h + 0.35 * l_tw_m + 0.20 * l_nd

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
            model.load_state_dict(
                {k_n: (v / float(swa_n)).to(dtype=model.state_dict()[k_n].dtype) for k_n, v in swa_state.items()}
            )

        model.eval()
        with torch.no_grad():
            def _eval_arr(X_arr: np.ndarray) -> np.ndarray:
                outs = []
                for s in range(0, len(X_arr), 512):
                    xb_e = torch.from_numpy(X_arr[s : s + 512]).to(device=device, dtype=torch.float32)
                    outs.append(model(xb_e).mean(dim=1).cpu().numpy())
                return np.concatenate(outs, axis=0).astype(np.float32)

            tv_preds.append(_eval_arr(X_tr))
            if X_te_all is not None:
                te_preds.append(_eval_arr(X_te_all[:, cols]))
            if X_ex_all is not None:
                ex_preds.append(_eval_arr(X_ex_all[:, cols]))

    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "tv": np.mean(np.stack(tv_preds, axis=0), axis=0).astype(np.float32),
        "te": np.mean(np.stack(te_preds, axis=0), axis=0).astype(np.float32) if te_preds else None,
        "ex": np.mean(np.stack(ex_preds, axis=0), axis=0).astype(np.float32) if ex_preds else None,
    }


# ---------------------------------------------------------------------------
# Champion Member 2: TabPFN v3.5 Full-Fit (is_unseen_split + val x 3)
# ---------------------------------------------------------------------------


def _fit_predict_tabpfn_unseen(
    X_tv_raw: np.ndarray,
    y_tv: np.ndarray,
    sp_tv: np.ndarray,
    X_te_raw: np.ndarray | None,
    X_ex_raw: np.ndarray | None,
    val_mult: int = 3,
    model_path: str | None = None,
    device_str: str = "cuda",
    seed: int = 42,
) -> dict[str, dict[str, np.ndarray] | None]:
    """Fit TabPFN v3.5 on train + val x val_mult with is_unseen_split conditioning."""
    has_val = bool(np.any(sp_tv != 0) and np.any(sp_tv == 0))
    if has_val:
        u_tv = (sp_tv != 0).astype(np.float32)[:, None]
        X_tv_u = _sanitize_matrix(np.concatenate([X_tv_raw, u_tv], axis=1))
        X_te_u = (
            _sanitize_matrix(np.concatenate([X_te_raw, np.ones((len(X_te_raw), 1), dtype=np.float32)], axis=1))
            if X_te_raw is not None
            else None
        )
        X_ex_u = (
            _sanitize_matrix(np.concatenate([X_ex_raw, np.ones((len(X_ex_raw), 1), dtype=np.float32)], axis=1))
            if X_ex_raw is not None
            else None
        )
        tr_idx = np.where(sp_tv == 0)[0]
        val_idx = np.where(sp_tv != 0)[0]
        aug_idx = np.concatenate([tr_idx] + [val_idx] * max(1, int(val_mult)))
    else:
        X_tv_u = _sanitize_matrix(X_tv_raw)
        X_te_u = _sanitize_matrix(X_te_raw) if X_te_raw is not None else None
        X_ex_u = _sanitize_matrix(X_ex_raw) if X_ex_raw is not None else None
        aug_idx = np.arange(len(X_tv_u), dtype=np.int64)

    resolved_mp = model_path
    if not resolved_mp and DEFAULT_TABPFN_LOCAL_CKPT.is_file():
        resolved_mp = str(DEFAULT_TABPFN_LOCAL_CKPT)

    reg = _build_tabpfn_regressor(
        backend="local",
        model_version="v3.5",
        model_path=resolved_mp,
        device=device_str,
        n_estimators="auto",
        fit_mode="fit_preprocessors",
        seed=seed + 88,
    )
    reg.fit(X_tv_u[aug_idx], np.maximum(y_tv[aug_idx], 0.0).astype(np.float32))

    out_tv = _predict_tabpfn_chunked(reg, X_tv_u, batch_size=512, pred_stat="mean", target_info={"mode": "raw"})
    out_te = (
        _predict_tabpfn_chunked(reg, X_te_u, batch_size=512, pred_stat="mean", target_info={"mode": "raw"})
        if X_te_u is not None
        else None
    )
    out_ex = (
        _predict_tabpfn_chunked(reg, X_ex_u, batch_size=512, pred_stat="mean", target_info={"mode": "raw"})
        if X_ex_u is not None
        else None
    )
    del reg
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {"tv": out_tv, "te": out_te, "ex": out_ex}


# ---------------------------------------------------------------------------
# Champion Member 3: LightGBM Gamma (is_unseen_split + val x 4, 5 seeds)
# ---------------------------------------------------------------------------


def _fit_predict_lgbm_gamma(
    X_tv_raw: np.ndarray,
    y_tv: np.ndarray,
    sp_tv: np.ndarray,
    X_te_raw: np.ndarray | None,
    X_ex_raw: np.ndarray | None,
    val_weight: float = 4.0,
    seeds: int = 5,
    base_seed: int = 42,
) -> dict[str, np.ndarray | None]:
    """Train 5-seed LightGBM Gamma Regressor conditioned on unseen-by-detector regime."""
    import lightgbm as lgb

    has_val = bool(np.any(sp_tv != 0) and np.any(sp_tv == 0))
    X_tv_c = np.nan_to_num(X_tv_raw, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    X_te_c = np.nan_to_num(X_te_raw, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32) if X_te_raw is not None else None
    X_ex_c = np.nan_to_num(X_ex_raw, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32) if X_ex_raw is not None else None

    if has_val:
        X_tv_u = np.concatenate([X_tv_c, (sp_tv != 0).astype(np.float32)[:, None]], axis=1)
        X_te_u = (
            np.concatenate([X_te_c, np.ones((len(X_te_c), 1), dtype=np.float32)], axis=1)
            if X_te_c is not None
            else None
        )
        X_ex_u = (
            np.concatenate([X_ex_c, np.ones((len(X_ex_c), 1), dtype=np.float32)], axis=1)
            if X_ex_c is not None
            else None
        )
        sw = np.where(sp_tv != 0, float(val_weight), 1.0).astype(np.float32)
    else:
        X_tv_u, X_te_u, X_ex_u = X_tv_c, X_te_c, X_ex_c
        sw = np.ones(len(X_tv_c), dtype=np.float32)

    y_pos = np.maximum(y_tv, 0.05).astype(np.float32)
    min_child = max(8, min(20, len(X_tv_u) // 25))

    tv_l, te_l, ex_l = [], [], []
    for si in range(seeds):
        reg = lgb.LGBMRegressor(
            objective="gamma",
            n_estimators=260,
            learning_rate=0.03,
            num_leaves=15,
            min_child_samples=min_child,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.5,
            reg_alpha=1.5,
            reg_lambda=6.0,
            random_state=base_seed + 2500 + si * 97,
            n_jobs=8,
            verbose=-1,
        )
        reg.fit(X_tv_u, y_pos, sample_weight=sw)
        tv_l.append(reg.predict(X_tv_u))
        if X_te_u is not None:
            te_l.append(reg.predict(X_te_u))
        if X_ex_u is not None:
            ex_l.append(reg.predict(X_ex_u))

    return {
        "tv": np.mean(tv_l, axis=0).astype(np.float32),
        "te": np.mean(te_l, axis=0).astype(np.float32) if te_l else None,
        "ex": np.mean(ex_l, axis=0).astype(np.float32) if ex_l else None,
    }


# ---------------------------------------------------------------------------
# Fusion, Calibration, Saving & Diagnostic Plots
# ---------------------------------------------------------------------------


def _fuse_and_calibrate_split(
    p_tabm: np.ndarray,
    tp_dict: dict[str, np.ndarray],
    p_lgbm: np.ndarray,
    fusion: str = "lse15",
) -> dict[str, np.ndarray]:
    """Fuse 3 paradigms via LogSumExp(beta=1.5) (or mean) and map monotonically to loss units."""
    p_tp = np.asarray(tp_dict["pred"], dtype=np.float64)
    fmode = "lse_b15" if fusion == "lse15" else "mean"
    z_fused = fuse_models([p_tabm, p_tp, p_lgbm], mode=fmode).astype(np.float64)

    # Strictly increasing affine mapping onto TabPFN's unseen-regime loss scale
    # (preserves 100.000% of ranks, Spearman, NDCG, Top-K capture, while outputting loss units!)
    ref_mean = float(np.mean(p_tp))
    ref_std = max(float(np.std(p_tp)), 1e-4)
    z_norm = _zscore(z_fused)
    pred_cal = (ref_mean + ref_std * z_norm).astype(np.float32)

    # Genuine inter-paradigm epistemic disagreement scaled to loss units (for UCB acquisition)
    z_stack = np.stack([_zscore(p_tabm), _zscore(p_tp), _zscore(p_lgbm)], axis=0)
    inter_std = (ref_std * np.std(z_stack, axis=0)).astype(np.float32)

    # Preserve TabPFN posterior quantiles shifted gently to center around pred_cal
    q10_tp = np.asarray(tp_dict["q10"], dtype=np.float32)
    q50_tp = np.asarray(tp_dict["q50"], dtype=np.float32)
    q90_tp = np.asarray(tp_dict["q90"], dtype=np.float32)
    half_lo = np.maximum(0.0, p_tp.astype(np.float32) - q10_tp)
    half_hi = np.maximum(0.0, q90_tp - p_tp.astype(np.float32))
    q10_cal = np.maximum(0.0, pred_cal - half_lo).astype(np.float32)
    q50_cal = pred_cal.astype(np.float32)
    q90_cal = (pred_cal + half_hi).astype(np.float32)
    tp_std = np.maximum(0.0, (q90_tp - q10_tp) / Q90_Q10_TO_STD).astype(np.float32)

    return {
        "pred": pred_cal,
        "std": inter_std,
        "tp_std": tp_std,
        "q10": q10_cal,
        "q50": q50_cal,
        "q90": q90_cal,
        "z_fused": z_fused.astype(np.float32),
        "pred_tabm": np.asarray(p_tabm, dtype=np.float32),
        "pred_tabpfn": p_tp.astype(np.float32),
        "pred_lgbm": np.asarray(p_lgbm, dtype=np.float32),
    }


def _save_predictions_bundle(
    out_npz: Path,
    out_csv: Path | None,
    image_ids: list[str],
    splits: list[str],
    fused: dict[str, np.ndarray],
    y_mat: np.ndarray,
) -> None:
    """Save pipeline-compatible predictions (`allow_pickle=False` safe!) to .npz and optional .csv."""
    pred_tot = fused["pred"].astype(np.float32)
    pred_std = fused["std"].astype(np.float32)
    n = len(pred_tot)
    nan_col = np.full(n, np.nan, dtype=np.float32)
    sorted_desc_idx = np.argsort(-pred_tot).astype(np.int64)

    payload: dict[str, Any] = {
        "image_ids": np.asarray(image_ids, dtype=str),
        "splits": np.asarray(splits, dtype=str),
        "pred_loss_total": pred_tot,
        "pred_loss_total_std": pred_std,
        "pred_loss_q10": fused["q10"].astype(np.float32),
        "pred_loss_q50": fused["q50"].astype(np.float32),
        "pred_loss_q90": fused["q90"].astype(np.float32),
        "pred_loss_box": nan_col,
        "pred_loss_cls": nan_col,
        "pred_loss_dfl": nan_col,
        "sorted_desc_indices": sorted_desc_idx,
        "y_loss_total_true": y_mat[:, 0].astype(np.float32),
        "y_loss_box_true": y_mat[:, 1].astype(np.float32),
        "y_loss_cls_true": y_mat[:, 2].astype(np.float32),
        "y_loss_dfl_true": y_mat[:, 3].astype(np.float32),
        "pred_tabm": fused["pred_tabm"].astype(np.float32),
        "pred_tabpfn": fused["pred_tabpfn"].astype(np.float32),
        "pred_lgbm": fused["pred_lgbm"].astype(np.float32),
    }

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, **payload)

    if out_csv is not None:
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
                    "pred_tabm",
                    "pred_tabpfn",
                    "pred_lgbm",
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
                        f"{float(pred_tot[i]):.6f}",
                        f"{float(pred_std[i]):.6f}",
                        f"{float(fused['q10'][i]):.6f}",
                        f"{float(fused['q50'][i]):.6f}",
                        f"{float(fused['q90'][i]):.6f}",
                        f"{float(fused['pred_tabm'][i]):.6f}",
                        f"{float(fused['pred_tabpfn'][i]):.6f}",
                        f"{float(fused['pred_lgbm'][i]):.6f}",
                        f"{float(y_mat[i, 0]):.6f}" if np.isfinite(y_mat[i, 0]) else "",
                        f"{float(y_mat[i, 1]):.6f}" if np.isfinite(y_mat[i, 1]) else "",
                        f"{float(y_mat[i, 2]):.6f}" if np.isfinite(y_mat[i, 2]) else "",
                        f"{float(y_mat[i, 3]):.6f}" if np.isfinite(y_mat[i, 3]) else "",
                    ]
                )


def plot_tail_ensemble_overview(
    y_true: np.ndarray,
    fused: dict[str, np.ndarray],
    out_path: Path,
    model_label: str,
    split_label: str,
    num_features: int,
    window: int | None = None,
) -> None:
    """2x2 right-tail diagnostic dashboard: zoom 75-100%, Top-K capture bars, full curve & deciles."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    yt = np.asarray(y_true, dtype=np.float64).ravel()
    valid = np.isfinite(yt) & np.isfinite(fused["pred"])
    if int(np.sum(valid)) < 20:
        return
    yt = yt[valid]
    n = yt.size
    w_full = window if (window is not None and window >= 2) else max(5, min(150, n // 12))
    w_zoom = max(5, min(60, n // 30))

    series = [
        ("TabM+PLR (Tweedie)", fused["pred_tabm"][valid], "#2563eb", "-", 1.8),
        ("TabPFN v3.5 (Unseen)", fused["pred_tabpfn"][valid], "#dc2626", "-", 1.8),
        ("LightGBM (Gamma)", fused["pred_lgbm"][valid], "#d97706", "-", 1.6),
        (model_label, fused["pred"][valid], "#059669", "-", 2.8),
    ]
    pct = np.linspace(0.0, 100.0, n)
    ord_t = np.argsort(yt)
    ma_orc_full, _ = moving_average_and_std(yt[ord_t], window=w_full)
    ma_orc_zoom, _ = moving_average_and_std(yt[ord_t], window=w_zoom)
    m_z = pct >= 75.0

    fig, axes = plt.subplots(2, 2, figsize=(16.5, 11.2), dpi=150)

    # Panel A: Right-Tail Zoom (75% -> 100%)
    ax = axes[0, 0]
    ax.plot(pct[m_z], ma_orc_zoom[m_z], color="#16a34a", ls="--", lw=2.3, label=f"Oracle (w={w_zoom})")
    ax.axhline(float(np.mean(yt)), color="#64748b", ls=":", lw=1.3, label=f"Aléatoire ({float(np.mean(yt)):.2f})")
    for lbl, yp, col, ls, lw in series:
        ma_p, _ = moving_average_and_std(yt[np.argsort(yp)], window=w_zoom)
        tm = compute_tail_metrics(yt, yp)
        ax.plot(
            pct[m_z],
            ma_p[m_z],
            color=col,
            ls=ls,
            lw=lw,
            label=f"{lbl} (Macro={tm['macro_tail_cap']*100:.1f}%, T100={tm['top100_mean']:.2f})",
        )
    ax.set_title(f"A. Zoom Queue Droite (Top 25% — {split_label}, N={n})", fontweight="bold")
    ax.set_xlabel("Rang trié par loss prédite croissante (%)")
    ax.set_ylabel(f"Loss RF-DETR réelle (Moving Avg w={w_zoom})")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.2, loc="upper left")

    # Panel B: Top-25 / 50 / 100 / 200 / 500 Mean True Loss
    ax = axes[0, 1]
    ks = [25, 50, 100, 200, 500]
    x = np.arange(len(ks))
    width = 0.16
    orc_vals = [float(np.mean(yt[np.argsort(-yt)[: min(k, n)]])) for k in ks]
    ax.plot(x, orc_vals, color="#16a34a", ls="--", marker="D", ms=6, lw=2.0, label="Oracle")
    for idx_s, (lbl, yp, col, _, _) in enumerate(series):
        vals = [float(np.mean(yt[np.argsort(-yp)[: min(k, n)]])) for k in ks]
        offset = (idx_s - 1.5) * width
        bars = ax.bar(x + offset, vals, width=width, color=col, alpha=0.88, label=lbl)
        if idx_s == len(series) - 1:
            for b, v, ov in zip(bars, vals, orc_vals):
                ax.text(
                    b.get_x() + b.get_width() / 2.0,
                    v + 0.08,
                    f"{v:.2f}\n({v / max(ov, 1e-6) * 100:.0f}%)",
                    ha="center",
                    va="bottom",
                    fontsize=7.3,
                    fontweight="bold",
                    color="#065f46",
                )
    ax.set_xticks(x)
    ax.set_xticklabels([f"Top-{k}" for k in ks])
    ax.set_ylabel("Loss RF-DETR réelle moyenne")
    ax.set_title("B. Capture des Losses Extrêmes (Top-25 à Top-500)", fontweight="bold")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(fontsize=8.2, loc="upper right")

    # Panel C: Full Curve 0% -> 100%
    ax = axes[1, 0]
    ax.plot(pct, ma_orc_full, color="#16a34a", ls="--", lw=2.2, label=f"Oracle (w={w_full})")
    ax.axhline(float(np.mean(yt)), color="#64748b", ls=":", lw=1.3, label=f"Aléatoire ({float(np.mean(yt)):.2f})")
    for lbl, yp, col, ls, lw in series:
        ma_p, _ = moving_average_and_std(yt[np.argsort(yp)], window=w_full)
        tm = compute_tail_metrics(yt, yp)
        ax.plot(pct, ma_p, color=col, ls=ls, lw=lw, label=f"{lbl} (ρ={tm['spearman']:.4f}, r={tm['pearson']:.4f})")
    ax.set_title(f"C. Courbe Complète (0% → 100%, {num_features} features)", fontweight="bold")
    ax.set_xlabel("Rang trié par loss prédite croissante (%)")
    ax.set_ylabel(f"Loss RF-DETR réelle (Moving Avg w={w_full})")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.2, loc="upper left")

    # Panel D: Calibration & Decile Separation of ENS_Tail3_LSE15
    ax = axes[1, 1]
    yp_ens = fused["pred"][valid]
    tm_ens = compute_tail_metrics(yt, yp_ens)
    dec_edges = np.quantile(yp_ens, np.linspace(0.0, 1.0, 11))
    dec_true, dec_pred = [], []
    for di in range(10):
        lo, hi = dec_edges[di], dec_edges[di + 1]
        m = (yp_ens >= lo) & (yp_ens <= hi if di == 9 else yp_ens < hi)
        if np.any(m):
            dec_true.append(float(np.mean(yt[m])))
            dec_pred.append(float(np.mean(yp_ens[m])))
    ax.scatter(yp_ens, yt, s=6, alpha=0.14, color="#059669", rasterized=True, label=f"Images (N={n})")
    lim_hi = max(float(np.quantile(yt, 0.99)), float(np.quantile(yp_ens, 0.99))) * 1.05
    ax.plot([0.0, lim_hi], [0.0, lim_hi], color="#16a34a", ls="--", lw=1.6, label="Idéal (y = x)")
    ax.plot(dec_pred, dec_true, color="#1d4ed8", marker="o", lw=2.4, ms=6, label="Moyenne réelle par décile prédit")
    ax.set_xlim(0.0, lim_hi)
    ax.set_ylim(0.0, lim_hi)
    ax.set_xlabel("Loss prédite (échelle calibrée RF-DETR)")
    ax.set_ylabel("Loss RF-DETR réelle")
    ax.set_title(
        f"D. Calibration {model_label} | ρ={tm_ens['spearman']:.4f} | r={tm_ens['pearson']:.4f} | "
        f"T100∈Top10%={tm_ens['top100_in_t10']*100:.0f}%",
        fontweight="bold",
    )
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.5, loc="upper left")

    fig.suptitle(
        f"Right-Tail Loss Predictor — {model_label} ({num_features} features) | {split_label}",
        fontsize=13.5,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.975))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main Training & Evaluation Entrypoint
# ---------------------------------------------------------------------------


def train_and_evaluate_tail_ensemble(
    trainval_npz: Path,
    out_dir: Path,
    test_npz: Path | None = None,
    extra_eval_npz: Path | None = None,
    fusion: str = "lse15",
    tabm_seeds: int = 8,
    tabm_epochs: int = 20,
    lgbm_seeds: int = 5,
    val_weight: float = 4.0,
    tabpfn_val_mult: int = 3,
    tabpfn_model_path: str | None = None,
    use_lit_v3: bool = True,
    trainval_lit_npz: Path | None = None,
    test_lit_npz: Path | None = None,
    extra_lit_npz: Path | None = None,
    seed: int = 42,
    ma_window: int | None = None,
    device_str: str = "auto",
    metrics_csv: Path | None = None,
    disable_metrics_csv: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)

    if device_str == "auto" or not device_str:
        dev_str = "cuda" if torch.cuda.is_available() else "cpu"
    elif device_str.isdigit():
        dev_str = f"cuda:{device_str}"
    else:
        dev_str = device_str
    device = torch.device(dev_str)

    bundle = build_champion_feature_matrices(
        trainval_npz=trainval_npz,
        test_npz=test_npz,
        extra_eval_npz=extra_eval_npz,
        use_lit_v3=use_lit_v3,
        trainval_lit_npz=trainval_lit_npz,
        test_lit_npz=test_lit_npz,
        extra_lit_npz=extra_lit_npz,
    )
    tv = bundle["tv"]
    te = bundle["te"]
    ex = bundle["ex"]
    X_tv = bundle["X_tv"]
    X_te = bundle["X_te"]
    X_ex = bundle["X_ex"]
    feat_names = bundle["feature_names"]
    feat_mode = bundle["feature_mode"]

    y_tv = tv["y_mat"][:, 0].astype(np.float32)
    sp_tv = tv["split_ids"].astype(np.int64)
    n_tr = int(np.sum(sp_tv == 0))
    n_val = int(np.sum(sp_tv != 0))

    model_label = f"ENS_Tail3_{'LSE15' if fusion == 'lse15' else 'Mean'}"
    print(
        f"[tail-ens] {model_label} | features={feat_mode} ({len(feat_names)} cols) "
        f"| train+val={len(X_tv)} (train={n_tr}, val={n_val}) "
        f"| pool={len(X_te) if X_te is not None else 0} "
        f"| extra_eval={len(X_ex) if X_ex is not None else 0} | device={device}",
        flush=True,
    )

    # 1. TabM + PLR (Tweedie p=1.5 + 0.20*LambdaNDCG(y^2) + is_unseen_split)
    t1 = time.perf_counter()
    print(f"  [1/3] Fitting TabM+PLR (Tweedie p=1.5 + LambdaNDCG, {tabm_seeds} seeds x K=32, {tabm_epochs} ep)...", flush=True)
    res_tabm = _fit_predict_tabm_tweedie(
        X_tv_raw=X_tv,
        y_tv=y_tv,
        sp_tv=sp_tv,
        X_te_raw=X_te,
        X_ex_raw=X_ex,
        seeds=tabm_seeds,
        epochs=tabm_epochs,
        colsample=0.75,
        base_seed=seed,
        device=device,
    )
    print(f"        TabM+PLR done in {time.perf_counter() - t1:.1f}s", flush=True)

    # 2. TabPFN v3.5 Full-Fit (is_unseen_split + val x 3)
    t2 = time.perf_counter()
    print(f"  [2/3] Fitting TabPFN v3.5 Full-Fit (is_unseen_split + val x {tabpfn_val_mult})...", flush=True)
    res_tabpfn = _fit_predict_tabpfn_unseen(
        X_tv_raw=X_tv,
        y_tv=y_tv,
        sp_tv=sp_tv,
        X_te_raw=X_te,
        X_ex_raw=X_ex,
        val_mult=tabpfn_val_mult,
        model_path=tabpfn_model_path,
        device_str=dev_str,
        seed=seed,
    )
    print(f"        TabPFN v3.5 done in {time.perf_counter() - t2:.1f}s", flush=True)

    # 3. LightGBM Gamma (is_unseen_split + val x 4, 5 seeds)
    t3 = time.perf_counter()
    print(f"  [3/3] Fitting LightGBM Gamma ({lgbm_seeds} seeds, val_weight={val_weight})...", flush=True)
    res_lgbm = _fit_predict_lgbm_gamma(
        X_tv_raw=X_tv,
        y_tv=y_tv,
        sp_tv=sp_tv,
        X_te_raw=X_te,
        X_ex_raw=X_ex,
        val_weight=val_weight,
        seeds=lgbm_seeds,
        base_seed=seed,
    )
    print(f"        LightGBM Gamma done in {time.perf_counter() - t3:.1f}s", flush=True)

    # Fuse & calibrate each split
    assert res_tabm["tv"] is not None and res_tabpfn["tv"] is not None and res_lgbm["tv"] is not None
    fused_tv = _fuse_and_calibrate_split(res_tabm["tv"], res_tabpfn["tv"], res_lgbm["tv"], fusion=fusion)
    _save_predictions_bundle(
        out_npz=out_dir / "oof_predictions.npz",
        out_csv=out_dir / "trainval_predictions.csv",
        image_ids=tv["image_ids"],
        splits=tv["splits_str"],
        fused=fused_tv,
        y_mat=tv["y_mat"],
    )

    tv_metrics = compute_prediction_metrics(y_true=tv["y_mat"][:, 0], y_pred=fused_tv["pred"])
    tv_tail = compute_tail_metrics(tv["y_mat"][:, 0], fused_tv["pred"])

    test_summary: dict[str, Any] = {}
    test_tail: dict[str, Any] = {}
    member_test_tail: dict[str, dict[str, float]] = {}
    fused_te: dict[str, np.ndarray] | None = None

    if te is not None and res_tabm["te"] is not None and res_tabpfn["te"] is not None and res_lgbm["te"] is not None:
        fused_te = _fuse_and_calibrate_split(res_tabm["te"], res_tabpfn["te"], res_lgbm["te"], fusion=fusion)
        _save_predictions_bundle(
            out_npz=out_dir / "test_predictions.npz",
            out_csv=out_dir / "test_predictions.csv",
            image_ids=te["image_ids"],
            splits=te["splits_str"],
            fused=fused_te,
            y_mat=te["y_mat"],
        )
        if np.any(np.isfinite(te["y_mat"][:, 0])):
            y_te = te["y_mat"][:, 0]
            test_summary = compute_prediction_metrics(
                y_true=y_te,
                y_pred=fused_te["pred"],
                img_precision=te.get("img_precision_at_025"),
                img_f1=te.get("img_f1_at_025"),
            )
            valid_te = np.isfinite(y_te)
            test_tail = compute_tail_metrics(y_te[valid_te], fused_te["pred"][valid_te])
            member_test_tail = {
                "tabm_tweedie": compute_tail_metrics(y_te[valid_te], fused_te["pred_tabm"][valid_te]),
                "tabpfn_unseen": compute_tail_metrics(y_te[valid_te], fused_te["pred_tabpfn"][valid_te]),
                "lgbm_gamma": compute_tail_metrics(y_te[valid_te], fused_te["pred_lgbm"][valid_te]),
                model_label: test_tail,
            }
            plot_moving_average_sorted(
                y_true=y_te,
                y_pred=fused_te["pred"],
                out_path=out_dir / "moving_average_sorted_test.png",
                title_prefix=f"{model_label} ({feat_mode}, {len(feat_names)} feats) — Pool/Test non vu",
                window=ma_window,
            )
            try:
                plot_pred_vs_true_loss_highlight(
                    y_true=y_te,
                    y_pred=fused_te["pred"],
                    out_path=out_dir / "pred_vs_true_loss_highlight.png",
                    q10=fused_te["q10"],
                    q90=fused_te["q90"],
                    model_label=f"{model_label} ({len(feat_names)} feats)",
                    split_label="Test / Pool (non vu)",
                    top_k=100,
                )
            except Exception as exc:
                print(f"[warn] Could not generate pred_vs_true_loss_highlight.png: {exc}", flush=True)
            try:
                plot_tail_ensemble_overview(
                    y_true=y_te,
                    fused=fused_te,
                    out_path=out_dir / "tail_ensemble_overview.png",
                    model_label=model_label,
                    split_label="Pool non vu",
                    num_features=len(feat_names),
                    window=ma_window,
                )
            except Exception as exc:
                print(f"[warn] Could not generate tail_ensemble_overview.png: {exc}", flush=True)

    extra_summary: dict[str, Any] = {}
    extra_tail: dict[str, Any] = {}
    if ex is not None and res_tabm["ex"] is not None and res_tabpfn["ex"] is not None and res_lgbm["ex"] is not None:
        fused_ex = _fuse_and_calibrate_split(res_tabm["ex"], res_tabpfn["ex"], res_lgbm["ex"], fusion=fusion)
        _save_predictions_bundle(
            out_npz=out_dir / "extra_eval_predictions.npz",
            out_csv=out_dir / "extra_eval_predictions.csv",
            image_ids=ex["image_ids"],
            splits=ex["splits_str"],
            fused=fused_ex,
            y_mat=ex["y_mat"],
        )
        if np.any(np.isfinite(ex["y_mat"][:, 0])):
            y_ex = ex["y_mat"][:, 0]
            extra_summary = compute_prediction_metrics(
                y_true=y_ex,
                y_pred=fused_ex["pred"],
                img_precision=ex.get("img_precision_at_025"),
                img_f1=ex.get("img_f1_at_025"),
            )
            valid_ex = np.isfinite(y_ex)
            extra_tail = compute_tail_metrics(y_ex[valid_ex], fused_ex["pred"][valid_ex])
            try:
                plot_pred_vs_true_loss_highlight(
                    y_true=y_ex,
                    y_pred=fused_ex["pred"],
                    out_path=out_dir / "pred_vs_true_loss_highlight_extra_eval.png",
                    q10=fused_ex["q10"],
                    q90=fused_ex["q90"],
                    model_label=f"{model_label} ({len(feat_names)} feats)",
                    split_label="Frozen Test (éval indépendante)",
                    top_k=100,
                )
            except Exception as exc:
                print(f"[warn] Could not generate extra_eval highlight plot: {exc}", flush=True)

    elapsed = time.perf_counter() - t0
    summary: dict[str, Any] = {
        "model": f"{model_label}(TabM_Tweedie + TabPFN_v3.5_Unseen + LGBM_Gamma, fusion={fusion})",
        "predictor_arch": f"tail_ens_{fusion}",
        "feature_mode": feat_mode,
        "num_features": len(feat_names),
        "fusion": fusion,
        "tabm_seeds": tabm_seeds,
        "tabm_epochs": tabm_epochs,
        "lgbm_seeds": lgbm_seeds,
        "val_weight": val_weight,
        "tabpfn_val_mult": tabpfn_val_mult,
        "seed": seed,
        "device": dev_str,
        "elapsed_sec": elapsed,
        "trainval_npz": str(trainval_npz.resolve()),
        "test_npz": str(test_npz.resolve()) if test_npz is not None else None,
        "extra_eval_npz": str(extra_eval_npz.resolve()) if extra_eval_npz is not None else None,
        "out_dir": str(out_dir.resolve()),
        "fullfit_trainval": tv_metrics,
        "fullfit_trainval_tail": tv_tail,
        "test_evaluation": test_summary,
        "test_tail_metrics": test_tail,
        "member_test_tail_metrics": member_test_tail,
        "extra_eval_evaluation": extra_summary,
        "extra_eval_tail_metrics": extra_tail,
    }
    (out_dir / "history_and_metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(f"\n=== {model_label} ({feat_mode}, {len(feat_names)} features) Summary (elapsed {elapsed:.1f}s) ===")
    print(
        f"Full-Fit train+val (N={len(X_tv)}): Spearman ρ={tv_metrics.get('spearman_total', float('nan')):.4f} "
        f"| NDCG@20%={tv_metrics.get('ndcg20_total', float('nan')):.4f}"
    )
    if test_tail:
        for mk, mv in member_test_tail.items():
            print(
                f"  Pool [{mk:16s}]: MacroTail={mv['macro_tail_cap']*100:5.2f}% "
                f"| T25={mv['top25_mean']:.3f} T50={mv['top50_mean']:.3f} T100={mv['top100_mean']:.3f} "
                f"T200={mv['top200_mean']:.3f} T500={mv['top500_mean']:.3f} "
                f"| ρ={mv['spearman']:.4f} r={mv['pearson']:.4f} NDCG100={mv['ndcg_at_100_pow2']:.4f}"
            )
    if extra_tail:
        print(
            f"  Frozen Test [{model_label:11s}]: MacroTail={extra_tail['macro_tail_cap']*100:5.2f}% "
            f"| T100={extra_tail['top100_mean']:.3f} | ρ={extra_tail['spearman']:.4f} r={extra_tail['pearson']:.4f}"
        )
    print(f"Outputs & plots saved in:       {out_dir.resolve()}", flush=True)

    if not disable_metrics_csv:
        csv_target = metrics_csv if metrics_csv is not None else DEFAULT_METRICS_CSV
        predictor_row: dict[str, Any] = {
            "predictor_oof_spearman_total": float("nan"),
            "predictor_oof_spearman_box": float("nan"),
            "predictor_oof_spearman_cls": float("nan"),
            "predictor_oof_spearman_dfl": float("nan"),
            "predictor_oof_spearman_yolo_val": float("nan"),
            "predictor_oof_ndcg20_yolo_val": float("nan"),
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
        print(f"Metrics CSV ({action:7s}):     run #{run_id} -> {csv_target.resolve()}", flush=True)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Right-Tail Loss Predictor ENS_Tail3_LSE15 (TabM+PLR Tweedie + TabPFN v3.5 Unseen + LightGBM Gamma) "
            "on 382 champion inference-time features (ABCGFH + sharpD)."
        )
    )
    parser.add_argument("--trainval-npz", type=Path, required=True, help="Input train+val al_features_rf_detr_*.npz")
    parser.add_argument("--test-npz", type=Path, default=None, help="Input pool/test al_features_rf_detr_*.npz")
    parser.add_argument("--extra-eval-npz", type=Path, default=None, help="Optional frozen test .npz for diagnostics")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for predictions & plots")
    parser.add_argument(
        "--fusion",
        type=str,
        default="lse15",
        choices=("lse15", "mean"),
        help="3-paradigm fusion rule: lse15 (LogSumExp beta=1.5, #1 right-tail champion) | mean",
    )
    parser.add_argument("--tabm-seeds", type=int, default=8, help="TabM+PLR random seeds (default: 8 x K=32)")
    parser.add_argument("--tabm-epochs", type=int, default=20, help="TabM+PLR epochs per seed (default: 20)")
    parser.add_argument("--lgbm-seeds", type=int, default=5, help="LightGBM Gamma seeds (default: 5)")
    parser.add_argument("--val-weight", type=float, default=4.0, help="Val-split sample weight for LGBM (default: 4.0)")
    parser.add_argument("--tabpfn-val-mult", type=int, default=3, help="Val-split oversampling factor for TabPFN (default: 3)")
    parser.add_argument("--tabpfn-model-path", type=str, default=None, help="Optional local TabPFN .safetensors path")
    parser.add_argument("--trainval-lit-npz", type=Path, default=None, help="Optional explicit trainval lit_v3_gpu .npz")
    parser.add_argument("--test-lit-npz", type=Path, default=None, help="Optional explicit pool/test lit_v3_gpu .npz")
    parser.add_argument("--extra-lit-npz", type=Path, default=None, help="Optional explicit extra_eval lit_v3_gpu .npz")
    parser.add_argument(
        "--no-lit-v3-features",
        action="store_true",
        help="Disable GPU Literature V3 features (falls back to Ultra-V2 + F + sharpD)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Base random seed (default: 42)")
    parser.add_argument("--ma-window", type=int, default=None, help="Moving-average smoothing window (default: auto)")
    parser.add_argument("--device", type=str, default="auto", help="Device: auto | cuda | cuda:0 | cpu")
    parser.add_argument("--metrics-csv", type=Path, default=None, help="Iterative performances CSV path")
    parser.add_argument("--no-metrics-csv", action="store_true", help="Disable updating performances CSV")
    args = parser.parse_args()

    test_npz = args.test_npz
    if test_npz is not None and str(test_npz).lower() in ("none", ""):
        test_npz = None

    train_and_evaluate_tail_ensemble(
        trainval_npz=args.trainval_npz,
        out_dir=args.out_dir,
        test_npz=test_npz,
        extra_eval_npz=args.extra_eval_npz,
        fusion=args.fusion,
        tabm_seeds=args.tabm_seeds,
        tabm_epochs=args.tabm_epochs,
        lgbm_seeds=args.lgbm_seeds,
        val_weight=args.val_weight,
        tabpfn_val_mult=args.tabpfn_val_mult,
        tabpfn_model_path=args.tabpfn_model_path,
        use_lit_v3=not args.no_lit_v3_features,
        trainval_lit_npz=args.trainval_lit_npz,
        test_lit_npz=args.test_lit_npz,
        extra_lit_npz=args.extra_lit_npz,
        seed=args.seed,
        ma_window=args.ma_window,
        device_str=args.device,
        metrics_csv=args.metrics_csv,
        disable_metrics_csv=args.no_metrics_csv,
    )


if __name__ == "__main__":
    main()

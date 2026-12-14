#!/usr/bin/env python3
"""Systematic Literature Feature Ablation & Benchmark for TabPFN v3.5, TabM+PLR & 50/50 Ensemble.

Evaluates the exact 263 existing Ultra-V2 features (baseline) augmented with modular
literature-backed feature families (A..F) on:
  1. TabPFN v3.5 (Full-Fit 100% train+val)
  2. TabM + PLR (Full-Fit 100% train+val, Spearman+Pearson composite loss, 8 seeds x K=32 + SWA)
  3. 50/50 Ensemble (0.5 * TabM + 0.5 * TabPFN)

Metrics reported on Unseen Pool (N=6,663) AND Frozen Test (N=2,000):
  Spearman rho, Pearson r, Kendall tau, NDCG@20%, Top-10%, Top-20%, Top-100 Mean Loss, MAE, RMSE.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from literature_features_v3 import (  # noqa: E402
    FAMILY_A_NAMES,
    FAMILY_B_NAMES,
    FAMILY_C_NAMES,
    _select_cols,
    build_family_d,
    build_family_e,
    build_family_f,
    load_gpu_extra_features,
)
from plot_pred_vs_true_loss import (  # noqa: E402
    _kendalltau,
    _ndcg_at_frac,
    _pearsonr,
    _spearmanr,
)
from shift_proof_models import (  # noqa: E402
    build_stateless_features,
    build_ultra_features_per_fold,
)
from train_loss_predictor import load_al_npz as load_npz_dataset  # noqa: E402
from train_loss_predictor_tabm import (  # noqa: E402
    SpearmanBoostLoss,
    TabMPLRModel,
    _fit_transform_fold,
    _predict_in_batches,
)
from train_loss_predictor_tabpfn import (  # noqa: E402
    _fit_and_predict_single_target,
    _reindex_extra_dataset,
    _sanitize_matrix,
    _transform_target,
)


def compute_metrics(yt: np.ndarray, yp: np.ndarray, top_k: int = 100) -> dict[str, float]:
    yt = np.asarray(yt, dtype=np.float64)
    yp = np.asarray(yp, dtype=np.float64)
    n = yt.size
    k_b = min(max(10, int(top_k)), n)
    ord_desc = np.argsort(-yp)
    ord_orc = np.argsort(-yt)
    t10 = max(1, int(round(0.10 * n)))
    t20 = max(1, int(round(0.20 * n)))
    thr10 = float(np.quantile(yt, 0.90))
    return {
        "spearman": _spearmanr(yt, yp),
        "pearson": _pearsonr(yt, yp),
        "kendall": _kendalltau(yt, yp),
        "ndcg20": _ndcg_at_frac(yt, yp, 0.20),
        "rmse": float(np.sqrt(np.mean((yp - yt) ** 2))),
        "mae": float(np.mean(np.abs(yp - yt))),
        "bias": float(np.mean(yp - yt)),
        "top10_eff": float(np.sum(yt[ord_desc[:t10]]) / max(np.sum(yt[ord_orc[:t10]]), 1e-12)),
        "top20_eff": float(np.sum(yt[ord_desc[:t20]]) / max(np.sum(yt[ord_orc[:t20]]), 1e-12)),
        "top100_mean": float(np.mean(yt[ord_desc[:k_b]])),
        "top100_in_t10": float(np.mean(yt[ord_desc[:k_b]] >= thr10)),
    }


def run_tabpfn_fullfit(
    X_tv: np.ndarray,
    y_tv: np.ndarray,
    X_pool: np.ndarray,
    X_test: np.ndarray,
    target_transform: str = "raw",
    seed: int = 42,
) -> dict[str, np.ndarray]:
    if target_transform == "log1p":
        y_t = np.log1p(np.maximum(y_tv, 0.0)).astype(np.float32)
        t_info = {"mode": "log1p"}
    else:
        y_t = np.maximum(y_tv, 0.0).astype(np.float32)
        t_info = {"mode": "raw"}
    out = _fit_and_predict_single_target(
        X_tr=_sanitize_matrix(X_tv),
        y_tr=y_t,
        predict_blocks={
            "tv": _sanitize_matrix(X_tv),
            "pool": _sanitize_matrix(X_pool),
            "test": _sanitize_matrix(X_test),
        },
        backend="local",
        model_version="v3.5",
        model_path=None,
        device="cuda",
        n_estimators="auto",
        fit_mode="fit_preprocessors",
        predict_batch_size=1024,
        pred_stat="mean",
        target_info=t_info,
        seed=seed,
    )
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {k: v["pred"] for k, v in out.items()}


def run_tabm_fullfit(
    X_tv_raw: np.ndarray,
    y_tv: np.ndarray,
    sp_tv: np.ndarray,
    X_pool_raw: np.ndarray,
    X_test_raw: np.ndarray,
    seeds: int = 8,
    epochs: int = 18,
    colsample: float = 0.75,
    base_seed: int = 42,
    w_spearman: float = 1.0,
    w_pearson: float = 1.2,
    w_pairwise: float = 0.40,
    w_huber: float = 0.85,
    val_sample_weight: float = 1.75,
) -> dict[str, np.ndarray]:
    """Exact replica of our boosted Full-Fit TabM+PLR (RobustScaler, 8 seeds x K=32, SWA)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X_tr_all, _, X_te_all, X_ex_all = _fit_transform_fold(
        X_tv_raw, X_tv_raw[:2], X_pool_raw, X_test_raw, scaler_mode="robust", seed=base_seed
    )
    n_tv, d_total = X_tr_all.shape
    y_tr_t = torch.from_numpy(y_tv.astype(np.float32)).to(device)
    sw_np = np.where(sp_tv != 0, float(val_sample_weight), 1.0).astype(np.float32)
    sw_tr_t = torch.from_numpy(sw_np).to(device)

    eff_bs = min(256, max(64, n_tv // 5))
    warmup_ep = max(2, epochs // 6)
    swa_start = max(warmup_ep + 1, int(round(epochs * 0.65)))

    tv_preds, pl_preds, ex_preds = [], [], []
    for s_i in range(seeds):
        seed_s = base_seed + s_i * 1009
        np.random.seed(seed_s)
        torch.manual_seed(seed_s)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed_s)
        rng = np.random.default_rng(seed_s)

        if 0.0 < colsample < 1.0:
            cols = np.sort(rng.choice(d_total, size=max(16, int(round(d_total * colsample))), replace=False))
        else:
            cols = np.arange(d_total, dtype=np.int64)

        X_tr = X_tr_all[:, cols]
        X_pl = X_te_all[:, cols]
        X_ex = X_ex_all[:, cols]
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
        criterion = SpearmanBoostLoss(
            w_spearman=w_spearman,
            w_pearson=w_pearson,
            w_pairwise=w_pairwise,
            w_huber=w_huber,
            rank_taus=(0.15, 0.50),
            pair_tau=0.35,
            gap_power=1.0,
            tail_gamma=1.25,
        )
        decay_p, nodecay_p = [], []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim <= 1 or "bias" in name or "coefficients" in name or "adapter" in name or name.endswith((".r", ".s")):
                nodecay_p.append(p)
            else:
                decay_p.append(p)
        opt = torch.optim.AdamW(
            [{"params": decay_p, "weight_decay": 1e-2}, {"params": nodecay_p, "weight_decay": 0.0}],
            lr=8e-4,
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
                if idx.size < 32 and steps > 0:
                    continue
                idx_t = torch.from_numpy(idx).to(device=device, dtype=torch.long)
                xb = X_tr_t[idx_t] + torch.randn_like(X_tr_t[idx_t]) * 0.05
                opt.zero_grad(set_to_none=True)
                loss, _ = criterion(model(xb), y_tr_t[idx_t], sample_weights=sw_tr_t[idx_t])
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
            model.load_state_dict({k_n: (v / float(swa_n)).to(dtype=model.state_dict()[k_n].dtype) for k_n, v in swa_state.items()})

        tv_preds.append(_predict_in_batches(model, X_tr, device=device).mean(axis=1))
        pl_preds.append(_predict_in_batches(model, X_pl, device=device).mean(axis=1))
        ex_preds.append(_predict_in_batches(model, X_ex, device=device).mean(axis=1))

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {
        "tv": np.mean(np.stack(tv_preds, axis=0), axis=0).astype(np.float32),
        "pool": np.mean(np.stack(pl_preds, axis=0), axis=0).astype(np.float32),
        "test": np.mean(np.stack(ex_preds, axis=0), axis=0).astype(np.float32),
    }


def load_all_feature_families(data_dir: Path) -> dict[str, Any]:
    """Load baseline 263 Ultra-V2 features + all 6 new literature families (A..F) for trainval, pool, test."""
    tv_p = data_dir / "al_features_rf_detr_trainval.npz"
    pl_p = data_dir / "al_features_rf_detr_pool.npz"
    ex_p = data_dir / "al_features_rf_detr_test_eval.npz"

    tv = load_npz_dataset(tv_p)
    pl = load_npz_dataset(pl_p)
    ex_raw_ds = load_npz_dataset(ex_p)
    ex = _reindex_extra_dataset(list(tv["feature_names"]), ex_raw_ds)

    # Also load raw npz dicts for Family D/E extra arrays (ref_hs_obj_embs, img_recall_at_025, num_gt_boxes, sublosses)
    tv_npz = {k: v for k, v in np.load(tv_p, allow_pickle=True).items()}
    pl_npz = {k: v for k, v in np.load(pl_p, allow_pickle=True).items()}
    ex_npz = {k: v for k, v in np.load(ex_p, allow_pickle=True).items()}
    ex_npz["X_tabular"] = ex["X_tabular"]
    ex_npz["feature_names"] = np.asarray(ex["feature_names"])

    # Baseline 263 Ultra-V2 features (exact match with train_loss_predictor_tabpfn & tabm)
    st_tv = build_stateless_features(tv)
    st_pl = build_stateless_features(pl)
    st_ex = build_stateless_features(ex)
    tr_idx = np.arange(tv["X_tabular"].shape[0], dtype=np.int64)
    va_dummy = tr_idx[:2]

    X_tv_u, _, X_pl_u, u_names = build_ultra_features_per_fold(tv, pl, tr_idx, va_dummy, st_tv, st_pl)
    _, _, X_ex_u, _ = build_ultra_features_per_fold(tv, ex, tr_idx, va_dummy, st_tv, st_ex)
    cls_names = [f"cls_max_conf_{c}" for c in range(tv["class_max_conf"].shape[1])]
    X_tv_base = np.concatenate([X_tv_u, tv["class_max_conf"]], axis=1).astype(np.float32)
    X_pl_base = np.concatenate([X_pl_u, pl["class_max_conf"]], axis=1).astype(np.float32)
    X_ex_base = np.concatenate([X_ex_u, ex["class_max_conf"]], axis=1).astype(np.float32)
    base_names = u_names + cls_names

    # Families A, B, C (GPU-extracted 56 features)
    gpu_tv_X, gpu_names = load_gpu_extra_features(data_dir / "lit_extra_features_trainval.npz")
    gpu_pl_X, _ = load_gpu_extra_features(data_dir / "lit_extra_features_pool.npz")
    gpu_ex_X, _ = load_gpu_extra_features(data_dir / "lit_extra_features_test_eval.npz")

    fam_A_tv, fam_A_n = _select_cols(gpu_tv_X, gpu_names, FAMILY_A_NAMES)
    fam_A_pl, _ = _select_cols(gpu_pl_X, gpu_names, FAMILY_A_NAMES)
    fam_A_ex, _ = _select_cols(gpu_ex_X, gpu_names, FAMILY_A_NAMES)

    fam_B_tv, fam_B_n = _select_cols(gpu_tv_X, gpu_names, FAMILY_B_NAMES)
    fam_B_pl, _ = _select_cols(gpu_pl_X, gpu_names, FAMILY_B_NAMES)
    fam_B_ex, _ = _select_cols(gpu_ex_X, gpu_names, FAMILY_B_NAMES)

    fam_C_tv, fam_C_n = _select_cols(gpu_tv_X, gpu_names, FAMILY_C_NAMES)
    fam_C_pl, _ = _select_cols(gpu_pl_X, gpu_names, FAMILY_C_NAMES)
    fam_C_ex, _ = _select_cols(gpu_ex_X, gpu_names, FAMILY_C_NAMES)

    # Family D (28 Manifold OOD features)
    d_mats, fam_D_n = build_family_d(tv_npz, [pl_npz, ex_npz], tr_idx)
    fam_D_tv, fam_D_pl, fam_D_ex = d_mats[0], d_mats[1], d_mats[2]

    # Family E (14 strict OOF/LOO Multi-Task Embedding Projections)
    e_mats, fam_E_n = build_family_e(tv_npz, [pl_npz, ex_npz], tr_idx)
    fam_E_tv, fam_E_pl, fam_E_ex = e_mats[0], e_mats[1], e_mats[2]

    # Family F (12 Calibrated Physics / PPAL / Tail-Linearizing Interactions)
    raw_fn = list(tv["feature_names"])
    fam_F_tv, fam_F_n = build_family_f(tv["X_tabular"], raw_fn, gpu_tv_X, gpu_names, fam_E_tv, fam_E_n)
    fam_F_pl, _ = build_family_f(pl["X_tabular"], raw_fn, gpu_pl_X, gpu_names, fam_E_pl, fam_E_n)
    fam_F_ex, _ = build_family_f(ex["X_tabular"], raw_fn, gpu_ex_X, gpu_names, fam_E_ex, fam_E_n)

    families = {
        "A": (fam_A_tv, fam_A_pl, fam_A_ex, fam_A_n),
        "B": (fam_B_tv, fam_B_pl, fam_B_ex, fam_B_n),
        "C": (fam_C_tv, fam_C_pl, fam_C_ex, fam_C_n),
        "D": (fam_D_tv, fam_D_pl, fam_D_ex, fam_D_n),
        "E": (fam_E_tv, fam_E_pl, fam_E_ex, fam_E_n),
        "F": (fam_F_tv, fam_F_pl, fam_F_ex, fam_F_n),
    }

    # Optional Family G (28 SAHI 2x2 Tiling + 512px Flip + 320px Scale-Cliff) + Family H (8-view interactions)
    sahi_tv_p = data_dir / "lit_sahi_features_trainval.npz"
    sahi_pl_p = data_dir / "lit_sahi_features_pool.npz"
    sahi_ex_p = data_dir / "lit_sahi_features_test_eval.npz"
    if sahi_tv_p.is_file() and sahi_pl_p.is_file() and sahi_ex_p.is_file():
        fam_G_tv, fam_G_n = load_gpu_extra_features(sahi_tv_p)
        fam_G_pl, _ = load_gpu_extra_features(sahi_pl_p)
        fam_G_ex, _ = load_gpu_extra_features(sahi_ex_p)
        families["G"] = (fam_G_tv, fam_G_pl, fam_G_ex, fam_G_n)

        def _build_family_h(X_tab: np.ndarray, X_g1: np.ndarray, X_g2: np.ndarray) -> tuple[np.ndarray, list[str]]:
            def _c(X: np.ndarray, ns: list[str], k: str) -> np.ndarray:
                return np.nan_to_num(X[:, ns.index(k)], nan=0.0).astype(np.float32) if k in ns else np.zeros(X.shape[0], dtype=np.float32)

            inv_obj = _c(X_tab, raw_fn, "rf_inv_soft_obj_count")
            fe_base = _c(X_tab, raw_fn, "rf_free_energy_cw")
            iabce_base = _c(X_tab, raw_fn, "rf_final_exp_iabce")
            l1_st = _c(X_tab, raw_fn, "rf_l1_sum_stages_cw")
            giou_st = _c(X_tab, raw_fn, "rf_giou_sum_stages_cw")
            flip_giou = _c(X_tab, raw_fn, "tta_rf_final_giou_instab_cw")
            flip_l1 = _c(X_tab, raw_fn, "tta_rf_final_box_l1_cw")
            sc_giou = _c(X_tab, raw_fn, "tta_scale_final_giou_instab_cw")
            sc_l1 = _c(X_tab, raw_fn, "tta_scale_final_box_l1_cw")

            hi_fe = _c(X_g1, gpu_names, "lit_hi_free_energy_cw")
            hi_iabce = _c(X_g1, gpu_names, "lit_hi_expected_iabce")
            hi_giou = _c(X_g1, gpu_names, "lit_hi_giou_instab_cw")
            hi_l1 = _c(X_g1, gpu_names, "lit_hi_box_l1_cw")
            hi_unm = _c(X_g1, gpu_names, "lit_hi_unmatched_prob_sum")
            n_fe = _c(X_g1, gpu_names, "lit_noise_free_energy_cw")
            n_iabce = _c(X_g1, gpu_names, "lit_noise_expected_iabce")
            n_giou = _c(X_g1, gpu_names, "lit_noise_giou_instab_cw")
            n_l1 = _c(X_g1, gpu_names, "lit_noise_box_l1_cw")
            sh_iabce = _c(X_g1, gpu_names, "lit_shift_expected_iabce")
            sh_giou = _c(X_g1, gpu_names, "lit_shift_giou_instab_cw")
            sh_l1 = _c(X_g1, gpu_names, "lit_shift_box_l1_cw")
            mv_std = _c(X_g1, gpu_names, "lit_mv_box_coord_std_cw")

            sahi_fe = _c(X_g2, fam_G_n, "lit_sahi_free_energy_cw")
            sahi_iabce = _c(X_g2, fam_G_n, "lit_sahi_expected_iabce")
            sahi_giou = _c(X_g2, fam_G_n, "lit_sahi_giou_instab_cw")
            sahi_l1 = _c(X_g2, fam_G_n, "lit_sahi_box_l1_cw")
            sahi_unm = _c(X_g2, fam_G_n, "lit_sahi_unmatched_prob_sum")
            sahi_unm_sm = _c(X_g2, fam_G_n, "lit_sahi_unmatched_small_prob_sum")
            hif_fe = _c(X_g2, fam_G_n, "lit_hi512_flip_free_energy_cw")
            hif_iabce = _c(X_g2, fam_G_n, "lit_hi512_flip_expected_iabce")
            hif_giou = _c(X_g2, fam_G_n, "lit_hi512_flip_giou_instab_cw")
            hif_l1 = _c(X_g2, fam_G_n, "lit_hi512_flip_box_l1_cw")
            lo_fe = _c(X_g2, fam_G_n, "lit_lo320_free_energy_cw")
            lo_iabce = _c(X_g2, fam_G_n, "lit_lo320_expected_iabce")
            lo_giou = _c(X_g2, fam_G_n, "lit_lo320_giou_instab_cw")
            lo_l1 = _c(X_g2, fam_G_n, "lit_lo320_box_l1_cw")

            fe_8v = (fe_base + hi_fe + hif_fe + n_fe + lo_fe + sahi_fe) / 6.0
            iabce_8v = (iabce_base + hi_iabce + hif_iabce + n_iabce + sh_iabce + lo_iabce + sahi_iabce) / 7.0
            giou_all = (flip_giou + sc_giou + hi_giou + hif_giou + n_giou + sh_giou + lo_giou + sahi_giou) / 8.0
            l1_all = (flip_l1 + sc_l1 + hi_l1 + hif_l1 + n_l1 + sh_l1 + lo_l1 + sahi_l1) / 8.0
            fn_ms = hi_unm + sahi_unm + sahi_unm_sm
            sc_8v = 5.0 * (l1_st + 2.5 * l1_all + 2.0 * mv_std) + 2.0 * (giou_st + 2.0 * giou_all) + 2.0 * iabce_8v + fe_8v + 0.4 * fn_ms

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
            return np.nan_to_num(np.stack([hd[k] for k in hn], axis=1), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32), hn

        fam_H_tv, fam_H_n = _build_family_h(tv["X_tabular"], gpu_tv_X, fam_G_tv)
        fam_H_pl, _ = _build_family_h(pl["X_tabular"], gpu_pl_X, fam_G_pl)
        fam_H_ex, _ = _build_family_h(ex["X_tabular"], gpu_ex_X, fam_G_ex)
        families["H"] = (fam_H_tv, fam_H_pl, fam_H_ex, fam_H_n)

    return {
        "tv": tv,
        "pl": pl,
        "ex": ex,
        "y_tv": tv["y_mat"][:, 0].astype(np.float32),
        "y_pl": pl["y_mat"][:, 0].astype(np.float32),
        "y_ex": ex["y_mat"][:, 0].astype(np.float32),
        "sp_tv": tv["split_ids"].astype(np.int64),
        "base": (X_tv_base, X_pl_base, X_ex_base, base_names),
        "families": families,
    }


def select_nonredundant_features(
    X_tv_cand: np.ndarray,
    X_pl_cand: np.ndarray,
    X_ex_cand: np.ndarray,
    cand_names: list[str],
    y_tv: np.ndarray,
    X_tv_base: np.ndarray,
    max_k: int = 35,
    corr_thresh: float = 0.94,
    use_residual_rank: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Select top-K orthogonal literature features strictly using train+val (zero pool leakage)."""
    from sklearn.linear_model import RidgeCV
    from sklearn.preprocessing import StandardScaler

    sc = StandardScaler().fit(np.nan_to_num(X_tv_base, nan=0.0))
    Xb_s = sc.transform(np.nan_to_num(X_tv_base, nan=0.0))
    # OOF-like regularized residual on train+val using GCV Ridge on baseline 263 features
    reg = RidgeCV(alphas=np.logspace(1, 5, 13)).fit(Xb_s, y_tv)
    resid_tv = y_tv - reg.predict(Xb_s)

    scores = []
    for j in range(X_tv_cand.shape[1]):
        v = np.nan_to_num(X_tv_cand[:, j], nan=0.0)
        if np.std(v) < 1e-8:
            scores.append(-1.0)
            continue
        sp = abs(float(spearmanr(v, y_tv).statistic))
        pr = abs(float(pearsonr(v, y_tv).statistic))
        if use_residual_rank:
            sr = abs(float(spearmanr(v, resid_tv).statistic))
            rr = abs(float(pearsonr(v, resid_tv).statistic))
            score = 0.35 * sp + 0.35 * pr + 0.30 * (sr + rr)
        else:
            score = 0.5 * sp + 0.5 * pr
        scores.append(score if np.isfinite(score) else -1.0)

    order = np.argsort(-np.asarray(scores))
    chosen: list[int] = []
    # Pre-normalize candidate cols for fast redundancy check
    C_norm = np.nan_to_num(X_tv_cand, nan=0.0).astype(np.float64)
    C_norm = C_norm - C_norm.mean(axis=0, keepdims=True)
    C_std = np.maximum(C_norm.std(axis=0, keepdims=True), 1e-8)
    C_z = C_norm / C_std

    for idx in order:
        if scores[idx] <= 0.0:
            continue
        if chosen:
            corrs = np.abs((C_z[:, chosen].T @ C_z[:, idx]) / len(y_tv))
            if float(np.max(corrs)) >= corr_thresh:
                continue
        chosen.append(int(idx))
        if len(chosen) >= max_k:
            break

    return (
        X_tv_cand[:, chosen],
        X_pl_cand[:, chosen],
        X_ex_cand[:, chosen],
        [cand_names[i] for i in chosen],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Literature feature research ablation on TabPFN v3.5, TabM & 50/50 Ensemble.")
    parser.add_argument("--data-dir", type=Path, default=Path("data_bench_al_tabpfn_4add"))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/rf_detr/feature_research_v3"))
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument(
        "--configs",
        nargs="+",
        default=[
            "baseline_263",
            "plus_A_hires512",
            "plus_B_laal_shift_mv",
            "plus_C_clutter_detr",
            "plus_D_manifold_ood",
            "plus_E_oof_emb",
            "plus_F_physics_cal",
            "plus_ABC_gpu56",
            "plus_ABCD_unsup84",
            "plus_ABCDEF_all110",
            "plus_curated_top30",
            "plus_curated_top45",
        ],
    )
    parser.add_argument("--tabm-seeds", type=int, default=8)
    parser.add_argument("--tabm-epochs", type=int, default=18)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    bundle = load_all_feature_families(args.data_dir)
    X_tv_base, X_pl_base, X_ex_base, base_names = bundle["base"]
    y_tv, y_pl, y_ex = bundle["y_tv"], bundle["y_pl"], bundle["y_ex"]
    sp_tv = bundle["sp_tv"]
    fams = bundle["families"]

    # Load baseline ensemble predictions (if present) for residual audit
    tp_base_p = Path("runs/rf_detr/compare_fullfit_tabm_vs_tabpfn/tabpfn_v3_5/test_predictions.npz")
    tm_base_p = Path("runs/rf_detr/compare_fullfit_tabm_vs_tabpfn/tabm_plr_fullfit/test_predictions.npz")
    err_pl = None
    if tp_base_p.is_file() and tm_base_p.is_file():
        yp_p = np.load(tp_base_p, allow_pickle=True)["pred_loss_total"]
        yp_m = np.load(tm_base_p, allow_pickle=True)["pred_loss_total"]
        err_pl = y_pl - 0.5 * (yp_p + yp_m)

    # Full audit table of all candidate new literature features
    avail_fams = tuple(k for k in ("A", "B", "C", "D", "E", "F", "G", "H") if k in fams)
    audit_rows = []
    for fkey in avail_fams:
        Xtv_f, Xpl_f, Xex_f, fnames = fams[fkey]
        for j, fn in enumerate(fnames):
            vt, vp, ve = Xtv_f[:, j], Xpl_f[:, j], Xex_f[:, j]
            st = float(spearmanr(vt, y_tv).statistic) if np.std(vt) > 1e-8 else 0.0
            pt = float(pearsonr(vt, y_tv).statistic) if np.std(vt) > 1e-8 else 0.0
            sp = float(spearmanr(vp, y_pl).statistic) if np.std(vp) > 1e-8 else 0.0
            pp = float(pearsonr(vp, y_pl).statistic) if np.std(vp) > 1e-8 else 0.0
            se = float(spearmanr(ve, y_ex).statistic) if np.std(ve) > 1e-8 else 0.0
            sr = float(spearmanr(vp, err_pl).statistic) if (err_pl is not None and np.std(vp) > 1e-8) else 0.0
            pr = float(pearsonr(vp, err_pl).statistic) if (err_pl is not None and np.std(vp) > 1e-8) else 0.0
            audit_rows.append(
                {
                    "family": fkey,
                    "name": fn,
                    "tv_spearman": st,
                    "tv_pearson": pt,
                    "pool_spearman": sp,
                    "pool_pearson": pp,
                    "test_spearman": se,
                    "pool_resid_spearman": sr,
                    "pool_resid_pearson": pr,
                }
            )

    (args.out_dir / "feature_audit_all.json").write_text(json.dumps(audit_rows, indent=2) + "\n", encoding="utf-8")
    if args.audit_only:
        print(f"=== Audited {len(audit_rows)} New Literature Features across Families {avail_fams} ===")
        for fkey in avail_fams:
            sub = [r for r in audit_rows if r["family"] == fkey]
            sub.sort(key=lambda r: abs(r["pool_spearman"]) + abs(r["pool_pearson"]), reverse=True)
            print(f"\n--- Family {fkey} ({len(sub)} features) — top by |ρ|+|r| on Pool ---")
            for r in sub:
                print(
                    f"  {r['name']:34s} | tv ρ={r['tv_spearman']:+.3f} r={r['tv_pearson']:+.3f} "
                    f"| pl ρ={r['pool_spearman']:+.3f} r={r['pool_pearson']:+.3f} "
                    f"| resid ρ={r['pool_resid_spearman']:+.3f} r={r['pool_resid_pearson']:+.3f}"
                )
        return

    # Assemble candidate pools
    all_new_tv = np.concatenate([fams[k][0] for k in avail_fams], axis=1)
    all_new_pl = np.concatenate([fams[k][1] for k in avail_fams], axis=1)
    all_new_ex = np.concatenate([fams[k][2] for k in avail_fams], axis=1)
    all_new_names = sum([fams[k][3] for k in avail_fams], [])

    unsup_fams = tuple(k for k in ("A", "B", "C", "D", "F", "G", "H") if k in fams)
    unsup_tv = np.concatenate([fams[k][0] for k in unsup_fams], axis=1)
    unsup_pl = np.concatenate([fams[k][1] for k in unsup_fams], axis=1)
    unsup_ex = np.concatenate([fams[k][2] for k in unsup_fams], axis=1)
    unsup_names = sum([fams[k][3] for k in unsup_fams], [])

    SHARP_D_NAMES = [
        "lit_ash_top10_p4",
        "lit_ash_top10_p5",
        "lit_react_excess_hs",
        "lit_hoyer_sparsity_hs",
        "lit_hoyer_sparsity_p5",
        "lit_emb_hs_l2_norm",
        "lit_emb_hs_over_p5_norm",
        "lit_emb_p4_l2_norm",
        "lit_vim_ratio_hs",
        "lit_vim_res_p5",
        "lit_hs_obj_bank_d1",
        "lit_rmd_hs",
        "lit_lid_p5",
    ]

    def _get_config_matrices(cfg_name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
        if cfg_name == "baseline_263":
            return X_tv_base, X_pl_base, X_ex_base, base_names
        if cfg_name.startswith("plus_curated_top"):
            k = int(cfg_name.replace("plus_curated_top", ""))
            # Optional suffix `_noE` excludes supervised Family E
            if cfg_name.endswith("_noE"):
                pass
            c_tv, c_pl, c_ex, c_n = select_nonredundant_features(
                all_new_tv, all_new_pl, all_new_ex, all_new_names, y_tv, X_tv_base, max_k=k, corr_thresh=0.92
            )
            return (
                np.concatenate([X_tv_base, c_tv], axis=1),
                np.concatenate([X_pl_base, c_pl], axis=1),
                np.concatenate([X_ex_base, c_ex], axis=1),
                base_names + c_n,
            )
        if cfg_name.startswith("plus_unsup_top"):
            k = int(cfg_name.replace("plus_unsup_top", ""))
            c_tv, c_pl, c_ex, c_n = select_nonredundant_features(
                unsup_tv, unsup_pl, unsup_ex, unsup_names, y_tv, X_tv_base, max_k=k, corr_thresh=0.92
            )
            return (
                np.concatenate([X_tv_base, c_tv], axis=1),
                np.concatenate([X_pl_base, c_pl], axis=1),
                np.concatenate([X_ex_base, c_ex], axis=1),
                base_names + c_n,
            )
        if cfg_name in ("plus_ABCF_sharpD", "plus_ABCGFH_sharpD", "plus_ABGH_sharpD", "plus_ABCGH_sharpD", "plus_ABCGFH_top5D"):
            base_keys = {
                "plus_ABCF_sharpD": ["A", "B", "C", "F"],
                "plus_ABGH_sharpD": ["A", "B", "G", "H"],
                "plus_ABCGH_sharpD": ["A", "B", "C", "G", "H"],
                "plus_ABCGFH_sharpD": ["A", "B", "C", "F", "G", "H"],
                "plus_ABCGFH_top5D": ["A", "B", "C", "F", "G", "H"],
            }[cfg_name]
            d_keep = (
                [
                    "lit_ash_top10_p4",
                    "lit_ash_top10_p5",
                    "lit_emb_hs_l2_norm",
                    "lit_emb_hs_over_p5_norm",
                    "lit_vim_res_p5",
                ]
                if cfg_name == "plus_ABCGFH_top5D"
                else SHARP_D_NAMES
            )
            sd_tv, sd_n = _select_cols(fams["D"][0], fams["D"][3], d_keep)
            sd_pl, _ = _select_cols(fams["D"][1], fams["D"][3], d_keep)
            sd_ex, _ = _select_cols(fams["D"][2], fams["D"][3], d_keep)
            Xtv = np.concatenate([X_tv_base] + [fams[k][0] for k in base_keys] + [sd_tv], axis=1)
            Xpl = np.concatenate([X_pl_base] + [fams[k][1] for k in base_keys] + [sd_pl], axis=1)
            Xex = np.concatenate([X_ex_base] + [fams[k][2] for k in base_keys] + [sd_ex], axis=1)
            nms = list(base_names) + sum([fams[k][3] for k in base_keys], []) + sd_n
            return Xtv, Xpl, Xex, nms

        if cfg_name == "plus_sharp_lit45":
            sharp_names = [
                # Family A (High-Res 512px — 11)
                "lit_hi_free_energy_cw",
                "lit_hi_expected_iabce",
                "lit_hi_fg_prob_mean",
                "lit_hi_hungarian_cost_mean",
                "lit_hi_giou_instab_cw",
                "lit_hi_box_l1_cw",
                "lit_hi_hungarian_cost_max",
                "lit_hi_cls_jsd_cw",
                "lit_hi_unmatched_prob_sum",
                "lit_hi_unmatched_small_prob_sum",
                "lit_hi_minus_base_fg_prob",
                # Family B (LAAL Noise + ViT Half-Patch Shift + 5-View BALD — 12)
                "lit_mv_free_energy_mean",
                "lit_mv_expected_iabce_mean",
                "lit_mv_fg_prob_min",
                "lit_shift_hungarian_cost_mean",
                "lit_shift_giou_instab_cw",
                "lit_shift_box_l1_cw",
                "lit_noise_giou_instab_cw",
                "lit_noise_hungarian_cost_mean",
                "lit_noise_free_energy_cw",
                "lit_mv_box_coord_std_cw",
                "lit_mv_box_iou_instab_cw",
                "lit_mv_prob_bald_mi_cw",
                "lit_mv_count_cv",
                "lit_mv_total_unmatched_mass",
                # Family C (DETR Query Competition + NMS + Clutter + Edge Align — 7)
                "lit_query_hungarian_margin_cw",
                "lit_bg_near_miss_energy",
                "lit_nms_drop_ratio",
                "lit_box_spatial_nn_dist_mean",
                "lit_box_log_area_std",
                "lit_box_edge_grad_ratio_cw",
                "lit_unexplained_edge_density",
                # Family D (ASH, ReAct, Hoyer, ViM, RMD, LID, ObjBank, Norms — 9)
                "lit_ash_top10_p4",
                "lit_ash_top10_p5",
                "lit_react_excess_hs",
                "lit_hoyer_sparsity_hs",
                "lit_emb_hs_l2_norm",
                "lit_emb_hs_over_p5_norm",
                "lit_vim_ratio_hs",
                "lit_vim_res_p5",
                "lit_hs_obj_bank_d1",
                # Family E (Strict LOO Multi-Task Embedding Projections — 5)
                "lit_oof_hs_ridge_total",
                "lit_oof_hs_ridge_giou",
                "lit_oof_hs_ridge_fn_risk",
                "lit_oof_hs_ridge_log_gt",
                "lit_oof_nw_hs_loss_mean",
                # Family F (5-View SetCriterion + PPAL + Tail Linearizer + Fixes — 6)
                "lit_setcrit_mv_total_proxy",
                "lit_setcrit_mv_loc_proxy",
                "lit_tail_exp_energy_x_giou",
                "lit_ppal_diff_cal_unc",
                "lit_fn_risk_composite",
                "lit_fix_single_dom_x_area",
            ]
            c_tv, c_n = _select_cols(all_new_tv, all_new_names, sharp_names)
            c_pl, _ = _select_cols(all_new_pl, all_new_names, sharp_names)
            c_ex, _ = _select_cols(all_new_ex, all_new_names, sharp_names)
            return (
                np.concatenate([X_tv_base, c_tv], axis=1),
                np.concatenate([X_pl_base, c_pl], axis=1),
                np.concatenate([X_ex_base, c_ex], axis=1),
                base_names + c_n,
            )

        fam_map = {
            "plus_A_hires512": ["A"],
            "plus_B_laal_shift_mv": ["B"],
            "plus_C_clutter_detr": ["C"],
            "plus_D_manifold_ood": ["D"],
            "plus_E_oof_emb": ["E"],
            "plus_F_physics_cal": ["F"],
            "plus_G_sahi28": ["G"],
            "plus_H_8view10": ["H"],
            "plus_AG_multiscale": ["A", "G"],
            "plus_AB_tta40": ["A", "B"],
            "plus_ABG_tta68": ["A", "B", "G"],
            "plus_ABC_gpu56": ["A", "B", "C"],
            "plus_ABCD_unsup84": ["A", "B", "C", "D"],
            "plus_ABCF_noDE": ["A", "B", "C", "F"],
            "plus_ABCGH_noDF": ["A", "B", "C", "G", "H"],
            "plus_ABCGFH_noDE": ["A", "B", "C", "F", "G", "H"],
            "plus_ABDF_noCE": ["A", "B", "D", "F"],
            "plus_ABCDF_noE": ["A", "B", "C", "D", "F"],
            "plus_ABCGDFH_noE": ["A", "B", "C", "D", "F", "G", "H"],
            "plus_ABCEF_noD": ["A", "B", "C", "E", "F"],
            "plus_ABCDEF_all110": ["A", "B", "C", "D", "E", "F"],
            "plus_ALL_A_to_H": ["A", "B", "C", "D", "E", "F", "G", "H"],
        }
        if cfg_name not in fam_map:
            raise ValueError(f"Unknown config: {cfg_name}")
        keys = fam_map[cfg_name]
        Xtv = np.concatenate([X_tv_base] + [fams[k][0] for k in keys], axis=1)
        Xpl = np.concatenate([X_pl_base] + [fams[k][1] for k in keys], axis=1)
        Xex = np.concatenate([X_ex_base] + [fams[k][2] for k in keys], axis=1)
        nms = list(base_names) + sum([fams[k][3] for k in keys], [])
        return Xtv, Xpl, Xex, nms

    results_path = args.out_dir / "ablation_results.json"
    all_results: dict[str, Any] = {}
    if results_path.is_file():
        all_results = json.loads(results_path.read_text(encoding="utf-8"))

    for cfg in args.configs:
        t0 = time.perf_counter()
        Xtv, Xpl, Xex, nms = _get_config_matrices(cfg)
        n_new = len(nms) - len(base_names)
        print(f"\n========================================================================")
        print(f" Config: {cfg} | total_feats={len(nms)} (263 base + {n_new} new)")
        print(f"========================================================================", flush=True)

        p_tabpfn = run_tabpfn_fullfit(Xtv, y_tv, Xpl, Xex, target_transform="raw", seed=args.seed)
        p_tabm = run_tabm_fullfit(
            Xtv, y_tv, sp_tv, Xpl, Xex, seeds=args.tabm_seeds, epochs=args.tabm_epochs, base_seed=args.seed
        )
        p_ens = {k: 0.5 * p_tabpfn[k] + 0.5 * p_tabm[k] for k in ("tv", "pool", "test")}

        cfg_res = {
            "n_total_features": len(nms),
            "n_new_features": n_new,
            "new_feature_names": nms[len(base_names) :],
            "elapsed_sec": time.perf_counter() - t0,
            "pool": {
                "tabpfn": compute_metrics(y_pl, p_tabpfn["pool"]),
                "tabm": compute_metrics(y_pl, p_tabm["pool"]),
                "ens50": compute_metrics(y_pl, p_ens["pool"]),
            },
            "test": {
                "tabpfn": compute_metrics(y_ex, p_tabpfn["test"]),
                "tabm": compute_metrics(y_ex, p_tabm["test"]),
                "ens50": compute_metrics(y_ex, p_ens["test"]),
            },
        }
        all_results[cfg] = cfg_res
        results_path.write_text(json.dumps(all_results, indent=2) + "\n", encoding="utf-8")

        # Save predictions bundle for every config so we can plot any winner directly
        pred_dir = args.out_dir / "preds" / cfg
        pred_dir.mkdir(parents=True, exist_ok=True)
        pl_splits = bundle["pl"].get("split_names", np.full(len(y_pl), "pool"))
        ex_splits = bundle["ex"].get("split_names", np.full(len(y_ex), "test"))
        for mname, pdict in [("tabpfn", p_tabpfn), ("tabm", p_tabm), ("ens50", p_ens)]:
            np.savez_compressed(
                pred_dir / f"{mname}_pool.npz",
                y_loss_total_true=y_pl,
                pred_loss_total=pdict["pool"],
                image_ids=bundle["pl"]["image_ids"],
                splits=pl_splits,
            )
            np.savez_compressed(
                pred_dir / f"{mname}_test.npz",
                y_loss_total_true=y_ex,
                pred_loss_total=pdict["test"],
                image_ids=bundle["ex"]["image_ids"],
                splits=ex_splits,
            )

        for split_lbl in ("pool", "test"):
            tp_m = cfg_res[split_lbl]["tabpfn"]
            tm_m = cfg_res[split_lbl]["tabm"]
            en_m = cfg_res[split_lbl]["ens50"]
            print(
                f"  [{split_lbl.upper():4s}] "
                f"TabPFN: ρ={tp_m['spearman']:.4f} r={tp_m['pearson']:.4f} T100={tp_m['top100_mean']:.3f} | "
                f"TabM: ρ={tm_m['spearman']:.4f} r={tm_m['pearson']:.4f} T100={tm_m['top100_mean']:.3f} | "
                f"ENS50: ρ={en_m['spearman']:.4f} r={en_m['pearson']:.4f} T100={en_m['top100_mean']:.3f}",
                flush=True,
            )


if __name__ == "__main__":
    main()

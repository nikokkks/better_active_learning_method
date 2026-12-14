#!/usr/bin/env python3
"""Leakage-free Literature Feature Engineering V3 (Families A..F) for RF-DETR Loss Prediction.

Preserves 100% of existing Ultra-V2 features (263 columns) and adds modular,
literature-grounded feature families:
  - Family A (15): High-Resolution 512px Upscale TTA (False-Negative & Small-Object Discovery)
  - Family B (24): LAAL Noise+Photometric TTA, ViT Half-Patch Shift Equivariance & 5-View BALD
  - Family C (16): Box-Edge Alignment, Rosenholtz Visual Clutter, Roy NMS Suppression & DETR Query Competition
  - Family D (25): Deep Embedding Manifold OOD — ViM (CVPR'22), LID (ICLR'18), RMD (Ren'21),
                   Deep kNN & Maha on unused P3/P4 (ICML'22), Object-Bank kNN & Multi-Scale Feature Norms
  - Family E (14): Strict LOO/OOF Multi-Task Latent Embedding Projections (total, box, cls, giou,
                   FN-risk = 1-recall, log1p(num_gt) -> FN-count gap, Nadaraya-Watson mean/std, PLS-2)
  - Family F (12): Bug-Fixed Interactions, PPAL Difficulty Calibration (CVPR'24), 5-View SetCriterion
                   Analytical Proxies & Upper-Tail Linearizing Interactions (Pearson r + Spearman rho)
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

EPS = 1e-8

FAMILY_A_NAMES: list[str] = [
    "lit_hi_unmatched_prob_sum",
    "lit_hi_unmatched_prob_max",
    "lit_hi_unmatched_small_prob_sum",
    "lit_hi_det_count_gain",
    "lit_hi_soft_obj_gain",
    "lit_hi_hungarian_cost_mean",
    "lit_hi_hungarian_cost_max",
    "lit_hi_giou_instab_cw",
    "lit_hi_box_l1_cw",
    "lit_hi_cls_jsd_cw",
    "lit_hi_enc_hungarian_cost",
    "lit_hi_expected_iabce",
    "lit_hi_fg_prob_mean",
    "lit_hi_free_energy_cw",
    "lit_hi_minus_base_fg_prob",
]

FAMILY_B_NAMES: list[str] = [
    "lit_noise_hungarian_cost_mean",
    "lit_noise_hungarian_cost_max",
    "lit_noise_giou_instab_cw",
    "lit_noise_box_l1_cw",
    "lit_noise_unmatched_prob_sum",
    "lit_noise_cls_jsd_cw",
    "lit_noise_fg_prob_mean",
    "lit_noise_free_energy_cw",
    "lit_noise_expected_iabce",
    "lit_noise_conf_drop",
    "lit_shift_hungarian_cost_mean",
    "lit_shift_giou_instab_cw",
    "lit_shift_box_l1_cw",
    "lit_shift_unmatched_prob_sum",
    "lit_shift_fg_prob_mean",
    "lit_shift_expected_iabce",
    "lit_mv_box_coord_std_cw",
    "lit_mv_box_iou_instab_cw",
    "lit_mv_prob_bald_mi_cw",
    "lit_mv_count_cv",
    "lit_mv_total_unmatched_mass",
    "lit_mv_free_energy_mean",
    "lit_mv_free_energy_std",
    "lit_mv_fg_prob_min",
    "lit_mv_expected_iabce_mean",
]

FAMILY_C_NAMES: list[str] = [
    "lit_box_edge_grad_ratio_cw",
    "lit_box_fg_bg_color_contrast_cw",
    "lit_box_border_perim_frac_cw",
    "lit_unexplained_edge_density",
    "lit_unexplained_edge_ratio",
    "lit_unexplained_high_grad_frac",
    "lit_img_subband_entropy",
    "lit_img_feature_congestion",
    "lit_nms_suppressed_prob_sum",
    "lit_nms_drop_ratio",
    "lit_query_hungarian_margin_cw",
    "lit_query_box_oscillation_cw",
    "lit_dec_prob_slope_last_cw",
    "lit_bg_near_miss_energy",
    "lit_box_spatial_nn_dist_mean",
    "lit_box_log_area_std",
]


def _l2_norm(x: np.ndarray) -> np.ndarray:
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-6)


def _clean(x: np.ndarray) -> np.ndarray:
    return np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def _get_col(X: np.ndarray, names: list[str], col: str, default: float = 0.0) -> np.ndarray:
    if col in names:
        return _clean(X[:, names.index(col)])
    return np.full(X.shape[0], default, dtype=np.float32)


def load_gpu_extra_features(npz_path: Path) -> tuple[np.ndarray, list[str]]:
    d = np.load(npz_path, allow_pickle=True)
    return _clean(d["X_extra"]), [str(x) for x in d["feature_names"]]


def _select_cols(X: np.ndarray, all_names: list[str], keep_names: list[str]) -> tuple[np.ndarray, list[str]]:
    idxs = [all_names.index(n) for n in keep_names if n in all_names]
    out_names = [all_names[i] for i in idxs]
    return X[:, idxs].astype(np.float32), out_names


# ---------------------------------------------------------------------------
# Family D: Unsupervised Deep Manifold OOD (ViM, LID, RMD, Deep kNN, Norms)
# ---------------------------------------------------------------------------


def _vim_residual(E_tr: np.ndarray, queries: list[np.ndarray], k: int) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """ViM orthogonal subspace residual norm & ratio (Wang et al., CVPR 2022)."""
    E_tr_c = _clean(E_tr).astype(np.float64)
    mu = E_tr_c.mean(axis=0, keepdims=True)
    Xc = E_tr_c - mu
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    ke = max(1, min(k, Vt.shape[0] - 1))
    U = Vt[:ke].T  # [D, ke]
    res_norms, res_ratios = [], []
    for Q in queries:
        Qc = _clean(Q).astype(np.float64) - mu
        proj = (Qc @ U) @ U.T
        resid = Qc - proj
        rn = np.linalg.norm(resid, axis=1)
        tot = np.linalg.norm(Qc, axis=1)
        res_norms.append(rn.astype(np.float32))
        res_ratios.append((rn / np.maximum(tot, 1e-6)).astype(np.float32))
    return res_norms, res_ratios


def _lid_and_knn(
    E_tr: np.ndarray,
    queries: list[tuple[np.ndarray, bool]],
    k_lid: int = 20,
) -> list[dict[str, np.ndarray]]:
    """LID MLE (Ma et al., ICLR 2018) + Deep Cosine kNN (Sun et al., ICML 2022)."""
    Ref = _l2_norm(E_tr)
    outs = []
    for Q_raw, is_loo in queries:
        Q = _l2_norm(Q_raw)
        sim = Q @ Ref.T
        if is_loo:
            np.fill_diagonal(sim, -1e9)
        # Cosine distance in [0, 2]
        dist = np.clip(1.0 - sim, 0.0, 2.0)
        k = max(3, min(k_lid, Ref.shape[0] - (1 if is_loo else 0)))
        part_idx = np.argpartition(dist, kth=k - 1, axis=1)[:, :k]
        top_d = np.sort(np.take_along_axis(dist, part_idx, axis=1), axis=1)  # ascending [N, k]

        d1 = top_d[:, 0]
        d5 = top_d[:, : min(5, k)].mean(axis=1)
        d15 = top_d[:, : min(15, k)].mean(axis=1)
        dk = np.maximum(top_d[:, -1], 1e-5)
        # Exact MLE LID: -1 / mean_{i=1..k-1}(log(d_i / d_k))
        ratios = np.clip(top_d[:, :-1] / dk[:, None], 1e-5, 1.0 - 1e-6)
        mean_log = np.mean(np.log(ratios), axis=1)
        lid = np.clip(-1.0 / np.minimum(mean_log, -1e-4), 0.0, 100.0)
        density_ratio = d1 / np.maximum(d15, 1e-4)

        outs.append(
            {
                "d1": d1.astype(np.float32),
                "d5": d5.astype(np.float32),
                "d15": d15.astype(np.float32),
                "lid": lid.astype(np.float32),
                "density_ratio": density_ratio.astype(np.float32),
            }
        )
    return outs


def _rmd_and_maha(
    E_tr: np.ndarray,
    y_cls_tr: np.ndarray,
    queries: list[np.ndarray],
    n_cls: int = 20,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Relative Mahalanobis Distance (Ren et al., 2021) + Shrinkage Global Mahalanobis."""
    R = _l2_norm(E_tr).astype(np.float64)
    mu0 = R.mean(axis=0, keepdims=True)
    Xc = R - mu0
    cov0 = (Xc.T @ Xc) / max(len(R) - 1, 1)
    tr0 = float(np.trace(cov0)) / max(cov0.shape[0], 1)
    inv_cov0 = np.linalg.inv(0.70 * cov0 + 0.30 * tr0 * np.eye(cov0.shape[0]) + 1e-4 * np.eye(cov0.shape[0]))

    # Class means + tied within-class covariance
    class_means = []
    within_res = []
    for c in range(n_cls):
        m = y_cls_tr == c
        if m.sum() >= 3:
            mc = R[m].mean(axis=0)
            class_means.append(mc)
            within_res.append(R[m] - mc[None, :])
    if within_res:
        W = np.concatenate(within_res, axis=0)
        cov_w = (W.T @ W) / max(len(W) - 1, 1)
        tr_w = float(np.trace(cov_w)) / max(cov_w.shape[0], 1)
        inv_cov_w = np.linalg.inv(0.70 * cov_w + 0.30 * tr_w * np.eye(cov_w.shape[0]) + 1e-4 * np.eye(cov_w.shape[0]))
        M_cls = np.stack(class_means, axis=0)  # [C_valid, D]
    else:
        inv_cov_w = inv_cov0
        M_cls = mu0

    maha_list, rmd_list = [], []
    for Q_raw in queries:
        Q = _l2_norm(Q_raw).astype(np.float64)
        d0 = Q - mu0
        maha0 = np.sqrt(np.maximum(0.0, np.sum((d0 @ inv_cov0) * d0, axis=1)))
        # Vectorized min class Mahalanobis distance
        min_mc = np.full(Q.shape[0], 1e9, dtype=np.float64)
        for ci in range(M_cls.shape[0]):
            dc = Q - M_cls[ci : ci + 1]
            mc_d = np.sqrt(np.maximum(0.0, np.sum((dc @ inv_cov_w) * dc, axis=1)))
            min_mc = np.minimum(min_mc, mc_d)
        rmd = min_mc - maha0
        maha_list.append(maha0.astype(np.float32))
        rmd_list.append(rmd.astype(np.float32))
    return maha_list, rmd_list


def build_family_d(
    tv_raw: dict[str, Any],
    extra_splits: list[dict[str, Any]],
    tr_idx: np.ndarray,
) -> tuple[list[np.ndarray], list[str]]:
    """Build Family D (26 unsupervised manifold OOD features) fit strictly on tr_idx.

    Returns list of arrays matching `[tv_raw[tr_idx]] + extra_splits` and feature names.
    """
    all_dicts = [{"__idx__": tr_idx, **tv_raw}] + extra_splits

    def _slice(d: dict[str, Any], key: str) -> np.ndarray:
        arr = d[key]
        return arr[d["__idx__"]] if "__idx__" in d else arr

    hs_list = [_slice(d, "emb_hs") for d in all_dicts]
    p5_list = [_slice(d, "emb_p5") for d in all_dicts]
    p4_list = [_slice(d, "emb_p4") for d in all_dicts]
    p3_list = [_slice(d, "emb_p3") for d in all_dicts]
    cls_tr = np.argmax(_clean(_slice(all_dicts[0], "class_max_conf")), axis=1)

    # 1. ViM orthogonal residuals (Wang et al., CVPR 2022)
    vim_hs_n, vim_hs_r = _vim_residual(hs_list[0], hs_list, k=32)
    vim_p5_n, vim_p5_r = _vim_residual(p5_list[0], p5_list, k=48)
    vim_p4_n, _ = _vim_residual(p4_list[0], p4_list, k=48)
    vim_p3_n, _ = _vim_residual(p3_list[0], p3_list, k=48)

    # 2. LID + Deep kNN across all 4 scales (LOO on split 0, standard on rest)
    is_loo_flags = [True] + [False] * len(extra_splits)
    knn_hs = _lid_and_knn(hs_list[0], list(zip(hs_list, is_loo_flags)), k_lid=20)
    knn_p5 = _lid_and_knn(p5_list[0], list(zip(p5_list, is_loo_flags)), k_lid=20)
    knn_p4 = _lid_and_knn(p4_list[0], list(zip(p4_list, is_loo_flags)), k_lid=20)
    knn_p3 = _lid_and_knn(p3_list[0], list(zip(p3_list, is_loo_flags)), k_lid=20)

    # 3. Relative Mahalanobis Distance (Ren et al., 2021) + Global Maha on P4 & P3
    _, rmd_hs = _rmd_and_maha(hs_list[0], cls_tr, hs_list)
    _, rmd_p5 = _rmd_and_maha(p5_list[0], cls_tr, p5_list)
    maha_p4, rmd_p4 = _rmd_and_maha(p4_list[0], cls_tr, p4_list)
    maha_p3, _ = _rmd_and_maha(p3_list[0], cls_tr, p3_list)

    # 4. Object-level HS reference bank distance (if present in trainval .npz)
    has_obj_bank = "ref_hs_obj_embs" in tv_raw and tv_raw["ref_hs_obj_embs"].shape[0] >= 10
    if has_obj_bank:
        obj_ref = _l2_norm(tv_raw["ref_hs_obj_embs"])
        obj_d1_list, obj_d10_list = [], []
        for H in hs_list:
            sim = _l2_norm(H) @ obj_ref.T
            dist = np.clip(1.0 - sim, 0.0, 2.0)
            k_o = min(10, obj_ref.shape[0])
            top_d = np.sort(np.partition(dist, kth=k_o - 1, axis=1)[:, :k_o], axis=1)
            obj_d1_list.append(top_d[:, 0].astype(np.float32))
            obj_d10_list.append(top_d.mean(axis=1).astype(np.float32))
    else:
        obj_d1_list = [np.zeros(h.shape[0], dtype=np.float32) for h in hs_list]
        obj_d10_list = [np.zeros(h.shape[0], dtype=np.float32) for h in hs_list]

    # 5. ReAct (Sun et al., NeurIPS 2021) & ASH (Djurisic et al., ICLR 2023) activation shaping statistics
    def _react_ash(E_ref: np.ndarray, queries_e: list[np.ndarray]) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
        ref_c = _clean(E_ref)
        q90 = np.quantile(ref_c, 0.90, axis=0)  # per-channel 90th percentile activation
        excess_list, ash_ratio_list, hoyer_list = [], [], []
        for Q in queries_e:
            Qc = _clean(Q)
            # ReAct: mean excess activation above 90th percentile threshold
            excess = np.maximum(0.0, Qc - q90[None, :]).mean(axis=1)
            # ASH: top-10% positive activation mass / total positive activation mass
            Qp = np.maximum(0.0, Qc)
            k10 = max(1, int(round(0.10 * Qp.shape[1])))
            top10_sum = np.partition(Qp, kth=Qp.shape[1] - k10, axis=1)[:, -k10:].sum(axis=1)
            tot_pos = np.maximum(Qp.sum(axis=1), 1e-6)
            ash_r = top10_sum / tot_pos
            # Hoyer sparsity: (sqrt(d) - L1/L2) / (sqrt(d) - 1)
            d_f = float(Qc.shape[1])
            l1 = np.sum(np.abs(Qc), axis=1)
            l2 = np.maximum(np.linalg.norm(Qc, axis=1), 1e-6)
            hoyer = (math.sqrt(d_f) - l1 / l2) / max(math.sqrt(d_f) - 1.0, 1.0)
            excess_list.append(excess.astype(np.float32))
            ash_ratio_list.append(ash_r.astype(np.float32))
            hoyer_list.append(hoyer.astype(np.float32))
        return excess_list, ash_ratio_list, hoyer_list

    react_hs, ash_hs, hoyer_hs = _react_ash(hs_list[0], hs_list)
    react_p5, ash_p5, hoyer_p5 = _react_ash(p5_list[0], p5_list)
    react_p4, ash_p4, hoyer_p4 = _react_ash(p4_list[0], p4_list)
    react_p3, ash_p3, hoyer_p3 = _react_ash(p3_list[0], p3_list)

    names = [
        "lit_vim_res_hs",
        "lit_vim_ratio_hs",
        "lit_vim_res_p5",
        "lit_vim_ratio_p5",
        "lit_vim_res_p4",
        "lit_vim_res_p3",
        "lit_lid_hs",
        "lit_lid_p5",
        "lit_lid_p4",
        "lit_lid_p3",
        "lit_hs_knn_density_ratio",
        "lit_p5_knn_density_ratio",
        "lit_rmd_hs",
        "lit_rmd_p5",
        "lit_rmd_p4",
        "lit_p4_knn_d1",
        "lit_p4_knn_d15",
        "lit_p4_maha_ood",
        "lit_p3_knn_d1",
        "lit_p3_knn_d15",
        "lit_p3_maha_ood",
        "lit_hs_obj_bank_d1",
        "lit_hs_obj_bank_d10",
        "lit_emb_hs_l2_norm",
        "lit_emb_p4_l2_norm",
        "lit_emb_p3_l2_norm",
        "lit_emb_hs_over_p5_norm",
        "lit_emb_p4_over_p5_norm",
        "lit_react_excess_hs",
        "lit_ash_top10_hs",
        "lit_hoyer_sparsity_hs",
        "lit_react_excess_p5",
        "lit_ash_top10_p5",
        "lit_hoyer_sparsity_p5",
        "lit_react_excess_p4",
        "lit_ash_top10_p4",
        "lit_hoyer_sparsity_p4",
        "lit_react_excess_p3",
        "lit_ash_top10_p3",
        "lit_hoyer_sparsity_p3",
    ]

    mats = []
    for i in range(len(all_dicts)):
        n_hs = np.linalg.norm(_clean(hs_list[i]), axis=1).astype(np.float32)
        n_p5 = np.linalg.norm(_clean(p5_list[i]), axis=1).astype(np.float32)
        n_p4 = np.linalg.norm(_clean(p4_list[i]), axis=1).astype(np.float32)
        n_p3 = np.linalg.norm(_clean(p3_list[i]), axis=1).astype(np.float32)
        cols = [
            vim_hs_n[i],
            vim_hs_r[i],
            vim_p5_n[i],
            vim_p5_r[i],
            vim_p4_n[i],
            vim_p3_n[i],
            knn_hs[i]["lid"],
            knn_p5[i]["lid"],
            knn_p4[i]["lid"],
            knn_p3[i]["lid"],
            knn_hs[i]["density_ratio"],
            knn_p5[i]["density_ratio"],
            rmd_hs[i],
            rmd_p5[i],
            rmd_p4[i],
            knn_p4[i]["d1"],
            knn_p4[i]["d15"],
            maha_p4[i],
            knn_p3[i]["d1"],
            knn_p3[i]["d15"],
            maha_p3[i],
            obj_d1_list[i],
            obj_d10_list[i],
            n_hs,
            n_p4,
            n_p3,
            (n_hs / np.maximum(n_p5, 1e-4)).astype(np.float32),
            (n_p4 / np.maximum(n_p5, 1e-4)).astype(np.float32),
            react_hs[i],
            ash_hs[i],
            hoyer_hs[i],
            react_p5[i],
            ash_p5[i],
            hoyer_p5[i],
            react_p4[i],
            ash_p4[i],
            hoyer_p4[i],
            react_p3[i],
            ash_p3[i],
            hoyer_p3[i],
        ]
        mats.append(np.stack(cols, axis=1).astype(np.float32))
    return mats, names


# ---------------------------------------------------------------------------
# Family E: Strict LOO/OOF Multi-Task Latent Projections from Deep Embeddings
# ---------------------------------------------------------------------------


def _loo_ridge_multi_target(
    X_tr: np.ndarray,
    Y_tr_dict: dict[str, np.ndarray],
    X_queries: list[np.ndarray],
) -> dict[str, list[np.ndarray]]:
    """Exact closed-form Leave-One-Out (Allen PRESS) SVD-Ridge for multiple targets in ONE SVD."""
    alphas = np.logspace(0.5, 5.5, 25)
    sc = StandardScaler().fit(X_tr)
    Xs = sc.transform(X_tr).astype(np.float64)
    n = Xs.shape[0]
    U, s, Vt = np.linalg.svd(Xs, full_matrices=False)
    s2 = s * s
    U2 = U * U
    Xq_list = [sc.transform(Xq).astype(np.float64) @ Vt.T for Xq in X_queries]

    out: dict[str, list[np.ndarray]] = {}
    for tname, y_raw in Y_tr_dict.items():
        y = np.where(np.isfinite(y_raw), y_raw, float(np.nanmedian(y_raw))).astype(np.float64)
        y_mean = float(np.mean(y))
        yc = y - y_mean
        uty = U.T @ yc  # [r]

        best_mse = float("inf")
        best_alpha = float(alphas[0])
        best_loo = np.full(n, y_mean, dtype=np.float64)
        for alpha in alphas:
            filt = s2 / (s2 + alpha)
            yhat = y_mean + U @ (filt * uty)
            h_diag = np.clip((1.0 / n) + U2 @ filt, 0.0, 0.999)
            loo_err = (y - yhat) / (1.0 - h_diag)
            mse = float(np.mean(loo_err * loo_err))
            if mse < best_mse:
                best_mse = mse
                best_alpha = float(alpha)
                best_loo = y - loo_err

        coef_rot = (s / (s2 + best_alpha)) * uty  # [r]
        preds = [best_loo.astype(np.float32)]
        for Xq_v in Xq_list:
            preds.append((y_mean + Xq_v @ coef_rot).astype(np.float32))
        out[tname] = preds
    return out


def _oof_pls_predict(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_queries: list[np.ndarray],
    n_components: int = 2,
    n_splits: int = 10,
    seed: int = 42,
) -> list[np.ndarray]:
    """Strict K-fold OOF PLS latent risk components (sign-aligned to full fit)."""
    y_fill = np.nan_to_num(y_tr, nan=float(np.nanmedian(y_tr))).astype(np.float64)
    sc_full = StandardScaler().fit(X_tr)
    pls_full = PLSRegression(n_components=n_components).fit(sc_full.transform(X_tr), y_fill)
    w_full = pls_full.x_rotations_  # [D, C]

    oof = np.zeros((X_tr.shape[0], n_components), dtype=np.float32)
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for tr_i, va_i in kf.split(X_tr):
        sc = StandardScaler().fit(X_tr[tr_i])
        pls = PLSRegression(n_components=n_components).fit(sc.transform(X_tr[tr_i]), y_fill[tr_i])
        z_va = pls.transform(sc.transform(X_tr[va_i]))
        # Sign-align each PLS component to full rotation so OOF signs are consistent across folds
        for c in range(n_components):
            if float(np.dot(pls.x_rotations_[:, c], w_full[:, c])) < 0.0:
                z_va[:, c] *= -1.0
        oof[va_i] = z_va.astype(np.float32)

    outs = [oof]
    for Xq in X_queries:
        outs.append(pls_full.transform(sc_full.transform(Xq)).astype(np.float32))
    return outs


def _loo_nw_loss(
    E_tr: np.ndarray,
    y_tr: np.ndarray,
    E_queries: list[np.ndarray],
    k: int = 25,
    tau: float = 0.07,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Exact LOO Nadaraya-Watson kernel-smoothed neighbor loss mean & heteroscedastic std."""
    Ref = _l2_norm(E_tr)
    y_ref = np.nan_to_num(y_tr, nan=float(np.nanmedian(y_tr))).astype(np.float64)
    all_E = [(Ref, True)] + [(_l2_norm(Eq), False) for Eq in E_queries]
    means, stds = [], []
    for Q, is_loo in all_E:
        sim = Q @ Ref.T
        if is_loo:
            np.fill_diagonal(sim, -1e9)
        kk = max(2, min(k, Ref.shape[0] - (1 if is_loo else 0)))
        idx = np.argpartition(-sim, kth=kk - 1, axis=1)[:, :kk]
        tsim = np.take_along_axis(sim, idx, axis=1)
        w = np.exp((tsim - tsim.max(axis=1, keepdims=True)) / tau)
        w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-8)
        yn = y_ref[idx]
        m = np.sum(w * yn, axis=1)
        v = np.sum(w * (yn - m[:, None]) ** 2, axis=1)
        means.append(m.astype(np.float32))
        stds.append(np.sqrt(np.maximum(v, 0.0)).astype(np.float32))
    return means, stds


def build_family_e(
    tv_raw: dict[str, Any],
    extra_splits: list[dict[str, Any]],
    tr_idx: np.ndarray,
) -> tuple[list[np.ndarray], list[str]]:
    """Build Family E (14 strict OOF/LOO multi-task embedding projections). Zero target leakage on query splits."""
    all_dicts = [{"__idx__": tr_idx, **tv_raw}] + extra_splits

    def _slice(d: dict[str, Any], key: str) -> np.ndarray:
        arr = d[key]
        return _clean(arr[d["__idx__"]] if "__idx__" in d else arr)

    hs_list = [_slice(d, "emb_hs") for d in all_dicts]
    p5_list = [_slice(d, "emb_p5") for d in all_dicts]
    p4_list = [_slice(d, "emb_p4") for d in all_dicts]
    p3_list = [_slice(d, "emb_p3") for d in all_dicts]
    all_emb_list = [np.concatenate([hs_list[i], p5_list[i], p4_list[i], p3_list[i]], axis=1) for i in range(len(all_dicts))]
    hs_p5_list = [np.concatenate([hs_list[i], p5_list[i]], axis=1) for i in range(len(all_dicts))]

    y_tot = tv_raw["y_loss_total"][tr_idx]
    y_box = tv_raw["y_loss_box"][tr_idx]
    y_cls = tv_raw["y_loss_cls"][tr_idx]
    y_giou = tv_raw["y_loss_giou"][tr_idx]
    y_fn = 1.0 - np.clip(np.nan_to_num(tv_raw["img_recall_at_025"][tr_idx], nan=1.0), 0.0, 1.0)
    y_log_gt = np.log1p(np.maximum(tv_raw["num_gt_boxes"][tr_idx].astype(np.float32), 0.0))

    target_dict = {
        "total": y_tot,
        "box": y_box,
        "cls": y_cls,
        "giou": y_giou,
        "fn": y_fn,
        "lgt": y_log_gt,
    }
    r_hs = _loo_ridge_multi_target(hs_list[0], target_dict, hs_list[1:])
    r_p5 = _loo_ridge_multi_target(p5_list[0], {"total": y_tot, "giou": y_giou, "lgt": y_log_gt}, p5_list[1:])
    r_all = _loo_ridge_multi_target(all_emb_list[0], target_dict, all_emb_list[1:])

    nw_hs_m, nw_hs_s = _loo_nw_loss(hs_list[0], y_tot, hs_list[1:], k=25, tau=0.07)
    nw_p5_m, _ = _loo_nw_loss(p5_list[0], y_tot, p5_list[1:], k=25, tau=0.07)
    nw_p4_m, _ = _loo_nw_loss(p4_list[0], y_tot, p4_list[1:], k=25, tau=0.07)
    pls_out = _oof_pls_predict(hs_p5_list[0], y_tot, hs_p5_list[1:], n_components=2)

    names = [
        "lit_oof_hs_ridge_total",
        "lit_oof_hs_ridge_box",
        "lit_oof_hs_ridge_cls",
        "lit_oof_hs_ridge_giou",
        "lit_oof_hs_ridge_fn_risk",
        "lit_oof_hs_ridge_log_gt",
        "lit_oof_p5_ridge_total",
        "lit_oof_p5_ridge_giou",
        "lit_oof_p5_ridge_log_gt",
        "lit_oof_all_emb_ridge_total",
        "lit_oof_all_emb_ridge_box",
        "lit_oof_all_emb_ridge_cls",
        "lit_oof_all_emb_ridge_giou",
        "lit_oof_all_emb_ridge_fn_risk",
        "lit_oof_all_emb_ridge_log_gt",
        "lit_oof_pred_fn_count_gap",
        "lit_oof_nw_hs_loss_mean",
        "lit_oof_nw_hs_loss_std",
        "lit_oof_nw_p5_loss_mean",
        "lit_oof_nw_p4_loss_mean",
        "lit_oof_pls_hsp5_c1",
        "lit_oof_pls_hsp5_c2",
    ]

    mats = []
    for i, d in enumerate(all_dicts):
        X_tab = _slice(d, "X_tabular")
        fnames = [str(x) for x in d["feature_names"]]
        soft_obj = _get_col(X_tab, fnames, "rf_soft_obj_count", default=1.0)
        pred_gt = np.expm1(np.clip(0.5 * (r_hs["lgt"][i] + r_all["lgt"][i]), 0.0, 5.0))
        fn_gap = (pred_gt - soft_obj).astype(np.float32)
        cols = [
            r_hs["total"][i],
            r_hs["box"][i],
            r_hs["cls"][i],
            r_hs["giou"][i],
            r_hs["fn"][i],
            r_hs["lgt"][i],
            r_p5["total"][i],
            r_p5["giou"][i],
            r_p5["lgt"][i],
            r_all["total"][i],
            r_all["box"][i],
            r_all["cls"][i],
            r_all["giou"][i],
            r_all["fn"][i],
            r_all["lgt"][i],
            fn_gap,
            nw_hs_m[i],
            nw_hs_s[i],
            nw_p5_m[i],
            nw_p4_m[i],
            pls_out[i][:, 0],
            pls_out[i][:, 1],
        ]
        mats.append(np.stack(cols, axis=1).astype(np.float32))
    return mats, names


# ---------------------------------------------------------------------------
# Family F: Bug-Fixed Physics, PPAL Calibration & Upper-Tail Linearizers
# ---------------------------------------------------------------------------


def build_family_f(
    X_tab: np.ndarray,
    tab_names: list[str],
    X_gpu: np.ndarray | None = None,
    gpu_names: list[str] | None = None,
    X_e: np.ndarray | None = None,
    e_names: list[str] | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Build Family F (12 calibrated physics / PPAL / tail-linearizing interactions)."""
    max_p = _get_col(X_tab, tab_names, "prenms_max_prob")
    uq2 = _get_col(X_tab, tab_names, "uq_score_rank2")
    area_mean = _get_col(X_tab, tab_names, "box_area_mean")
    inv_obj = _get_col(X_tab, tab_names, "rf_inv_soft_obj_count")
    fe_cw = _get_col(X_tab, tab_names, "rf_free_energy_cw")
    dino_pdist = _get_col(X_tab, tab_names, "dino_roi_pred_cls_proto_dist")
    exp_iabce = _get_col(X_tab, tab_names, "rf_all_stages_exp_iabce")
    val_prior = _get_col(X_tab, tab_names, "pred_cls_val_loss_prior")
    tta_giou = _get_col(X_tab, tab_names, "tta_rf_final_giou_instab_cw")
    surp_sum = _get_col(X_tab, tab_names, "rf_all_stages_fg_surprisal_sum")
    gray_cnt = _get_col(X_tab, tab_names, "prenms_gray_zone_count")
    l1_stages = _get_col(X_tab, tab_names, "rf_l1_sum_stages_cw")
    giou_stages = _get_col(X_tab, tab_names, "rf_giou_sum_stages_cw")

    def _g(col: str, default: float = 0.0) -> np.ndarray:
        if X_gpu is not None and gpu_names is not None and col in gpu_names:
            return _get_col(X_gpu, gpu_names, col, default)
        return np.full(X_tab.shape[0], default, dtype=np.float32)

    def _e(col: str, default: float = 0.0) -> np.ndarray:
        if X_e is not None and e_names is not None and col in e_names:
            return _get_col(X_e, e_names, col, default)
        return np.full(X_tab.shape[0], default, dtype=np.float32)

    mv_box_std = _g("lit_mv_box_coord_std_cw")
    hi_l1 = _g("lit_hi_box_l1_cw")
    noise_l1 = _g("lit_noise_box_l1_cw")
    mv_giou = _g("lit_mv_box_iou_instab_cw")
    mv_iabce = _g("lit_mv_expected_iabce_mean", default=0.0)
    mv_fe = _g("lit_mv_free_energy_mean", default=0.0)
    mv_unm = _g("lit_mv_total_unmatched_mass", default=0.0)
    hi_unm = _g("lit_hi_unmatched_prob_sum", default=0.0)
    noise_unm = _g("lit_noise_unmatched_prob_sum", default=0.0)
    unexp_edge = _g("lit_unexplained_edge_density", default=0.0)
    feat_cong = _g("lit_img_feature_congestion", default=0.0)
    mv_bald = _g("lit_mv_prob_bald_mi_cw", default=0.0)
    fn_gap = _e("lit_oof_pred_fn_count_gap", default=0.0)

    mv_loc_proxy = 5.0 * (l1_stages + 4.0 * mv_box_std + hi_l1 + noise_l1) + 2.0 * (giou_stages + mv_giou)
    mv_tot_proxy = mv_loc_proxy + 2.0 * mv_iabce + mv_fe + 0.5 * mv_unm

    d = {
        "lit_fix_single_dom_x_area": np.maximum(0.0, max_p - uq2) * area_mean,
        "lit_fix_inv_obj_x_fg_energy": inv_obj * np.abs(fe_cw),
        "lit_fix_area_x_dino_ood": area_mean * dino_pdist,
        "lit_ppal_diff_cal_unc": exp_iabce * (1.0 + np.maximum(0.0, val_prior)),
        "lit_tail_exp_energy_x_giou": np.exp(0.30 * np.clip(fe_cw, -6.0, 6.0)) * (1.0 + tta_giou),
        "lit_log_surprisal_x_grayzone": np.log1p(np.maximum(0.0, surp_sum)) * np.log1p(np.maximum(0.0, gray_cnt)),
        "lit_setcrit_mv_loc_proxy": mv_loc_proxy,
        "lit_setcrit_mv_total_proxy": mv_tot_proxy,
        "lit_fn_risk_composite": hi_unm + noise_unm + np.maximum(0.0, fn_gap),
        "lit_unc_x_unexp_clutter": exp_iabce * (unexp_edge + 0.01) * (1.0 + 10.0 * feat_cong),
        "lit_mv_bald_x_inv_obj": mv_bald * inv_obj,
        "lit_hi_unmatched_x_inv_obj": hi_unm * inv_obj,
    }
    names = list(d.keys())
    arr = np.stack([d[k] for k in names], axis=1).astype(np.float32)
    return _clean(arr), names

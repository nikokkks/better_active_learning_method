#!/usr/bin/env python3
"""Shift-Proof Feature Engineering, Ranking Losses & Architectures for RF-DETR Loss Prediction.

Empirically validated across multiple Active Learning cycles (including under strong AL
covariate shift on the unseen val split) using pure PyTorch + NumPy (zero sklearn/LGBM):
  1. Leakage-free Ultra-V2 features derived from existing .npz modalities:
     - G1: Top-100 anatomy multiplicative interactions (area x TTA x 1/soft_obj)
     - G2: Soft temperature-weighted kNN posteriors & novelty on P5 & Decoder HS (exact LOO)
     - G3: Shrinkage Mahalanobis OOD & class-prototype margins on P5 & Decoder HS
     - G4: VOC fine-grained confusion-pair risk & runner-up ambiguity
     - G5: Duplicate-cluster ratios & geometric mean Flip x Scale TTA
     - G7: Physics x Latent OOD multiplicative interactions (`g7_tta_geom_l1_x_inv_obj`,
           `g7_hs_maha_x_tta_geom`, `g7_hs_maha_x_inv_obj`, PCA-32 whitened Mahalanobis)
  2. Curated `MONOTONIC_RISK_FEATURES` (42 strictly positive-risk features) & 0-param `PhysicsPrior`.
  3. Scale-invariant upper-tail ranking objective:
     `0.60 * LambdaNDCG(gain=y^1.5) + 0.40 * ListMLE_Top35(gain-weighted)`.
  4. Shift-proof architectures:
     - `MonotonicRiskNet` (w_j = softplus >= 0 -> immune to sign-flip overfitting under AL shift)
     - `ResidualPriorNet` (compact MLP predicting clamped residual around `PhysicsPrior`)
     - `LinearRankerNet` (regularized linear ranker on full Ultra-V2 features)
     - Winsorized Laplacian Kernel Ridge (`LapKRR_Win`, y^1.0 clipped at q95)
     - Tail-preserving `LogSumExp(beta=1.5)` ensemble fusion (`ENS_C_LSE` / `ENS_B_LSE`).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

EPS = 1e-8

# PASCAL VOC 20-class semantic confusion groups (0-indexed standard VOC order)
CONFUSION_GROUPS: list[list[int]] = [
    [7, 11],          # cat <-> dog
    [8, 17, 10],      # chair <-> sofa <-> diningtable
    [9, 12, 16, 11],  # cow <-> horse <-> sheep <-> dog
    [5, 6, 18],       # bus <-> car <-> train
    [1, 13],          # bicycle <-> motorbike
    [0, 2, 3],        # aeroplane <-> bird <-> boat
    [4, 15, 19],      # bottle <-> pottedplant <-> tvmonitor
]

# 42 physically monotonic risk features (higher value => strictly higher expected RF-DETR loss)
MONOTONIC_RISK_FEATURES: list[str] = [
    # Core SetCriterion analytical proxy & components
    "rf_composite_loss_proxy",
    "rf_all_stages_exp_iabce",
    "rf_final_exp_iabce",
    "rf_l1_sum_stages_cw",
    "rf_giou_sum_stages_cw",
    "rf_l1_enc_final_cw",
    "rf_giou_enc_final_cw",
    "rf_all_stages_fg_surprisal_sum",
    "rf_free_energy_cw",
    # Dual-perturbation TTA instability (Flip + Scale)
    "tta_loc_instability_mean",
    "tta_rf_all_hungarian_cost",
    "tta_rf_final_box_l1_cw",
    "tta_scale_final_box_l1_cw",
    "tta_scale_all_hungarian_cost",
    "tta_combined_hungarian_x_inv_obj",
    "tta_geom_mean_scale_flip",
    "tta_max_scale_flip",
    # G1 & G7 multiplicative SetCriterion x OOD risk signals
    "int_inv_obj_x_comp_proxy",
    "int_inv_obj_x_tta_loc",
    "int_area_x_tta_hung",
    "int_area_x_comp_proxy",
    "int_perim_x_tta_loc",
    "g7_tta_geom_hung",
    "g7_tta_geom_l1_x_inv_obj",
    "g7_tta_geom_h_x_inv_obj",
    "g7_tta_geom_l1_x_sqrt_area",
    # Unsupervised latent OOD & kNN novelty (Decoder HS + DINOv2)
    "hs_maha_ood",
    "hs_sknn_dist1",
    "hs_sknn_dist15",
    "hs_sknn_ent",
    "hs_proto_dist",
    "g7_hs_maha_x_inv_obj",
    "g7_hs_maha_x_tta_geom",
    "g7_hs_d1_x_inv_obj",
    "g7_hs_d1_x_tta_geom",
    "g7_hs_pca32_x_tta_geom",
    # Class rarity, confusion & unexplained saliency
    "pred_cls_inv_log_freq",
    "cls_conf_pair_x_area",
    "cls_conf_entropy",
    "dino_roi_pred_cls_proto_dist",
    "dino_unexp_sal_q90",
    "dup_ratio_025_over_050",
]

# 6 orthogonal physics pillars for parameter-free shift-proof prior
PHYSICS_PILLARS: list[tuple[str, float]] = [
    ("rf_composite_loss_proxy", 0.22),
    ("tta_geom_mean_scale_flip", 0.18),
    ("g7_tta_geom_l1_x_inv_obj", 0.18),
    ("g7_hs_maha_x_tta_geom", 0.18),
    ("g7_hs_maha_x_inv_obj", 0.12),
    ("hs_sknn_dist1", 0.12),
]


# ---------------------------------------------------------------------------
# Feature Engineering (Stateless + Strictly Fold-Fit Embedding Features)
# ---------------------------------------------------------------------------


def _l2_norm(x: np.ndarray) -> np.ndarray:
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-6)


def _get_col(X: np.ndarray, fnames: list[str], name: str, default: float = 0.0) -> np.ndarray:
    if name in fnames:
        return np.nan_to_num(
            X[:, fnames.index(name)], nan=default, posinf=default, neginf=default
        ).astype(np.float32)
    return np.full(X.shape[0], default, dtype=np.float32)


def build_stateless_features(data: dict[str, Any]) -> dict[str, tuple[np.ndarray, list[str]]]:
    """Build per-image derived features requiring NO dataset fitting (G1, G4, G5)."""
    X = data["X_tabular"]
    fn = data["feature_names"]
    cls_c = np.nan_to_num(data["class_max_conf"], nan=0.0).astype(np.float32)
    n = X.shape[0]
    n_cls = cls_c.shape[1]

    area_mean = _get_col(X, fn, "box_area_mean")
    area_min = _get_col(X, fn, "box_area_min")
    area_max = _get_col(X, fn, "box_area_max")
    perim_cw = _get_col(X, fn, "rf_box_perim_cw")
    inv_obj = _get_col(X, fn, "rf_inv_soft_obj_count")
    soft_obj = _get_col(X, fn, "rf_soft_obj_count")
    comp_proxy = _get_col(X, fn, "rf_composite_loss_proxy")
    tta_hung = _get_col(X, fn, "tta_rf_all_hungarian_cost")
    tta_enc_h = _get_col(X, fn, "tta_rf_enc_hungarian_cost_mean")
    tta_loc = _get_col(X, fn, "tta_loc_instability_mean")
    tta_scale_l1 = _get_col(X, fn, "tta_scale_final_box_l1_cw")
    tta_flip_l1 = _get_col(X, fn, "tta_rf_final_box_l1_cw")
    inv_freq = _get_col(X, fn, "pred_cls_inv_log_freq")
    uq1 = _get_col(X, fn, "uq_score_rank1")
    uq2 = _get_col(X, fn, "uq_score_rank2")
    n_025 = _get_col(X, fn, "n_det_025")
    n_050 = _get_col(X, fn, "n_det_050")
    edge_asym = _get_col(X, fn, "loc_edge_asym_mean")
    p5_ent = _get_col(X, fn, "neck_p5_ch_entropy")
    hs_fg_std = _get_col(X, fn, "dec_hs_norm_fg_std")
    fg_energy = _get_col(X, fn, "rf_free_energy_fg_mean")
    dino_ood = _get_col(X, fn, "dino_roi_proto_dist_top1")

    # G1: Top-100 Anatomy Multiplicative Interactions
    g1_dict = {
        "int_area_x_tta_hung": area_mean * tta_hung,
        "int_area_x_comp_proxy": area_mean * comp_proxy,
        "int_inv_obj_x_comp_proxy": inv_obj * comp_proxy,
        "int_inv_obj_x_tta_scale_l1": inv_obj * tta_scale_l1,
        "int_inv_obj_x_tta_loc": inv_obj * tta_loc,
        "int_area_x_inv_freq": area_mean * inv_freq,
        "int_area_min_x_inv_obj": area_min * inv_obj,
        "int_perim_x_tta_loc": perim_cw * tta_loc,
        "int_single_dom_x_area": np.maximum(0.0, uq1 - uq2) * area_mean,
        "int_single_dom_x_inv_freq": np.maximum(0.0, uq1 - uq2) * inv_freq,
        "int_area_x_edge_asym": area_mean * edge_asym,
        "int_inv_obj_x_tta_enc_h": inv_obj * tta_enc_h,
        "int_area_x_dino_ood": area_mean * dino_ood,
        "int_inv_obj_x_fg_energy": inv_obj * np.abs(fg_energy),
        "int_log_area_x_inv_obj_x_tta": np.log1p(area_mean * 10.0) * inv_obj * (tta_hung + tta_scale_l1),
    }
    g1_names = list(g1_dict.keys())
    g1_arr = np.stack([g1_dict[k] for k in g1_names], axis=1).astype(np.float32)

    # G4: VOC Fine-Grained Confusion-Pair Risk & Runner-Up Ambiguity
    cls_sorted = np.sort(cls_c, axis=1)[:, ::-1]
    c1 = cls_sorted[:, 0] if n_cls >= 1 else np.zeros(n, dtype=np.float32)
    c2 = cls_sorted[:, 1] if n_cls >= 2 else np.zeros(n, dtype=np.float32)
    c3 = cls_sorted[:, 2] if n_cls >= 3 else np.zeros(n, dtype=np.float32)
    c_sum = np.maximum(cls_c.sum(axis=1), 1e-6)
    p_cls = cls_c / c_sum[:, None]
    cls_ent = -np.sum(np.where(p_cls > 1e-7, p_cls * np.log(np.maximum(p_cls, 1e-7)), 0.0), axis=1)
    top1_cls = np.argmax(cls_c, axis=1) if n_cls >= 1 else np.zeros(n, dtype=np.int64)

    conf_pair_runnerup = np.zeros(n, dtype=np.float32)
    conf_pair_ratio = np.zeros(n, dtype=np.float32)
    if n_cls >= 20:
        for i in range(n):
            c_top = int(top1_cls[i])
            best_alt = 0.0
            for grp in CONFUSION_GROUPS:
                if c_top in grp:
                    for alt in grp:
                        if alt != c_top and alt < n_cls and cls_c[i, alt] > best_alt:
                            best_alt = float(cls_c[i, alt])
            conf_pair_runnerup[i] = best_alt
            conf_pair_ratio[i] = best_alt / max(float(c1[i]), 0.05)

    g4_dict = {
        "cls_top2_conf": c2,
        "cls_top3_conf": c3,
        "cls_ratio_c2_c1": c2 / np.maximum(c1, 0.05),
        "cls_gap_c1_c2": c1 - c2,
        "cls_conf_entropy": cls_ent,
        "cls_multi_020_cnt": (cls_c >= 0.20).sum(axis=1).astype(np.float32),
        "cls_multi_040_cnt": (cls_c >= 0.40).sum(axis=1).astype(np.float32),
        "cls_conf_pair_runnerup": conf_pair_runnerup,
        "cls_conf_pair_ratio": conf_pair_ratio,
        "cls_conf_pair_x_area": conf_pair_ratio * area_mean,
        "cls_conf_pair_x_inv_obj": conf_pair_ratio * inv_obj,
    }
    g4_names = list(g4_dict.keys())
    g4_arr = np.stack([g4_dict[k] for k in g4_names], axis=1).astype(np.float32)

    # G5: Duplicate-Cluster / FP Explosion & Geometric TTA Ratios
    g5_dict = {
        "dup_ratio_025_over_050": n_025 / np.maximum(n_050, 0.5),
        "dup_excess_025_minus_050": np.maximum(0.0, n_025 - n_050),
        "dup_soft_obj_over_area": soft_obj / (area_mean + 0.05),
        "dup_025_x_inv_obj": n_025 * inv_obj,
        "tta_scale_over_flip": (tta_scale_l1 + 0.01) / (tta_flip_l1 + 0.01),
        "tta_max_scale_flip": np.maximum(tta_scale_l1, tta_flip_l1),
        "tta_geom_mean_scale_flip": np.sqrt(np.maximum(0.0, tta_scale_l1 * tta_flip_l1)),
        "p5_ent_x_inv_hs_std": p5_ent / (hs_fg_std + 0.1),
        "area_span_ratio": (area_max - area_min) / (area_max + 0.02),
    }
    g5_names = list(g5_dict.keys())
    g5_arr = np.stack([g5_dict[k] for k in g5_names], axis=1).astype(np.float32)

    return {
        "G1_Interact": (g1_arr, g1_names),
        "G4_ConfPairs": (g4_arr, g4_names),
        "G5_DupRatios": (g5_arr, g5_names),
    }


def _soft_knn_cls_feats(
    E_ref: np.ndarray,
    y_cls_ref: np.ndarray,
    E_q: np.ndarray,
    pred_cls_q: np.ndarray,
    cls_conf_q: np.ndarray,
    n_cls: int,
    is_loo: bool,
    prefix: str,
    tau: float = 0.08,
) -> tuple[np.ndarray, list[str]]:
    """Soft temperature-weighted kNN class posteriors & novelty (exact LOO when is_loo=True)."""
    sim = E_q @ E_ref.T
    if is_loo:
        np.fill_diagonal(sim, -1e9)
    k = max(1, min(15, E_ref.shape[0] - (1 if is_loo else 0)))
    top_idx = np.argpartition(-sim, kth=k - 1, axis=1)[:, :k]
    top_sim = np.take_along_axis(sim, top_idx, axis=1)
    logits = (top_sim - top_sim.max(axis=1, keepdims=True)) / tau
    w = np.exp(logits)
    w = w / np.maximum(w.sum(axis=1, keepdims=True), 1e-8)

    post = np.zeros((E_q.shape[0], n_cls), dtype=np.float32)
    nbr_cls = y_cls_ref[top_idx]
    row_arange = np.arange(E_q.shape[0])
    for j in range(k):
        np.add.at(post, (row_arange, nbr_cls[:, j]), w[:, j])
    post_smooth = (post + 0.02) / (1.0 + 0.02 * n_cls)

    p_pred_cls = post_smooth[row_arange, pred_cls_q]
    nll_pred = -np.log(np.maximum(p_pred_cls, 1e-4))
    disagree = 1.0 - post[row_arange, pred_cls_q]
    ent = -np.sum(post_smooth * np.log(np.maximum(post_smooth, 1e-6)), axis=1)
    p_sorted = np.sort(post, axis=1)[:, ::-1]
    margin = p_sorted[:, 0] - (p_sorted[:, 1] if n_cls >= 2 else 0.0)
    max_sim = top_sim.max(axis=1)
    mean_sim = top_sim.mean(axis=1)

    c_norm = cls_conf_q / np.maximum(np.linalg.norm(cls_conf_q, axis=1, keepdims=True), 1e-6)
    p_norm = post / np.maximum(np.linalg.norm(post, axis=1, keepdims=True), 1e-6)
    cross_div = 1.0 - np.sum(c_norm * p_norm, axis=1)

    feats = np.stack(
        [nll_pred, disagree, ent, margin, 1.0 - max_sim, 1.0 - mean_sim, cross_div], axis=1
    ).astype(np.float32)
    names = [
        f"{prefix}_sknn_nll",
        f"{prefix}_sknn_disagree",
        f"{prefix}_sknn_ent",
        f"{prefix}_sknn_margin",
        f"{prefix}_sknn_dist1",
        f"{prefix}_sknn_dist15",
        f"{prefix}_sknn_cross_div",
    ]
    return feats, names


def _maha_and_proto(
    E_ref: np.ndarray,
    y_cls_ref: np.ndarray,
    queries: list[tuple[np.ndarray, np.ndarray]],
    n_cls: int,
    prefix: str,
) -> tuple[list[np.ndarray], list[str]]:
    """Shrinkage Mahalanobis OOD + class-prototype margins fit once on E_ref."""
    mu = E_ref.mean(axis=0, keepdims=True)
    Xc = E_ref - mu
    cov = (Xc.T @ Xc) / max(len(E_ref) - 1, 1)
    tr_avg = float(np.trace(cov)) / max(cov.shape[0], 1)
    cov_reg = 0.70 * cov + 0.30 * tr_avg * np.eye(cov.shape[0], dtype=np.float32)
    inv_cov = np.linalg.inv(cov_reg + 1e-4 * np.eye(cov.shape[0], dtype=np.float32))

    protos = np.zeros((n_cls, E_ref.shape[1]), dtype=np.float32)
    valid_c = np.zeros(n_cls, dtype=bool)
    for c in range(n_cls):
        m = y_cls_ref == c
        if m.sum() >= 2:
            p = E_ref[m].mean(axis=0)
            protos[c] = p / max(float(np.linalg.norm(p)), 1e-6)
            valid_c[c] = True

    outs: list[np.ndarray] = []
    for E_q, pred_cls_q in queries:
        diff = E_q - mu
        maha = np.sqrt(np.maximum(0.0, np.sum((diff @ inv_cov) * diff, axis=1)))
        sim_p = E_q @ protos.T
        sim_p[:, ~valid_c] = -1e9
        row_arange = np.arange(E_q.shape[0])
        sim_pred = sim_p[row_arange, pred_cls_q]
        sim_other = sim_p.copy()
        sim_other[row_arange, pred_cls_q] = -1e9
        best_other = sim_other.max(axis=1)
        proto_dist = 1.0 - np.where(sim_pred > -1e5, sim_pred, 0.0)
        proto_margin = np.where(sim_pred > -1e5, sim_pred - best_other, 0.0)
        proto_ambig = np.where(best_other > -1e5, best_other - sim_pred, 0.0)
        outs.append(np.stack([maha, proto_dist, proto_margin, proto_ambig], axis=1).astype(np.float32))

    names = [f"{prefix}_maha_ood", f"{prefix}_proto_dist", f"{prefix}_proto_margin", f"{prefix}_proto_ambig"]
    return outs, names


def _pca_maha(E_tr_raw: np.ndarray, queries_raw: list[np.ndarray], k: int = 32) -> list[np.ndarray]:
    """PCA-k whitened Mahalanobis distance fit strictly on E_tr_raw."""
    E_tr = _l2_norm(E_tr_raw)
    mu = E_tr.mean(axis=0, keepdims=True)
    _, S, Vt = np.linalg.svd(E_tr - mu, full_matrices=False)
    ke = max(1, min(k, Vt.shape[0]))
    V = Vt[:ke].T
    std_pc = np.maximum(S[:ke] / math.sqrt(max(1, len(E_tr) - 1)), 1e-3)
    outs = []
    for E_raw in queries_raw:
        Eq = _l2_norm(E_raw)
        zq = ((Eq - mu) @ V) / (std_pc + 0.05)
        outs.append(np.linalg.norm(zq, axis=1).astype(np.float32))
    return outs


def build_ultra_features_per_fold(
    tv: dict[str, Any],
    te: dict[str, Any] | None,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    stateless_tv: dict[str, tuple[np.ndarray, list[str]]],
    stateless_te: dict[str, tuple[np.ndarray, list[str]]] | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, list[str]]:
    """Build strictly fold-internal, leakage-free Ultra-V2 features (Base + G1 + G2 + G3 + G4 + G5 + G7)."""
    base_tr = np.concatenate(
        [tv["X_tabular"][tr_idx]]
        + [stateless_tv[g][0][tr_idx] for g in ("G1_Interact", "G4_ConfPairs", "G5_DupRatios")],
        axis=1,
    )
    base_va = np.concatenate(
        [tv["X_tabular"][va_idx]]
        + [stateless_tv[g][0][va_idx] for g in ("G1_Interact", "G4_ConfPairs", "G5_DupRatios")],
        axis=1,
    )
    base_te = (
        np.concatenate(
            [te["X_tabular"]]
            + [stateless_te[g][0] for g in ("G1_Interact", "G4_ConfPairs", "G5_DupRatios")],
            axis=1,
        )
        if (te is not None and stateless_te is not None)
        else None
    )

    names = list(tv["feature_names"])
    for g in ("G1_Interact", "G4_ConfPairs", "G5_DupRatios"):
        names.extend(stateless_tv[g][1])

    # Embeddings (fallback cleanly to emb_p5 if emb_hs is absent in older .npz)
    has_hs = tv.get("emb_hs") is not None and (te is None or te.get("emb_hs") is not None)
    hs_src_tv = tv["emb_hs"] if has_hs else tv["emb_p5"]
    hs_src_te = (te["emb_hs"] if has_hs else te["emb_p5"]) if te is not None else None

    p5_tr, p5_va = _l2_norm(tv["emb_p5"][tr_idx]), _l2_norm(tv["emb_p5"][va_idx])
    hs_tr, hs_va = _l2_norm(hs_src_tv[tr_idx]), _l2_norm(hs_src_tv[va_idx])
    p5_te = _l2_norm(te["emb_p5"]) if te is not None else None
    hs_te = _l2_norm(hs_src_te) if hs_src_te is not None else None

    cls_tr = np.nan_to_num(tv["class_max_conf"][tr_idx], nan=0.0).astype(np.float32)
    cls_va = np.nan_to_num(tv["class_max_conf"][va_idx], nan=0.0).astype(np.float32)
    cls_te = np.nan_to_num(te["class_max_conf"], nan=0.0).astype(np.float32) if te is not None else None
    pred_cls_tr = np.argmax(cls_tr, axis=1)
    pred_cls_va = np.argmax(cls_va, axis=1)
    pred_cls_te = np.argmax(cls_te, axis=1) if cls_te is not None else None
    n_cls = cls_tr.shape[1]

    # G2: Soft kNN posteriors & novelty (exact LOO on tr_idx)
    g2_p5_tr, n_p5 = _soft_knn_cls_feats(p5_tr, pred_cls_tr, p5_tr, pred_cls_tr, cls_tr, n_cls, True, "p5")
    g2_p5_va, _ = _soft_knn_cls_feats(p5_tr, pred_cls_tr, p5_va, pred_cls_va, cls_va, n_cls, False, "p5")
    g2_hs_tr, n_hs = _soft_knn_cls_feats(hs_tr, pred_cls_tr, hs_tr, pred_cls_tr, cls_tr, n_cls, True, "hs")
    g2_hs_va, _ = _soft_knn_cls_feats(hs_tr, pred_cls_tr, hs_va, pred_cls_va, cls_va, n_cls, False, "hs")
    g2_tr = np.concatenate([g2_p5_tr, g2_hs_tr], axis=1)
    g2_va = np.concatenate([g2_p5_va, g2_hs_va], axis=1)
    g2_n = n_p5 + n_hs

    if te is not None and p5_te is not None and hs_te is not None and pred_cls_te is not None and cls_te is not None:
        g2_p5_te, _ = _soft_knn_cls_feats(p5_tr, pred_cls_tr, p5_te, pred_cls_te, cls_te, n_cls, False, "p5")
        g2_hs_te, _ = _soft_knn_cls_feats(hs_tr, pred_cls_tr, hs_te, pred_cls_te, cls_te, n_cls, False, "hs")
        g2_te = np.concatenate([g2_p5_te, g2_hs_te], axis=1)
    else:
        g2_te = None

    # G3: Shrinkage Mahalanobis OOD + class-prototype margin
    q_p5 = [(p5_tr, pred_cls_tr), (p5_va, pred_cls_va)]
    q_hs = [(hs_tr, pred_cls_tr), (hs_va, pred_cls_va)]
    if p5_te is not None and hs_te is not None and pred_cls_te is not None:
        q_p5.append((p5_te, pred_cls_te))
        q_hs.append((hs_te, pred_cls_te))
    p5_maha_list, m_p5 = _maha_and_proto(p5_tr, pred_cls_tr, q_p5, n_cls, "p5")
    hs_maha_list, m_hs = _maha_and_proto(hs_tr, pred_cls_tr, q_hs, n_cls, "hs")
    g3_tr = np.concatenate([p5_maha_list[0], hs_maha_list[0]], axis=1)
    g3_va = np.concatenate([p5_maha_list[1], hs_maha_list[1]], axis=1)
    g3_te = np.concatenate([p5_maha_list[2], hs_maha_list[2]], axis=1) if len(p5_maha_list) == 3 else None
    g3_n = m_p5 + m_hs

    # G7: Physics x Latent OOD multiplicative interactions
    idx_hs_maha = g3_n.index("hs_maha_ood")
    idx_hs_d1 = g2_n.index("hs_sknn_dist1")
    idx_hs_d15 = g2_n.index("hs_sknn_dist15")

    hs_q_raw = [hs_src_tv[tr_idx], hs_src_tv[va_idx]] + ([hs_src_te] if hs_src_te is not None else [])
    p5_q_raw = [tv["emb_p5"][tr_idx], tv["emb_p5"][va_idx]] + ([te["emb_p5"]] if te is not None else [])
    hs_pm_list = _pca_maha(hs_src_tv[tr_idx], hs_q_raw, k=32)
    p5_pm_list = _pca_maha(tv["emb_p5"][tr_idx], p5_q_raw, k=32)

    def _make_g7(
        data_dict: dict[str, Any],
        idx_slice: np.ndarray | None,
        hs_maha: np.ndarray,
        hs_d1: np.ndarray,
        hs_d15: np.ndarray,
        hs_pm: np.ndarray,
        p5_pm: np.ndarray,
    ) -> tuple[np.ndarray, list[str]]:
        X_s = data_dict["X_tabular"][idx_slice] if idx_slice is not None else data_dict["X_tabular"]
        fn_s = data_dict["feature_names"]
        area = _get_col(X_s, fn_s, "box_area_mean")
        inv_obj = _get_col(X_s, fn_s, "rf_inv_soft_obj_count")
        tta_f_l1 = _get_col(X_s, fn_s, "tta_rf_final_box_l1_cw")
        tta_s_l1 = _get_col(X_s, fn_s, "tta_scale_final_box_l1_cw")
        tta_f_h = _get_col(X_s, fn_s, "tta_rf_all_hungarian_cost")
        tta_s_h = _get_col(X_s, fn_s, "tta_scale_all_hungarian_cost")
        tta_geom_l1 = np.sqrt(np.maximum(0.0, tta_f_l1 * tta_s_l1))
        tta_geom_h = np.sqrt(np.maximum(0.0, tta_f_h * tta_s_h))
        sqrt_area = np.sqrt(np.maximum(area, 0.0))
        d = {
            "g7_tta_geom_hung": tta_geom_h,
            "g7_tta_geom_l1_x_inv_obj": tta_geom_l1 * inv_obj,
            "g7_tta_geom_h_x_inv_obj": tta_geom_h * inv_obj,
            "g7_tta_geom_l1_x_sqrt_area": tta_geom_l1 * sqrt_area,
            "g7_tta_geom_h_x_sqrt_area": tta_geom_h * sqrt_area,
            "g7_hs_maha_x_inv_obj": hs_maha * inv_obj,
            "g7_hs_maha_x_sqrt_area": hs_maha * sqrt_area,
            "g7_hs_maha_x_tta_geom": hs_maha * (tta_geom_l1 + 0.1),
            "g7_hs_d1_x_inv_obj": hs_d1 * inv_obj,
            "g7_hs_d1_x_tta_geom": hs_d1 * (tta_geom_l1 + 0.1),
            "g7_hs_d1_x_sqrt_area": hs_d1 * sqrt_area,
            "g7_hs_d15_x_inv_obj": hs_d15 * inv_obj,
            "g7_hs_pca32_maha": hs_pm,
            "g7_p5_pca32_maha": p5_pm,
            "g7_hs_pca32_x_tta_geom": hs_pm * (tta_geom_l1 + 0.1),
        }
        return np.stack(list(d.values()), axis=1).astype(np.float32), list(d.keys())

    g7_tr, g7_n = _make_g7(
        tv, tr_idx, g3_tr[:, idx_hs_maha], g2_tr[:, idx_hs_d1], g2_tr[:, idx_hs_d15], hs_pm_list[0], p5_pm_list[0]
    )
    g7_va, _ = _make_g7(
        tv, va_idx, g3_va[:, idx_hs_maha], g2_va[:, idx_hs_d1], g2_va[:, idx_hs_d15], hs_pm_list[1], p5_pm_list[1]
    )
    if te is not None and base_te is not None and g2_te is not None and g3_te is not None:
        g7_te, _ = _make_g7(
            te, None, g3_te[:, idx_hs_maha], g2_te[:, idx_hs_d1], g2_te[:, idx_hs_d15], hs_pm_list[2], p5_pm_list[2]
        )
        X_te = np.concatenate([base_te, g2_te, g3_te, g7_te], axis=1)
    else:
        X_te = None

    X_tr = np.concatenate([base_tr, g2_tr, g3_tr, g7_tr], axis=1)
    X_va = np.concatenate([base_va, g2_va, g3_va, g7_va], axis=1)
    all_names = names + g2_n + g3_n + g7_n
    return X_tr, X_va, X_te, all_names


def _robust_z_from_ref(x_ref: np.ndarray, x_q: np.ndarray) -> np.ndarray:
    """Robust asinh z-score standardized strictly on fold reference distribution."""
    ref = np.nan_to_num(x_ref, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float64)
    q = np.nan_to_num(x_q, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float64)
    mu = float(np.mean(ref))
    sd = max(float(np.std(ref)), 1e-6)
    z = (q - mu) / sd
    return (2.0 * np.arcsinh(z / 2.0)).astype(np.float32)


def compute_physics_prior(X_ref: np.ndarray, X_q: np.ndarray, names: list[str]) -> np.ndarray:
    """Zero-parameter, shift-proof physical failure score combining 6 orthogonal TTA/SetCriterion/HS-OOD pillars."""
    score = np.zeros(X_q.shape[0], dtype=np.float64)
    w_tot = 0.0
    for fn, w in PHYSICS_PILLARS:
        if fn in names:
            j = names.index(fn)
            score += w * _robust_z_from_ref(X_ref[:, j], X_q[:, j])
            w_tot += w
    if w_tot < 1e-6:
        return np.zeros(X_q.shape[0], dtype=np.float32)
    score /= w_tot
    return ((score - score.mean()) / max(float(score.std()), 1e-6)).astype(np.float32)


# ---------------------------------------------------------------------------
# Scale-Invariant Upper-Tail Ranking Losses (LambdaNDCG + Top-K ListMLE)
# ---------------------------------------------------------------------------


def _gains(y_raw: torch.Tensor, mode: str = "pow15") -> torch.Tensor:
    y_pos = y_raw.clamp_min(0.0)
    if mode == "pow15":
        return y_pos.pow(1.5)
    if mode == "pow2":
        return y_pos.pow(2.0)
    if mode == "linear":
        return y_pos
    return y_pos.pow(1.5)


def loss_lambda_ndcg(
    pred: torch.Tensor,
    y_raw: torch.Tensor,
    gain_mode: str = "pow15",
    sigma: float = 1.0,
) -> torch.Tensor:
    """Exact LambdaLoss / NDCG-Loss2 (Wang et al. 2018) with power-law upper-tail gains."""
    n = pred.shape[0]
    if n < 3:
        return pred.new_tensor(0.0)
    gains = _gains(y_raw, gain_mode)
    ideal_gains, _ = torch.sort(gains, descending=True)
    pos = torch.arange(1, n + 1, device=pred.device, dtype=pred.dtype)
    discounts = 1.0 / torch.log2(pos + 1.0)
    idcg = (ideal_gains * discounts).sum().clamp_min(EPS)

    with torch.no_grad():
        pred_order = torch.argsort(pred, descending=True)
        pred_rank = torch.empty(n, device=pred.device, dtype=pred.dtype)
        pred_rank[pred_order] = pos
        disc_pred = 1.0 / torch.log2(pred_rank + 1.0)
        diff_g = gains.unsqueeze(1) - gains.unsqueeze(0)
        diff_d = (disc_pred.unsqueeze(1) - disc_pred.unsqueeze(0)).abs()
        delta_ndcg = (diff_g.abs() * diff_d) / idcg

    valid = (gains.unsqueeze(1) - gains.unsqueeze(0)) > 1e-4
    if not valid.any():
        return pred.new_tensor(0.0)
    w = delta_ndcg[valid]
    if w.sum() < EPS:
        return pred.new_tensor(0.0)
    diff_p = pred.unsqueeze(1) - pred.unsqueeze(0)
    return (F.softplus(-sigma * diff_p[valid]) * w).sum() / w.sum().clamp_min(EPS)


def loss_listmle(
    pred: torch.Tensor,
    y_raw: torch.Tensor,
    top_k_frac: float | None = 0.35,
    weight_by_gain: bool = True,
) -> torch.Tensor:
    """Truncated Top-K Gain-Weighted Plackett-Luce (ListMLE) loss focused on worst losses."""
    n = pred.shape[0]
    if n < 3:
        return pred.new_tensor(0.0)
    order = torch.argsort(y_raw, descending=True)
    s_ord = pred[order]
    y_ord = y_raw[order]
    mask = torch.triu(torch.ones((n, n), device=pred.device, dtype=torch.bool))
    s_mat = s_ord.unsqueeze(0).expand(n, n).masked_fill(~mask, -1e9)
    log_denom = torch.logsumexp(s_mat, dim=1)
    nll = log_denom - s_ord

    k = n if top_k_frac is None else max(2, int(round(top_k_frac * n)))
    if weight_by_gain:
        pos = torch.arange(1, k + 1, device=pred.device, dtype=pred.dtype)
        w = (y_ord[:k].clamp_min(0.0) / torch.log2(pos + 1.0)).detach()
        return (nll[:k] * w).sum() / w.sum().clamp_min(EPS)
    return nll[:k].mean()


class SplitAwareChampRankLoss(nn.Module):
    """Split-aware composite pure-ranking objective: LambdaNDCG(y^1.5) + ListMLE_Top35."""

    def __init__(
        self,
        val_weight: float = 0.85,
        lambda_weight: float = 0.60,
        listmle_weight: float = 0.40,
        listmle_topk: float = 0.35,
        gain_mode: str = "pow15",
        task_weights: tuple[float, float, float, float] = (0.60, 0.13, 0.14, 0.13),
    ) -> None:
        super().__init__()
        self.val_weight = float(val_weight)
        self.lambda_weight = float(lambda_weight)
        self.listmle_weight = float(listmle_weight)
        self.listmle_topk = float(listmle_topk)
        self.gain_mode = str(gain_mode)
        self.task_weights = task_weights

    def core_loss(self, pred: torch.Tensor, y_raw: torch.Tensor) -> torch.Tensor:
        out = pred.new_tensor(0.0)
        if self.lambda_weight > 0.0:
            out = out + self.lambda_weight * loss_lambda_ndcg(pred, y_raw, gain_mode=self.gain_mode)
        if self.listmle_weight > 0.0:
            out = out + self.listmle_weight * loss_listmle(
                pred, y_raw, top_k_frac=self.listmle_topk, weight_by_gain=True
            )
        return out

    def forward(self, preds: torch.Tensor, y_raw: torch.Tensor, split_ids: torch.Tensor) -> torch.Tensor:
        tr_m = split_ids == 0
        va_m = split_ids == 1
        has_tr = int(tr_m.sum().item()) >= 3
        has_va = int(va_m.sum().item()) >= 3
        total = preds.new_tensor(0.0)
        for col, w in enumerate(self.task_weights):
            if w <= 0.0:
                continue
            if has_tr and has_va and self.val_weight < 0.999:
                l_tr = self.core_loss(preds[tr_m, col], y_raw[tr_m, col])
                l_va = self.core_loss(preds[va_m, col], y_raw[va_m, col])
                total = total + w * ((1.0 - self.val_weight) * l_tr + self.val_weight * l_va)
            elif has_va:
                total = total + w * self.core_loss(preds[va_m, col], y_raw[va_m, col])
            elif has_tr:
                total = total + w * self.core_loss(preds[tr_m, col], y_raw[tr_m, col])
            else:
                total = total + w * self.core_loss(preds[:, col], y_raw[:, col])
        return total


# ---------------------------------------------------------------------------
# Shift-Proof Neural & Kernel Architectures
# ---------------------------------------------------------------------------


class MonotonicRiskNet(nn.Module):
    """Non-negative constrained risk ranker (w_j = softplus >= 0): immune to AL sign-flip overfitting."""

    def __init__(self, d_in: int) -> None:
        super().__init__()
        self.raw_w = nn.Parameter(torch.zeros(d_in))
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = F.softplus(self.raw_w)
        w = w / (w.sum() + 1e-6) * math.sqrt(float(max(1, x.shape[1])))
        s = x @ w + self.bias
        return s.unsqueeze(1).expand(-1, 4)


class CompactTabNet(nn.Module):
    """Lightweight regularized tabular Residual MLP with linear skip connection."""

    def __init__(
        self,
        d_in: int,
        hidden: int = 48,
        dropout: float = 0.50,
        feat_dropout: float = 0.25,
        n_blocks: int = 1,
        use_linear_skip: bool = True,
    ) -> None:
        super().__init__()
        self.feat_drop = nn.Dropout(feat_dropout)
        self.in_proj = nn.Sequential(
            nn.Linear(d_in, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(hidden),
                    nn.SiLU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden, hidden),
                    nn.LayerNorm(hidden),
                    nn.SiLU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden, hidden),
                )
                for _ in range(n_blocks)
            ]
        )
        self.norm = nn.LayerNorm(hidden)
        self.head = nn.Linear(hidden, 4)
        self.linear_skip = nn.Linear(d_in, 4) if use_linear_skip else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_d = self.feat_drop(x)
        h = self.in_proj(x_d)
        for blk in self.blocks:
            h = h + blk(h)
        out = self.head(self.norm(h))
        if self.linear_skip is not None:
            out = out + self.linear_skip(x_d)
        return out


class ResidualPriorNet(nn.Module):
    """Compact MLP anchored to the 0-param PhysicsPrior via a bounded residual scale."""

    def __init__(
        self,
        d_in: int,
        hidden: int = 48,
        dropout: float = 0.50,
        feat_dropout: float = 0.25,
        n_blocks: int = 1,
    ) -> None:
        super().__init__()
        self.net = CompactTabNet(
            d_in=d_in,
            hidden=hidden,
            dropout=dropout,
            feat_dropout=feat_dropout,
            n_blocks=n_blocks,
            use_linear_skip=True,
        )
        self.res_scale = nn.Parameter(torch.tensor(0.35))

    def forward(self, x: torch.Tensor, prior: torch.Tensor) -> torch.Tensor:
        return prior.unsqueeze(1) + self.res_scale.clamp(0.0, 1.0) * self.net(x)


class LinearRankerNet(nn.Module):
    """Regularized pure linear ranker with feature dropout."""

    def __init__(self, d_in: int, feat_dropout: float = 0.25) -> None:
        super().__init__()
        self.drop = nn.Dropout(feat_dropout)
        self.fc = nn.Linear(d_in, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.drop(x))


def fit_predict_laplacian_krr(
    X_ref: np.ndarray,
    y_ref: np.ndarray,
    X_queries: list[np.ndarray],
    alpha: float = 3.0,
    winsor_q: float = 0.95,
) -> list[np.ndarray]:
    """Shift-proof Winsorized (y^1.0 @ q95) Laplacian (L1) Kernel Ridge Regression (pure NumPy)."""
    if len(X_ref) < 3 or float(np.std(y_ref)) < 1e-6:
        return [np.zeros(len(Xq), dtype=np.float32) for Xq in X_queries]

    y_win = np.minimum(np.maximum(y_ref, 0.0), float(np.quantile(y_ref, winsor_q)))
    y_t = (y_win - y_win.mean()) / max(float(y_win.std()), 1e-6)

    def _lap_dist(A: np.ndarray, B: np.ndarray) -> np.ndarray:
        D1 = np.empty((A.shape[0], B.shape[0]), dtype=np.float32)
        bs = 1024
        for s in range(0, A.shape[0], bs):
            D1[s : s + bs] = np.sum(np.abs(A[s : s + bs, None, :] - B[None, :, :]), axis=2)
        return D1

    D_tr = _lap_dist(X_ref, X_ref)
    pos_d = D_tr[D_tr > 0]
    med = float(np.median(pos_d)) if pos_d.size > 0 else 1.0
    gamma = 1.0 / max(med, 1e-6)
    K_tr = np.exp(-gamma * D_tr)
    dual_w = np.linalg.solve(K_tr + float(alpha) * np.eye(len(X_ref), dtype=np.float32), y_t.astype(np.float32))

    preds: list[np.ndarray] = []
    for Xq in X_queries:
        D_q = _lap_dist(Xq, X_ref)
        K_q = np.exp(-gamma * D_q)
        p = K_q @ dual_w
        preds.append(((p - p.mean()) / max(float(p.std()), 1e-6)).astype(np.float32))
    return preds


def fuse_predictions(
    preds: list[np.ndarray],
    weights: list[float],
    mode: str = "lse",
    beta: float = 1.5,
) -> np.ndarray:
    """Tail-preserving ensemble fusion: LogSumExp (default), linear, or percentile power-rank."""
    w = np.asarray(weights, dtype=np.float64)
    w = w / max(float(w.sum()), EPS)
    Z = np.stack([(p - p.mean()) / max(float(p.std()), 1e-6) for p in preds], axis=0)  # [M, N]
    if mode == "linear":
        out = np.sum(Z * w[:, None], axis=0)
    elif mode == "lse":
        b = max(float(beta), 0.1)
        m = np.max(b * Z, axis=0)
        out = (m + np.log(np.sum(w[:, None] * np.exp(b * Z - m[None, :]), axis=0))) / b
    elif mode == "power_rank":
        q = max(float(beta), 1.0)
        n = Z.shape[1]
        R = np.empty_like(Z)
        for i in range(Z.shape[0]):
            order = np.argsort(Z[i])
            r = np.empty(n, dtype=np.float64)
            r[order] = np.linspace(1.0 / max(n, 1), 1.0, n)
            R[i] = r
        out = np.sum(w[:, None] * (R ** q), axis=0) ** (1.0 / q)
    else:
        raise ValueError(f"Unsupported fusion mode '{mode}'. Use 'lse', 'linear', or 'power_rank'.")
    return ((out - out.mean()) / max(float(out.std()), 1e-6)).astype(np.float32)

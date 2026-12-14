#!/usr/bin/env python3
"""Extract 43 literature-backed RF-DETR-native, multi-view TTA & visual-clutter features.

Complements the existing 171 raw features in `al_features_rf_detr_*.npz` with three
orthogonal, inference-time-only (zero ground-truth leakage) feature families:

  Family A (12 features) — High-Resolution 512px Upscale TTA (False-Negative & Small-Object Discovery)
      References: Kao et al. (ACCV 2018), Wang et al. (IEEE TMI 2019), Elezi et al. (CVPR 2022).
  Family B (15 features) — LAAL Gaussian-Noise/Photometric TTA, ViT Half-Patch Shift Equivariance
      (+8px, +8px) & 5-View BALD Consensus Variance
      References: Kao et al. (ACCV 2018), Ayhan & Berens (MIDL 2018), Zhang (ICML 2019),
                  Houlsby et al. (2011) / Gal et al. (ICML 2017).
  Family C (16 features) — Box-Edge Boundary Alignment, Visual Clutter (Rosenholtz Subband Entropy
      & Feature Congestion), Roy et al. NMS Suppression, DETR Query Competition & Near-Miss Energy
      References: Rosenholtz et al. (JoV 2007), Ionescu et al. (CVPR 2016), Roy et al. (BMVC 2018),
                  Liu et al. (NeurIPS 2020).

Outputs companion `.npz` files aligned 1-to-1 with `al_features_rf_detr_{split}.npz`.
"""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from extract_features_and_loss import (  # noqa: E402
    EPS,
    IMAGENET_MEAN,
    IMAGENET_STD,
    _compute_tta_stage_consistency,
    load_rgb_image,
    nms_numpy,
    paired_giou_numpy,
    pairwise_giou_numpy,
    pairwise_iou_numpy,
    solve_bipartite_assignment,
    square_resize_numpy,
    unpack_rfdetr_outputs_batch,
    weighted_mean,
)


def _binary_entropy(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1.0 - 1e-6)
    return -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p))


def _jsd_class_probs(p_a: np.ndarray, p_b: np.ndarray) -> np.ndarray:
    """Per-box normalized class-distribution Jensen-Shannon divergence between two views."""
    pa = np.clip(p_a, 1e-6, 1.0)
    pb = np.clip(p_b, 1e-6, 1.0)
    pa = pa / np.maximum(pa.sum(axis=-1, keepdims=True), 1e-6)
    pb = pb / np.maximum(pb.sum(axis=-1, keepdims=True), 1e-6)
    pm = 0.5 * (pa + pb)
    kl_a = np.sum(pa * np.log(np.maximum(pa / pm, 1e-8)), axis=-1)
    kl_b = np.sum(pb * np.log(np.maximum(pb / pm, 1e-8)), axis=-1)
    return (0.5 * (kl_a + kl_b)).astype(np.float32)


def _match_views_full(
    orig_boxes_xy: np.ndarray,
    orig_boxes_cx: np.ndarray,
    orig_probs: np.ndarray,
    pert_boxes_xy: np.ndarray,
    pert_boxes_cx: np.ndarray,
    pert_probs: np.ndarray,
    imgsz: int,
    conf_thresh: float = 0.05,
) -> dict[str, Any]:
    """Match base detections against a perturbed view via SetCriterion-style Hungarian cost."""
    max_o = orig_probs.max(axis=-1)
    max_p = pert_probs.max(axis=-1)

    o_idx = np.where(max_o >= conf_thresh)[0]
    if len(o_idx) > 40:
        o_idx = o_idx[np.argsort(-max_o[o_idx])[:40]]
    p_idx = np.where(max_p >= conf_thresh)[0]
    if len(p_idx) > 40:
        p_idx = p_idx[np.argsort(-max_p[p_idx])[:40]]

    if len(o_idx) > 0:
        keep_o = nms_numpy(orig_boxes_xy[o_idx], max_o[o_idx], iou_thresh=0.55)
        o_idx = o_idx[keep_o]
    if len(p_idx) > 0:
        keep_p = nms_numpy(pert_boxes_xy[p_idx], max_p[p_idx], iou_thresh=0.55)
        p_idx = p_idx[keep_p]

    n_o, n_p = len(o_idx), len(p_idx)
    if n_o == 0 and n_p == 0:
        return {
            "hung_mean": 0.0,
            "hung_max": 0.0,
            "giou_cw": 0.0,
            "l1_cw": 0.0,
            "jsd_cw": 0.0,
            "unmatched_pert_sum": 0.0,
            "unmatched_pert_max": 0.0,
            "unmatched_pert_small_sum": 0.0,
            "unmatched_both_sum": 0.0,
            "o_idx": o_idx,
            "matched_pert_boxes_cx": np.zeros((0, 4), dtype=np.float32),
            "matched_pert_probs": np.zeros((0, orig_probs.shape[-1]), dtype=np.float32),
            "matched_mask": np.zeros((0,), dtype=bool),
            "matched_giou_err": np.zeros((0,), dtype=np.float32),
        }

    if n_o == 0:
        ps = max_p[p_idx]
        p_areas = pert_boxes_cx[p_idx, 2] * pert_boxes_cx[p_idx, 3]
        return {
            "hung_mean": 1.5,
            "hung_max": 2.0,
            "giou_cw": 1.0,
            "l1_cw": 0.5,
            "jsd_cw": 0.5,
            "unmatched_pert_sum": float(np.sum(ps)),
            "unmatched_pert_max": float(np.max(ps)),
            "unmatched_pert_small_sum": float(np.sum(ps[p_areas < 0.04])),
            "unmatched_both_sum": float(np.sum(ps)),
            "o_idx": o_idx,
            "matched_pert_boxes_cx": np.zeros((0, 4), dtype=np.float32),
            "matched_pert_probs": np.zeros((0, orig_probs.shape[-1]), dtype=np.float32),
            "matched_mask": np.zeros((0,), dtype=bool),
            "matched_giou_err": np.zeros((0,), dtype=np.float32),
        }

    if n_p == 0:
        os_ = max_o[o_idx]
        return {
            "hung_mean": 1.5,
            "hung_max": 2.0,
            "giou_cw": 1.0,
            "l1_cw": 0.5,
            "jsd_cw": 0.5,
            "unmatched_pert_sum": 0.0,
            "unmatched_pert_max": 0.0,
            "unmatched_pert_small_sum": 0.0,
            "unmatched_both_sum": float(np.sum(os_)),
            "o_idx": o_idx,
            "matched_pert_boxes_cx": np.zeros((n_o, 4), dtype=np.float32),
            "matched_pert_probs": np.zeros((n_o, orig_probs.shape[-1]), dtype=np.float32),
            "matched_mask": np.zeros((n_o,), dtype=bool),
            "matched_giou_err": np.ones((n_o,), dtype=np.float32),
        }

    bo_xy, bp_xy = orig_boxes_xy[o_idx], pert_boxes_xy[p_idx]
    bo_cx, bp_cx = orig_boxes_cx[o_idx], pert_boxes_cx[p_idx]
    po, pp = orig_probs[o_idx], pert_probs[p_idx]
    so, sp = max_o[o_idx], max_p[p_idx]

    giou_mat = pairwise_giou_numpy(bo_xy, bp_xy)
    iou_mat = pairwise_iou_numpy(bo_xy, bp_xy)
    l1_mat = np.sum(np.abs(bo_cx[:, None, :] - bp_cx[None, :, :]), axis=-1)
    cls_mat = np.sum(np.abs(po[:, None, :] - pp[None, :, :]), axis=-1)
    cost_mat = 5.0 * l1_mat + 2.0 * (1.0 - giou_mat) + cls_mat

    r_ind, c_ind = solve_bipartite_assignment(cost_mat)
    valid = iou_mat[r_ind, c_ind] > 0.15
    m_r = r_ind[valid]
    m_c = c_ind[valid]

    matched_o = np.zeros(n_o, dtype=bool)
    matched_p = np.zeros(n_p, dtype=bool)
    matched_pert_cx = np.zeros((n_o, 4), dtype=np.float32)
    matched_pert_p = np.zeros((n_o, orig_probs.shape[-1]), dtype=np.float32)
    matched_giou_err = np.ones((n_o,), dtype=np.float32)

    if len(m_r) > 0:
        matched_o[m_r] = True
        matched_p[m_c] = True
        matched_pert_cx[m_r] = bp_cx[m_c]
        matched_pert_p[m_r] = pp[m_c]
        matched_giou_err[m_r] = 1.0 - giou_mat[m_r, m_c]

    unm_p_scores = sp[~matched_p]
    unm_p_areas = bp_cx[~matched_p, 2] * bp_cx[~matched_p, 3]
    unm_o_scores = so[~matched_o]

    if len(m_r) > 0:
        w_m = np.maximum(0.5 * (so[m_r] + sp[m_c]), 1e-3)
        m_cost = cost_mat[m_r, m_c]
        m_giou = 1.0 - giou_mat[m_r, m_c]
        m_l1 = l1_mat[m_r, m_c]
        m_jsd = _jsd_class_probs(po[m_r], pp[m_c])
        hung_mean = weighted_mean(m_cost, w_m)
        hung_max = float(np.max(m_cost))
        giou_cw = weighted_mean(m_giou, w_m)
        l1_cw = weighted_mean(m_l1, w_m)
        jsd_cw = weighted_mean(m_jsd, w_m)
    else:
        hung_mean = 2.0
        hung_max = 2.5
        giou_cw = 1.0
        l1_cw = 0.5
        jsd_cw = 0.5

    return {
        "hung_mean": hung_mean,
        "hung_max": hung_max,
        "giou_cw": giou_cw,
        "l1_cw": l1_cw,
        "jsd_cw": jsd_cw,
        "unmatched_pert_sum": float(np.sum(unm_p_scores)) if unm_p_scores.size else 0.0,
        "unmatched_pert_max": float(np.max(unm_p_scores)) if unm_p_scores.size else 0.0,
        "unmatched_pert_small_sum": float(np.sum(unm_p_scores[unm_p_areas < 0.04]))
        if unm_p_scores.size
        else 0.0,
        "unmatched_both_sum": float(np.sum(unm_p_scores) + np.sum(unm_o_scores)),
        "o_idx": o_idx,
        "matched_pert_boxes_cx": matched_pert_cx,
        "matched_pert_probs": matched_pert_p,
        "matched_mask": matched_o,
        "matched_giou_err": matched_giou_err,
    }


def _compute_visual_clutter_and_box_alignment(
    img_sq_u8: np.ndarray,
    boxes_xy: np.ndarray,
    scores: np.ndarray,
    imgsz: int,
) -> dict[str, float]:
    """Rosenholtz visual clutter (subband entropy, feature congestion) + box-edge alignment + unexplained clutter."""
    rgb = img_sq_u8.astype(np.float32) / 255.0
    gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    rg = rgb[..., 0] - rgb[..., 1]
    by = 0.5 * (rgb[..., 0] + rgb[..., 1]) - rgb[..., 2]

    # Fast Sobel-like gradient magnitude & orientation on resized image
    gx = np.zeros_like(gray)
    gy = np.zeros_like(gray)
    gx[:, 1:-1] = 0.5 * (gray[:, 2:] - gray[:, :-2])
    gy[1:-1, :] = 0.5 * (gray[2:, :] - gray[:-2, :])
    gmag = np.sqrt(gx * gx + gy * gy + 1e-10)
    gori = np.arctan2(gy, gx)

    # 1. Rosenholtz Subband Entropy (sum of Shannon entropies across luminance, R-G, B-Y, grad orientation)
    def _hist_ent(arr: np.ndarray, bins: int, rng: tuple[float, float]) -> float:
        h, _ = np.histogram(arr, bins=bins, range=rng)
        p = h.astype(np.float64)
        s = p.sum()
        if s <= 0:
            return 0.0
        p /= s
        p = p[p > 0]
        return float(-np.sum(p * np.log(p)))

    subband_ent = (
        _hist_ent(gray, 32, (0.0, 1.0))
        + 0.5 * _hist_ent(rg, 32, (-1.0, 1.0))
        + 0.5 * _hist_ent(by, 32, (-1.0, 1.0))
        + _hist_ent(gori, 16, (-np.pi, np.pi))
    )

    # 2. Rosenholtz Feature Congestion (mean local 8x8 patch std across lum, rg, by, gmag)
    h, w = gray.shape
    ph, pw = h // 8, w // 8
    ch_stack = np.stack([gray[: ph * 8, : pw * 8], rg[: ph * 8, : pw * 8], by[: ph * 8, : pw * 8], gmag[: ph * 8, : pw * 8]], axis=0)
    blocks = ch_stack.reshape(4, ph, 8, pw, 8)
    patch_std = blocks.std(axis=(2, 4))  # [4, ph, pw]
    feat_congestion = float(np.mean(patch_std))

    # 3. Foreground box mask + per-box edge gradient snap + FG-vs-BG color contrast
    fg_mask = np.zeros((h, w), dtype=bool)
    keep = scores >= 0.25
    b_fg = boxes_xy[keep]
    s_fg = scores[keep]
    if len(b_fg) == 0 and len(boxes_xy) > 0:
        top1 = int(np.argmax(scores))
        b_fg = boxes_xy[top1 : top1 + 1]
        s_fg = scores[top1 : top1 + 1]

    edge_ratios: list[float] = []
    fg_bg_contrasts: list[float] = []
    border_fracs: list[float] = []
    valid_ws: list[float] = []

    for bi in range(len(b_fg)):
        x1 = int(np.clip(np.floor(b_fg[bi, 0]), 0, w - 1))
        y1 = int(np.clip(np.floor(b_fg[bi, 1]), 0, h - 1))
        x2 = int(np.clip(np.ceil(b_fg[bi, 2]), x1 + 1, w))
        y2 = int(np.clip(np.ceil(b_fg[bi, 3]), y1 + 1, h))
        fg_mask[y1:y2, x1:x2] = True

        bw_px = max(1, x2 - x1)
        bh_px = max(1, y2 - y1)
        # Perimeter touching image border (truncation indicator)
        touch = 0.0
        if x1 <= 2:
            touch += bh_px
        if x2 >= w - 2:
            touch += bh_px
        if y1 <= 2:
            touch += bw_px
        if y2 >= h - 2:
            touch += bw_px
        border_fracs.append(touch / max(2.0 * (bw_px + bh_px), 1.0))

        # Box-edge gradient alignment (2px band along all 4 sides vs interior mean)
        band = 2
        top_g = gmag[max(0, y1 - band) : min(h, y1 + band + 1), x1:x2]
        bot_g = gmag[max(0, y2 - band - 1) : min(h, y2 + band), x1:x2]
        lft_g = gmag[y1:y2, max(0, x1 - band) : min(w, x1 + band + 1)]
        rgt_g = gmag[y1:y2, max(0, x2 - band - 1) : min(w, x2 + band)]
        edge_g = float(
            np.mean(
                [
                    float(top_g.mean()) if top_g.size else 0.0,
                    float(bot_g.mean()) if bot_g.size else 0.0,
                    float(lft_g.mean()) if lft_g.size else 0.0,
                    float(rgt_g.mean()) if rgt_g.size else 0.0,
                ]
            )
        )
        inner_g = float(gmag[y1:y2, x1:x2].mean()) if (x2 > x1 and y2 > y1) else 0.0
        edge_ratios.append(edge_g / (inner_g + 0.02))

        # FG-vs-surrounding-ring RGB contrast
        pad_x = max(3, int(round(0.20 * bw_px)))
        pad_y = max(3, int(round(0.20 * bh_px)))
        ox1, oy1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
        ox2, oy2 = min(w, x2 + pad_x), min(h, y2 + pad_y)
        fg_rgb = rgb[y1:y2, x1:x2]
        fg_mean = fg_rgb.reshape(-1, 3).mean(axis=0)
        outer_mask = np.ones((oy2 - oy1, ox2 - ox1), dtype=bool)
        outer_mask[y1 - oy1 : y2 - oy1, x1 - ox1 : x2 - ox1] = False
        if outer_mask.any():
            bg_rgb = rgb[oy1:oy2, ox1:ox2][outer_mask]
            bg_mean = bg_rgb.mean(axis=0)
            fg_bg_contrasts.append(float(np.linalg.norm(fg_mean - bg_mean)))
        else:
            fg_bg_contrasts.append(0.0)
        valid_ws.append(float(s_fg[bi]))

    if valid_ws:
        w_arr = np.asarray(valid_ws, dtype=np.float32)
        edge_ratio_cw = weighted_mean(np.asarray(edge_ratios, dtype=np.float32), w_arr)
        fg_bg_contrast_cw = weighted_mean(np.asarray(fg_bg_contrasts, dtype=np.float32), w_arr)
        border_perim_cw = weighted_mean(np.asarray(border_fracs, dtype=np.float32), w_arr)
    else:
        edge_ratio_cw = 0.0
        fg_bg_contrast_cw = 0.0
        border_perim_cw = 0.0

    bg_mask = ~fg_mask
    g_p80 = float(np.quantile(gmag, 0.80))
    if bg_mask.any():
        bg_g = gmag[bg_mask]
        unexp_edge_density = float(bg_g.mean())
        unexp_high_grad_frac = float(np.mean(bg_g >= g_p80))
    else:
        unexp_edge_density = 0.0
        unexp_high_grad_frac = 0.0

    fg_edge_density = float(gmag[fg_mask].mean()) if fg_mask.any() else float(gmag.mean())
    unexp_edge_ratio = unexp_edge_density / (fg_edge_density + 0.01)

    return {
        "lit_box_edge_grad_ratio_cw": edge_ratio_cw,
        "lit_box_fg_bg_color_contrast_cw": fg_bg_contrast_cw,
        "lit_box_border_perim_frac_cw": border_perim_cw,
        "lit_unexplained_edge_density": unexp_edge_density,
        "lit_unexplained_edge_ratio": unexp_edge_ratio,
        "lit_unexplained_high_grad_frac": unexp_high_grad_frac,
        "lit_img_subband_entropy": float(subband_ent),
        "lit_img_feature_congestion": float(feat_congestion),
    }


def _compute_detr_query_and_geometry_feats(
    st_boxes_xy: list[np.ndarray],
    st_boxes_cx: list[np.ndarray],
    st_probs: list[np.ndarray],
    st_logits: list[np.ndarray],
) -> dict[str, float]:
    """NMS suppression mass, runner-up query competition, trajectory oscillation, near-miss energy & crowding."""
    b_xy = st_boxes_xy[-1]
    b_cx = st_boxes_cx[-1]
    p_fin = st_probs[-1]
    l_fin = st_logits[-1]
    max_p = p_fin.max(axis=-1)

    # 1. NMS suppression mass & drop ratio (Roy et al., BMVC 2018)
    idx_010 = np.where(max_p >= 0.10)[0]
    if len(idx_010) > 0:
        keep_rel = nms_numpy(b_xy[idx_010], max_p[idx_010], iou_thresh=0.55)
        keep_mask = np.zeros(len(idx_010), dtype=bool)
        keep_mask[keep_rel] = True
        sup_scores = max_p[idx_010[~keep_mask]]
        nms_sup_sum = float(np.sum(sup_scores))
        nms_drop_ratio = float((len(idx_010) - len(keep_rel)) / (len(idx_010) + 1.0))
        kept_idx = idx_010[keep_rel]
    else:
        nms_sup_sum = 0.0
        nms_drop_ratio = 0.0
        kept_idx = np.array([int(np.argmax(max_p))], dtype=np.int64) if len(max_p) else np.zeros((0,), dtype=np.int64)

    # 2. Runner-up query competition margin (winner vs strongest overlapping rival query)
    if len(kept_idx) > 0:
        all_cand = np.where(max_p >= 0.03)[0]
        if len(all_cand) > 1:
            iou_kc = pairwise_iou_numpy(b_xy[kept_idx], b_xy[all_cand])
            margins = []
            for ki, qk in enumerate(kept_idx):
                rivals = (all_cand != qk) & (iou_kc[ki] >= 0.30)
                if np.any(rivals):
                    best_rival_s = float(np.max(max_p[all_cand[rivals]]))
                    margins.append(max(0.0, float(max_p[qk]) - best_rival_s))
                else:
                    margins.append(float(max_p[qk]))
            query_margin_cw = weighted_mean(np.asarray(margins, dtype=np.float32), max_p[kept_idx])
        else:
            query_margin_cw = float(max_p[kept_idx[0]])
    else:
        query_margin_cw = 0.0

    # 3. Decoder trajectory oscillation ratio & final-layer convergence slope
    if len(st_boxes_cx) >= 2 and len(kept_idx) > 0:
        path_len = np.zeros(len(kept_idx), dtype=np.float32)
        for s in range(1, len(st_boxes_cx)):
            path_len += np.sum(np.abs(st_boxes_cx[s][kept_idx] - st_boxes_cx[s - 1][kept_idx]), axis=-1)
        net_disp = np.sum(np.abs(st_boxes_cx[-1][kept_idx] - st_boxes_cx[0][kept_idx]), axis=-1)
        osc_ratio = path_len / (net_disp + 0.02)
        osc_cw = weighted_mean(osc_ratio, max_p[kept_idx])

        p_prev = st_probs[-2][kept_idx].max(axis=-1)
        p_last = max_p[kept_idx]
        prob_slope_cw = weighted_mean(np.abs(p_last - p_prev), np.maximum(p_last, 1e-3))
    else:
        osc_cw = 1.0
        prob_slope_cw = 0.0

    # 4. Background / near-miss queries free-energy tail (queries just below FG where FNs hide!)
    order_desc = np.argsort(-max_p)
    n_fg = int(np.sum(max_p >= 0.25))
    lo = min(max(n_fg, 1), max(len(order_desc) - 1, 0))
    hi = min(lo + 15, len(order_desc))
    if hi > lo:
        nm_logits = l_fin[order_desc[lo:hi]]
        m_l = nm_logits.max(axis=-1, keepdims=True)
        nm_energy = (m_l[:, 0] + np.log(np.sum(np.exp(nm_logits - m_l), axis=-1) + 1e-8)).astype(np.float32)
        bg_near_miss_energy = float(np.mean(nm_energy))
    else:
        bg_near_miss_energy = -10.0

    # 5. Spatial crowding (center-to-center NN distance) & multi-scale log-area std
    fg_kept = kept_idx[max_p[kept_idx] >= 0.20]
    if len(fg_kept) == 0:
        fg_kept = kept_idx[:1]
    areas = np.clip(b_cx[fg_kept, 2] * b_cx[fg_kept, 3], 1e-5, 1.0)
    log_area_std = float(np.std(np.log(areas))) if len(areas) >= 2 else 0.0

    if len(fg_kept) >= 2:
        centers = b_cx[fg_kept, :2]
        dmat = np.linalg.norm(centers[:, None, :] - centers[None, :, :], axis=-1)
        np.fill_diagonal(dmat, 1e9)
        spatial_nn_dist = float(np.mean(np.min(dmat, axis=1)))
    else:
        spatial_nn_dist = 1.0

    return {
        "lit_nms_suppressed_prob_sum": nms_sup_sum,
        "lit_nms_drop_ratio": nms_drop_ratio,
        "lit_query_hungarian_margin_cw": query_margin_cw,
        "lit_query_box_oscillation_cw": osc_cw,
        "lit_dec_prob_slope_last_cw": prob_slope_cw,
        "lit_bg_near_miss_energy": bg_near_miss_energy,
        "lit_box_spatial_nn_dist_mean": spatial_nn_dist,
        "lit_box_log_area_std": log_area_std,
    }


def _expected_iabce_from_probs(probs: np.ndarray) -> float:
    max_p = probs.max(axis=-1)
    fg = max_p >= 0.25
    if not np.any(fg):
        top = int(np.argmax(max_p))
        fg = np.zeros(len(max_p), dtype=bool)
        fg[top] = True
    p_fg = np.clip(max_p[fg], 1e-6, 1.0 - 1e-6)
    return float(np.mean(-p_fg * np.log(p_fg) - (1.0 - p_fg) * np.log(1.0 - p_fg)))


def _view_fg_prob_and_energy(probs: np.ndarray, logits: np.ndarray) -> tuple[float, float, float]:
    """Return (fg_prob_mean, free_energy_cw, expected_iabce) for a single view's final predictions."""
    max_p = probs.max(axis=-1)
    fg = max_p >= 0.25
    if not np.any(fg):
        top = int(np.argmax(max_p))
        fg = np.zeros(len(max_p), dtype=bool)
        fg[top] = True
    p_fg = np.clip(max_p[fg], 1e-6, 1.0 - 1e-6)
    fg_w = np.maximum(p_fg, 1e-3)
    fg_prob_mean = weighted_mean(p_fg, fg_w)
    iabce = float(np.mean(-p_fg * np.log(p_fg) - (1.0 - p_fg) * np.log(1.0 - p_fg)))
    l_fg = logits[fg]
    m_l = l_fg.max(axis=-1, keepdims=True)
    # Negative LogSumExp = Free Energy (higher => more uncertain / OOD, Liu et al. NeurIPS 2020)
    fe = -(m_l[:, 0] + np.log(np.sum(np.exp(l_fg - m_l), axis=-1) + 1e-8)).astype(np.float32)
    fe_cw = weighted_mean(fe, fg_w)
    return fg_prob_mean, fe_cw, iabce


def extract_for_npz(
    mdl: torch.nn.Module,
    ref_npz_path: Path,
    data_dir: Path,
    out_npz_path: Path,
    resolution: int = 384,
    hi_resolution: int = 512,
    nc: int = 20,
    batch_size: int = 16,
    workers: int = 8,
    max_samples: int = 0,
    device: str = "cuda",
) -> Path:
    ref = np.load(ref_npz_path, allow_pickle=True)
    image_ids = [str(x) for x in ref["image_ids"]]
    splits = [str(x) for x in ref["splits"]]
    if max_samples > 0:
        image_ids = image_ids[:max_samples]
        splits = splits[:max_samples]
    n_total = len(image_ids)

    items = []
    for sp, iid in zip(splits, image_ids):
        p = data_dir / sp / "images" / f"{iid}.jpg"
        if not p.is_file():
            matches = list((data_dir / sp / "images").glob(f"{iid}.*"))
            if not matches:
                raise FileNotFoundError(f"Missing image for {sp}/{iid} in {data_dir}")
            p = matches[0]
        items.append((sp, iid, p))

    def _prep(item: tuple[str, str, Path]) -> tuple[np.ndarray, np.ndarray]:
        rgb = load_rgb_image(item[2])
        sq_base = square_resize_numpy(rgb, resolution=resolution)
        sq_hi = square_resize_numpy(rgb, resolution=hi_resolution)
        return sq_base, sq_hi

    mean_t = torch.tensor(IMAGENET_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(IMAGENET_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    rng_gen = torch.Generator(device=device)
    rng_gen.manual_seed(2026)

    shift_px = 8  # Exact half-patch shift for DINOv2 16x16 patches
    rows: list[dict[str, float]] = []
    t0 = time.perf_counter()

    executor = ThreadPoolExecutor(max_workers=workers)
    try:
        with torch.no_grad():
            for start in range(0, n_total, batch_size):
                batch_items = items[start : start + batch_size]
                prepped = list(executor.map(_prep, batch_items))
                cur_bs = len(prepped)

                imgs_base_np = np.stack([p[0] for p in prepped], axis=0)  # [B, 384, 384, 3]
                imgs_hi_np = np.stack([p[1] for p in prepped], axis=0)    # [B, 512, 512, 3]

                x_base_01 = (
                    torch.from_numpy(imgs_base_np)
                    .permute(0, 3, 1, 2)
                    .to(device=device, dtype=torch.float32)
                    / 255.0
                )
                x_hi_01 = (
                    torch.from_numpy(imgs_hi_np)
                    .permute(0, 3, 1, 2)
                    .to(device=device, dtype=torch.float32)
                    / 255.0
                )

                # View 0: Base 384
                x_v0 = (x_base_01 - mean_t) / std_t
                # View 1: Horizontal Flip 384
                x_v1 = torch.flip(x_v0, dims=[3])
                # View 2: High-Resolution 512 Upscale
                x_v2 = (x_hi_01 - mean_t) / std_t
                # View 3: LAAL Gaussian Noise (sigma=0.055) + Photometric Contrast/Gamma
                noise = torch.randn(x_base_01.shape, generator=rng_gen, device=device, dtype=torch.float32) * 0.055
                x_laal_01 = torch.clamp(torch.pow(torch.clamp(x_base_01, 1e-4, 1.0), 1.18) * 0.88 + 0.04 + noise, 0.0, 1.0)
                x_v3 = (x_laal_01 - mean_t) / std_t
                # View 4: ViT Half-Patch Shift (+8px, +8px reflect-pad crop)
                x_pad = F.pad(x_base_01, (shift_px, 0, shift_px, 0), mode="reflect")
                x_shift_01 = x_pad[:, :, :resolution, :resolution]
                x_v4 = (x_shift_01 - mean_t) / std_t

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out_v0 = mdl(x_v0)
                    out_v1 = mdl(x_v1)
                    out_v2 = mdl(x_v2)
                    out_v3 = mdl(x_v3)
                    out_v4 = mdl(x_v4)

                v0_xy, v0_cx, v0_p, v0_l = unpack_rfdetr_outputs_batch(out_v0, nc=nc, imgsz=resolution)
                v1_xy, v1_cx, v1_p, v1_l = unpack_rfdetr_outputs_batch(out_v1, nc=nc, imgsz=resolution)
                v2_xy, v2_cx, v2_p, v2_l = unpack_rfdetr_outputs_batch(out_v2, nc=nc, imgsz=resolution)  # scaled to [0, resolution]
                v3_xy, v3_cx, v3_p, v3_l = unpack_rfdetr_outputs_batch(out_v3, nc=nc, imgsz=resolution)
                v4_xy, v4_cx, v4_p, v4_l = unpack_rfdetr_outputs_batch(out_v4, nc=nc, imgsz=resolution)

                # Un-flip View 1 boxes
                v1_fin_cx = v1_cx[-1].copy()
                v1_fin_cx[..., 0] = 1.0 - v1_fin_cx[..., 0]
                v1_fin_xy = v1_xy[-1].copy()
                old_x1 = v1_fin_xy[..., 0].copy()
                v1_fin_xy[..., 0] = resolution - v1_fin_xy[..., 2]
                v1_fin_xy[..., 2] = resolution - old_x1

                # Un-shift View 4 boxes by (-shift_px, -shift_px)
                shift_norm = float(shift_px) / float(resolution)
                v4_fin_cx = v4_cx[-1].copy()
                v4_fin_cx[..., 0] = np.clip(v4_fin_cx[..., 0] - shift_norm, 0.0, 1.0)
                v4_fin_cx[..., 1] = np.clip(v4_fin_cx[..., 1] - shift_norm, 0.0, 1.0)
                v4_fin_xy = v4_xy[-1].copy()
                v4_fin_xy[..., 0] = np.clip(v4_fin_xy[..., 0] - shift_px, 0.0, float(resolution))
                v4_fin_xy[..., 2] = np.clip(v4_fin_xy[..., 2] - shift_px, 0.0, float(resolution))
                v4_fin_xy[..., 1] = np.clip(v4_fin_xy[..., 1] - shift_px, 0.0, float(resolution))
                v4_fin_xy[..., 3] = np.clip(v4_fin_xy[..., 3] - shift_px, 0.0, float(resolution))

                for bi in range(cur_bs):
                    b0_xy, b0_cx, p0 = v0_xy[-1][bi], v0_cx[-1][bi], v0_p[-1][bi]
                    b2_xy, b2_cx, p2 = v2_xy[-1][bi], v2_cx[-1][bi], v2_p[-1][bi]
                    b3_xy, b3_cx, p3 = v3_xy[-1][bi], v3_cx[-1][bi], v3_p[-1][bi]

                    # Match Base vs Flip (V1), High-Res 512 (V2), LAAL Noise (V3), Half-Patch Shift (V4)
                    m_flip = _match_views_full(b0_xy, b0_cx, p0, v1_fin_xy[bi], v1_fin_cx[bi], v1_p[-1][bi], resolution)
                    m_hi = _match_views_full(b0_xy, b0_cx, p0, b2_xy, b2_cx, p2, resolution)
                    m_noise = _match_views_full(b0_xy, b0_cx, p0, b3_xy, b3_cx, p3, resolution)
                    m_shift = _match_views_full(b0_xy, b0_cx, p0, v4_fin_xy[bi], v4_fin_cx[bi], v4_p[-1][bi], resolution)

                    # Encoder-stage High-Res disagreement
                    if len(v0_xy) >= 2 and len(v2_xy) >= 2:
                        m_hi_enc = _match_views_full(
                            v0_xy[0][bi], v0_cx[0][bi], v0_p[0][bi],
                            v2_xy[0][bi], v2_cx[0][bi], v2_p[0][bi],
                            resolution,
                        )
                        hi_enc_hung = m_hi_enc["hung_mean"]
                    else:
                        hi_enc_hung = m_hi["hung_mean"]

                    # Counts & soft object counts across 5 views
                    s0 = p0.max(axis=-1)
                    s1 = v1_p[-1][bi].max(axis=-1)
                    s2 = p2.max(axis=-1)
                    s3 = p3.max(axis=-1)
                    s4 = v4_p[-1][bi].max(axis=-1)

                    cnts = np.array([
                        float(np.sum(s0 >= 0.25)),
                        float(np.sum(s1 >= 0.25)),
                        float(np.sum(s2 >= 0.25)),
                        float(np.sum(s3 >= 0.25)),
                        float(np.sum(s4 >= 0.25)),
                    ], dtype=np.float32)
                    mv_count_cv = float(np.std(cnts) / (np.mean(cnts) + 0.5))

                    # 5-View Consensus Box Std & BALD Mutual Information per base object
                    o_idx = m_hi["o_idx"]
                    if len(o_idx) > 0:
                        w_o = np.maximum(s0[o_idx], 1e-3)
                        coord_stds = np.zeros(len(o_idx), dtype=np.float32)
                        bald_mis = np.zeros(len(o_idx), dtype=np.float32)
                        giou_errs = np.stack(
                            [
                                m_flip["matched_giou_err"],
                                m_hi["matched_giou_err"],
                                m_noise["matched_giou_err"],
                                m_shift["matched_giou_err"],
                            ],
                            axis=0,
                        )  # [4, n_o]
                        mv_giou_mean_cw = weighted_mean(giou_errs.mean(axis=0), w_o)

                        for oi in range(len(o_idx)):
                            box_list = [b0_cx[o_idx[oi]]]
                            prob_list = [p0[o_idx[oi]]]
                            for mv_res in (m_flip, m_hi, m_noise, m_shift):
                                if oi < len(mv_res["matched_mask"]) and mv_res["matched_mask"][oi]:
                                    box_list.append(mv_res["matched_pert_boxes_cx"][oi])
                                    prob_list.append(mv_res["matched_pert_probs"][oi])
                            if len(box_list) >= 2:
                                barr = np.stack(box_list, axis=0)
                                coord_stds[oi] = float(np.mean(np.std(barr, axis=0)))
                                parr = np.stack(prob_list, axis=0)
                                p_bar = np.mean(parr, axis=0)
                                # Binary BALD mutual information summed over classes: H(E[p]) - E[H(p)]
                                mi = float(np.sum(_binary_entropy(p_bar) - np.mean(_binary_entropy(parr), axis=0)))
                                bald_mis[oi] = max(0.0, mi)
                            else:
                                coord_stds[oi] = 0.25
                                bald_mis[oi] = 0.5
                        mv_box_std_cw = weighted_mean(coord_stds, w_o)
                        mv_bald_cw = weighted_mean(bald_mis, w_o)
                    else:
                        mv_box_std_cw = 0.0
                        mv_bald_cw = 0.0
                        mv_giou_mean_cw = 0.0

                    # Family C: Visual clutter & box-edge alignment + DETR query features
                    vis_feats = _compute_visual_clutter_and_box_alignment(imgs_base_np[bi], b0_xy, s0, resolution)
                    detr_feats = _compute_detr_query_and_geometry_feats(
                        [sb[bi] for sb in v0_xy],
                        [sb[bi] for sb in v0_cx],
                        [sp[bi] for sp in v0_p],
                        [sl[bi] for sl in v0_l],
                    )

                    # Per-view confidence, free-energy & expected IABCE (zero extra GPU cost!)
                    p0_fg, fe0_cw, iabce0 = _view_fg_prob_and_energy(p0, v0_l[-1][bi])
                    p1_fg, fe1_cw, iabce1 = _view_fg_prob_and_energy(v1_p[-1][bi], v1_l[-1][bi])
                    p2_fg, fe2_cw, iabce2 = _view_fg_prob_and_energy(p2, v2_l[-1][bi])
                    p3_fg, fe3_cw, iabce3 = _view_fg_prob_and_energy(p3, v3_l[-1][bi])
                    p4_fg, fe4_cw, iabce4 = _view_fg_prob_and_energy(v4_p[-1][bi], v4_l[-1][bi])
                    mv_fe_arr = np.array([fe0_cw, fe1_cw, fe2_cw, fe3_cw, fe4_cw], dtype=np.float32)
                    mv_fg_arr = np.array([p0_fg, p1_fg, p2_fg, p3_fg, p4_fg], dtype=np.float32)
                    mv_iabce_arr = np.array([iabce0, iabce1, iabce2, iabce3, iabce4], dtype=np.float32)

                    row = {
                        # Family A: High-Res 512px Upscale TTA (15)
                        "lit_hi_unmatched_prob_sum": m_hi["unmatched_pert_sum"],
                        "lit_hi_unmatched_prob_max": m_hi["unmatched_pert_max"],
                        "lit_hi_unmatched_small_prob_sum": m_hi["unmatched_pert_small_sum"],
                        "lit_hi_det_count_gain": float(np.sum(s2 >= 0.25) - np.sum(s0 >= 0.25)),
                        "lit_hi_soft_obj_gain": float(np.sum(s2[s2 >= 0.05]) - np.sum(s0[s0 >= 0.05])),
                        "lit_hi_hungarian_cost_mean": m_hi["hung_mean"],
                        "lit_hi_hungarian_cost_max": m_hi["hung_max"],
                        "lit_hi_giou_instab_cw": m_hi["giou_cw"],
                        "lit_hi_box_l1_cw": m_hi["l1_cw"],
                        "lit_hi_cls_jsd_cw": m_hi["jsd_cw"],
                        "lit_hi_enc_hungarian_cost": hi_enc_hung,
                        "lit_hi_expected_iabce": iabce2,
                        "lit_hi_fg_prob_mean": p2_fg,
                        "lit_hi_free_energy_cw": fe2_cw,
                        "lit_hi_minus_base_fg_prob": float(p2_fg - p0_fg),
                        # Family B: LAAL Noise/Photo + ViT Half-Patch Shift + 5-View Consensus (24)
                        "lit_noise_hungarian_cost_mean": m_noise["hung_mean"],
                        "lit_noise_hungarian_cost_max": m_noise["hung_max"],
                        "lit_noise_giou_instab_cw": m_noise["giou_cw"],
                        "lit_noise_box_l1_cw": m_noise["l1_cw"],
                        "lit_noise_unmatched_prob_sum": m_noise["unmatched_both_sum"],
                        "lit_noise_cls_jsd_cw": m_noise["jsd_cw"],
                        "lit_noise_fg_prob_mean": p3_fg,
                        "lit_noise_free_energy_cw": fe3_cw,
                        "lit_noise_expected_iabce": iabce3,
                        "lit_noise_conf_drop": float(p0_fg - p3_fg),
                        "lit_shift_hungarian_cost_mean": m_shift["hung_mean"],
                        "lit_shift_giou_instab_cw": m_shift["giou_cw"],
                        "lit_shift_box_l1_cw": m_shift["l1_cw"],
                        "lit_shift_unmatched_prob_sum": m_shift["unmatched_both_sum"],
                        "lit_shift_fg_prob_mean": p4_fg,
                        "lit_shift_expected_iabce": iabce4,
                        "lit_mv_box_coord_std_cw": mv_box_std_cw,
                        "lit_mv_box_iou_instab_cw": mv_giou_mean_cw,
                        "lit_mv_prob_bald_mi_cw": mv_bald_cw,
                        "lit_mv_count_cv": mv_count_cv,
                        "lit_mv_total_unmatched_mass": float(
                            m_flip["unmatched_both_sum"]
                            + m_hi["unmatched_both_sum"]
                            + m_noise["unmatched_both_sum"]
                            + m_shift["unmatched_both_sum"]
                        ),
                        "lit_mv_free_energy_mean": float(np.mean(mv_fe_arr)),
                        "lit_mv_free_energy_std": float(np.std(mv_fe_arr)),
                        "lit_mv_fg_prob_min": float(np.min(mv_fg_arr)),
                        "lit_mv_expected_iabce_mean": float(np.mean(mv_iabce_arr)),
                    }
                    row.update(vis_feats)
                    row.update(detr_feats)
                    rows.append(row)

                done = min(start + cur_bs, n_total)
                if done == n_total or done % 512 < batch_size:
                    dt = time.perf_counter() - t0
                    print(f"  [{ref_npz_path.stem}] {done:5d}/{n_total} ({done / max(dt, 1e-3):.1f} img/s)", flush=True)
    finally:
        executor.shutdown(wait=True)

    feat_names = list(rows[0].keys())
    X_extra = np.array([[r[k] for k in feat_names] for r in rows], dtype=np.float32)
    X_extra = np.nan_to_num(X_extra, nan=0.0, posinf=0.0, neginf=0.0)

    out_npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz_path,
        X_extra=X_extra,
        feature_names=np.asarray(feat_names),
        image_ids=np.asarray(image_ids),
        splits=np.asarray(splits),
    )
    print(f"[saved] {out_npz_path} -> shape={X_extra.shape} ({len(feat_names)} features) in {time.perf_counter() - t0:.1f}s", flush=True)
    return out_npz_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract literature-backed multi-view TTA + clutter + DETR features.")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", default=["trainval", "pool", "test_eval"])
    parser.add_argument("--resolution", type=int, default=384)
    parser.add_argument("--hi-resolution", type=int, default=512)
    parser.add_argument("--nc", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-samples", type=int, default=0)
    args = parser.parse_args()

    from rfdetr import RFDETRNano

    wrapper = RFDETRNano(pretrain_weights=str(args.weights), resolution=args.resolution, num_classes=args.nc)
    mdl = wrapper.model.model.eval().cuda()

    for sp in args.splits:
        ref_p = args.data_dir / f"al_features_rf_detr_{sp}.npz"
        out_p = args.data_dir / f"lit_extra_features_{sp}.npz"
        extract_for_npz(
            mdl=mdl,
            ref_npz_path=ref_p,
            data_dir=args.data_dir,
            out_npz_path=out_p,
            resolution=args.resolution,
            hi_resolution=args.hi_resolution,
            nc=args.nc,
            batch_size=args.batch_size,
            workers=args.workers,
            max_samples=args.max_samples,
        )


if __name__ == "__main__":
    main()

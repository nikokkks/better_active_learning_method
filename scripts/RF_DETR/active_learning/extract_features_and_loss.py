#!/usr/bin/env python3
"""Extract SOTA Active Learning features and exact per-image RF-DETR losses to a .npz file.

Extracts 7 strictly label-free feature families from a trained RF-DETR model
(e.g. RFDETRNano/Small `best.pth` or `checkpoint_best_total.pth`) on `train` + `val`
(or unlabeled `test`), along with exact per-image RF-DETR Hungarian-matched losses
(`total`, `box` [L1], `cls` [IA-BCE/Focal], `giou` [GIoU]) via `SetCriterion`.

Feature families extracted per image:
  1. Multi-scale DINOv2 Encoder & Projector Neck maps (P3/P4/P5): GAP+GMP embeddings + scalar stats
  2. Classification IA-BCE / Sigmoid uncertainty (pre-filter gray zone & post-filter entropy/margin/LC)
  3. Native RF-DETR inter-layer localization refinement uncertainty (enc/aux -> final IoU drift,
     4-edge variance, unconverged last-step shift, edge asymmetry, inter-layer cls JS drift)
  4. TTA Horizontal-Flip epistemic consistency (IoU instability, JS divergence, unmatched rate, emb drift)
  5. Query overlap competition, spatial crowding, scale distribution & class diversity
  6. Latent-space novelty (1-NN / 5-NN cosine distance to train pool, LOO for train) & BADGE proxy
  7. Intrinsic image complexity (aspect ratio, brightness, contrast, Laplacian sharpness, gradient)

Usage:
    # Extract train + val features & ground-truth losses for training the loss predictor
    python scripts/RF_DETR/active_learning/extract_features_and_loss.py \
        --weights runs/rf_detr/training/rf_detr/weights/best.pth \
        --data-dir data \
        --splits train val \
        --out data/al_features_rf_detr_trainval.npz

    # Extract unlabeled pool (test) features using train embeddings as novelty reference
    python scripts/RF_DETR/active_learning/extract_features_and_loss.py \
        --weights runs/rf_detr/training/rf_detr/weights/best.pth \
        --data-dir data \
        --splits test \
        --no-labels \
        --ref-npz data/al_features_rf_detr_trainval.npz \
        --out data/al_features_rf_detr_test.npz
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

try:
    from scripts.RF_DETR.active_learning.metrics_logger import (
        DEFAULT_METRICS_CSV,
        append_per_class_rows,
        append_performance_row,
        count_dataset_splits,
        get_al_round,
        spearmanr_numpy,
    )
except ImportError:
    from metrics_logger import (
        DEFAULT_METRICS_CSV,
        append_per_class_rows,
        append_performance_row,
        count_dataset_splits,
        get_al_round,
        spearmanr_numpy,
    )

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
EPS = 1e-7
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# ---------------------------------------------------------------------------
# Pure-NumPy image & geometry helpers
# ---------------------------------------------------------------------------


def square_resize_numpy(img_rgb: np.ndarray, resolution: int) -> np.ndarray:
    """Resize RGB uint8 image directly to (resolution, resolution), matching RF-DETR val/test."""
    if img_rgb.shape[0] == resolution and img_rgb.shape[1] == resolution:
        return img_rgb
    try:
        import cv2

        return cv2.resize(img_rgb, (resolution, resolution), interpolation=cv2.INTER_LINEAR)
    except ImportError:
        from PIL import Image

        return np.asarray(
            Image.fromarray(img_rgb).resize((resolution, resolution), Image.BILINEAR),
            dtype=np.uint8,
        )


def cxcywh_norm_to_xyxy_px(boxes_cxcywh: np.ndarray, imgsz: int) -> np.ndarray:
    """Convert normalized [..., 4] (cx, cy, w, h) in [0, 1] to pixel xyxy in [0, imgsz]."""
    xc = boxes_cxcywh[..., 0] * imgsz
    yc = boxes_cxcywh[..., 1] * imgsz
    bw = boxes_cxcywh[..., 2] * imgsz
    bh = boxes_cxcywh[..., 3] * imgsz
    x1 = np.clip(xc - bw / 2.0, 0.0, float(imgsz))
    y1 = np.clip(yc - bh / 2.0, 0.0, float(imgsz))
    x2 = np.clip(xc + bw / 2.0, 0.0, float(imgsz))
    y2 = np.clip(yc + bh / 2.0, 0.0, float(imgsz))
    return np.stack([x1, y1, x2, y2], axis=-1).astype(np.float32)


def compute_image_complexity(img_rgb: np.ndarray) -> dict[str, float]:
    """Family 7: Intrinsic image statistics (aspect ratio, brightness, contrast, sharpness, edges)."""
    h0, w0 = img_rgb.shape[:2]
    gray = (
        0.299 * img_rgb[..., 0].astype(np.float32)
        + 0.587 * img_rgb[..., 1].astype(np.float32)
        + 0.114 * img_rgb[..., 2].astype(np.float32)
    ) / 255.0

    if h0 >= 3 and w0 >= 3:
        lap = (
            -4.0 * gray[1:-1, 1:-1]
            + gray[:-2, 1:-1]
            + gray[2:, 1:-1]
            + gray[1:-1, :-2]
            + gray[1:-1, 2:]
        )
        lap_var = float(np.var(lap))
        gx = gray[1:-1, 2:] - gray[1:-1, :-2]
        gy = gray[2:, 1:-1] - gray[:-2, 1:-1]
        grad_mag = float(np.mean(np.sqrt(gx * gx + gy * gy + EPS)))
    else:
        lap_var = 0.0
        grad_mag = 0.0

    return {
        "img_aspect_ratio": float(w0 / max(h0, 1)),
        "img_brightness_mean": float(np.mean(gray)),
        "img_contrast_std": float(np.std(gray)),
        "img_laplacian_var": lap_var,
        "img_grad_mag_mean": grad_mag,
    }


def pairwise_iou_numpy(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute [Na, Nb] IoU matrix between xyxy boxes."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)

    x1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    y1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    x2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    y2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])

    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = np.maximum(0.0, boxes_a[:, 2] - boxes_a[:, 0]) * np.maximum(
        0.0, boxes_a[:, 3] - boxes_a[:, 1]
    )
    area_b = np.maximum(0.0, boxes_b[:, 2] - boxes_b[:, 0]) * np.maximum(
        0.0, boxes_b[:, 3] - boxes_b[:, 1]
    )
    union = area_a[:, None] + area_b[None, :] - inter
    return (inter / np.maximum(union, EPS)).astype(np.float32)


def paired_iou_numpy(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute element-wise [N] IoU between two aligned arrays of xyxy boxes."""
    x1 = np.maximum(boxes_a[:, 0], boxes_b[:, 0])
    y1 = np.maximum(boxes_a[:, 1], boxes_b[:, 1])
    x2 = np.minimum(boxes_a[:, 2], boxes_b[:, 2])
    y2 = np.minimum(boxes_a[:, 3], boxes_b[:, 3])

    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = np.maximum(0.0, boxes_a[:, 2] - boxes_a[:, 0]) * np.maximum(
        0.0, boxes_a[:, 3] - boxes_a[:, 1]
    )
    area_b = np.maximum(0.0, boxes_b[:, 2] - boxes_b[:, 0]) * np.maximum(
        0.0, boxes_b[:, 3] - boxes_b[:, 1]
    )
    union = area_a + area_b - inter
    return (inter / np.maximum(union, EPS)).astype(np.float32)


def nms_numpy(boxes_xyxy: np.ndarray, scores: np.ndarray, iou_thresh: float = 0.55) -> np.ndarray:
    """Class-agnostic greedy NMS returning kept indices (used to cluster competing DETR queries)."""
    if len(scores) == 0:
        return np.zeros((0,), dtype=np.int64)
    order = np.argsort(-scores)
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        ious = pairwise_iou_numpy(boxes_xyxy[i : i + 1], boxes_xyxy[order[1:]])[0]
        order = order[1:][ious <= iou_thresh]
    return np.array(keep, dtype=np.int64)


def js_divergence_probs(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Row-wise Jensen-Shannon divergence on normalized class distributions."""
    p_norm = p / np.maximum(p.sum(axis=-1, keepdims=True), EPS)
    q_norm = q / np.maximum(q.sum(axis=-1, keepdims=True), EPS)
    m = 0.5 * (p_norm + q_norm)
    kl_pm = np.sum(p_norm * np.log(np.clip(p_norm, EPS, 1.0) / np.clip(m, EPS, 1.0)), axis=-1)
    kl_qm = np.sum(q_norm * np.log(np.clip(q_norm, EPS, 1.0) / np.clip(m, EPS, 1.0)), axis=-1)
    return 0.5 * (kl_pm + kl_qm)


def agg_stats(values: np.ndarray, prefix: str, include_sum: bool = False) -> dict[str, float]:
    """Compute robust summary statistics over a 1D per-box uncertainty vector."""
    if values.size == 0:
        out = {
            f"{prefix}_mean": 0.0,
            f"{prefix}_max": 0.0,
            f"{prefix}_std": 0.0,
            f"{prefix}_q75": 0.0,
            f"{prefix}_top3_mean": 0.0,
        }
        if include_sum:
            out[f"{prefix}_sum"] = 0.0
        return out

    top3 = np.sort(values)[-min(3, values.size) :]
    out = {
        f"{prefix}_mean": float(np.mean(values)),
        f"{prefix}_max": float(np.max(values)),
        f"{prefix}_std": float(np.std(values)),
        f"{prefix}_q75": float(np.percentile(values, 75)),
        f"{prefix}_top3_mean": float(np.mean(top3)),
    }
    if include_sum:
        out[f"{prefix}_sum"] = float(np.sum(values))
    return out


def compute_layer_refinement_stats(
    stage_boxes_xyxy: list[np.ndarray],
    stage_probs: list[np.ndarray],
    imgsz: int,
) -> dict[str, np.ndarray]:
    """Compute native RF-DETR per-query localization & epistemic uncertainty across decoder layers.

    Args:
        stage_boxes_xyxy: list of S arrays [Q, 4] ordered [enc?, aux_0, ..., final]
        stage_probs:      list of S arrays [Q, nc] ordered [enc?, aux_0, ..., final]
        imgsz:            square input resolution in pixels
    """
    final_boxes = stage_boxes_xyxy[-1]
    final_probs = stage_probs[-1]
    q_count = len(final_boxes)

    if len(stage_boxes_xyxy) < 2 or q_count == 0:
        zeros = np.zeros((q_count,), dtype=np.float32)
        return {
            "iou_unc": zeros,
            "coord_var": zeros,
            "last_step_unc": zeros,
            "edge_asym": zeros,
            "cls_js_drift": zeros,
        }

    # Stack normalized xyxy coordinates across all refinement stages: [S, Q, 4]
    norm_stages = np.stack([b / float(max(imgsz, 1)) for b in stage_boxes_xyxy], axis=0)
    edge_var = np.var(norm_stages, axis=0)  # [Q, 4]
    edge_std = np.sqrt(np.maximum(edge_var, 0.0))  # [Q, 4]

    # Per-stage IoU disagreement vs final box
    iou_drifts = [
        1.0 - paired_iou_numpy(prev_b, final_boxes) for prev_b in stage_boxes_xyxy[:-1]
    ]
    iou_unc = np.mean(np.stack(iou_drifts, axis=0), axis=0).astype(np.float32)
    last_step_unc = iou_drifts[-1].astype(np.float32)

    # Inter-layer classification distribution drift (JS divergence vs final logits)
    cls_drifts = [
        js_divergence_probs(prev_p, final_probs) for prev_p in stage_probs[:-1]
    ]
    cls_js_drift = np.mean(np.stack(cls_drifts, axis=0), axis=0).astype(np.float32)

    return {
        "iou_unc": iou_unc,
        "coord_var": (np.mean(edge_var, axis=-1) * 100.0).astype(np.float32),
        "last_step_unc": last_step_unc,
        "edge_asym": (np.max(edge_std, axis=-1) - np.min(edge_std, axis=-1)).astype(np.float32),
        "cls_js_drift": cls_js_drift,
    }


def extract_prediction_features(
    boxes_xyxy: np.ndarray,
    probs: np.ndarray,
    logits: np.ndarray,
    layer_stats: dict[str, np.ndarray],
    imgsz: int,
    conf_cand: float = 0.05,
    nms_iou: float = 0.55,
) -> tuple[dict[str, float], np.ndarray, dict[str, np.ndarray]]:
    """Compute Families 2, 3, and 5 from RF-DETR query predictions.

    Returns:
        features:        scalar tabular feature dict
        class_max_conf:  [nc] max predicted confidence per class
        post_nms_bundle: dict of filtered boxes/probs for TTA consistency matching
    """
    nc = probs.shape[1]
    max_probs = probs.max(axis=1)
    class_max_conf = probs.max(axis=0).astype(np.float32)

    features: dict[str, float] = {}

    # --- Pre-filter dense query signals (proxy for false negatives & background confusion) ---
    gray_mask = (max_probs >= 0.05) & (max_probs <= 0.35)
    features["prenms_gray_zone_count"] = float(np.sum(gray_mask))
    features["prenms_gray_zone_frac"] = float(np.mean(gray_mask))
    features["prenms_max_prob"] = float(np.max(max_probs)) if max_probs.size else 0.0
    features["prenms_max_logit"] = float(np.max(logits)) if logits.size else 0.0

    top10_idx = np.argsort(-max_probs)[: min(10, len(max_probs))]
    top20_idx = np.argsort(-max_probs)[: min(20, len(max_probs))]
    p10 = np.clip(probs[top10_idx], EPS, 1.0 - EPS)
    bce_ent_top10 = -np.sum(p10 * np.log(p10) + (1.0 - p10) * np.log(1.0 - p10), axis=1)
    p10_sorted = np.sort(probs[top10_idx], axis=1)
    margin10 = 1.0 - (p10_sorted[:, -1] - (p10_sorted[:, -2] if nc >= 2 else 0.0))
    features["prenms_top10_bce_entropy_mean"] = float(np.mean(bce_ent_top10))
    features["prenms_top10_margin_unc_mean"] = float(np.mean(margin10))
    features["prenms_top20_logit_abs_mean"] = float(np.mean(np.abs(logits[top20_idx])))
    features["prenms_top10_loc_iou_unc_mean"] = (
        float(np.mean(layer_stats["iou_unc"][top10_idx])) if top10_idx.size else 0.0
    )
    features["prenms_top10_loc_var_mean"] = (
        float(np.mean(layer_stats["coord_var"][top10_idx])) if top10_idx.size else 0.0
    )

    # --- Candidate filtering & duplicate-query clustering ---
    cand_idx = np.where(max_probs >= conf_cand)[0]
    if cand_idx.size > 300:
        sub_order = np.argsort(-max_probs[cand_idx])[:300]
        cand_idx = cand_idx[sub_order]

    cand_boxes = boxes_xyxy[cand_idx]
    cand_scores = max_probs[cand_idx]
    keep_local = nms_numpy(cand_boxes, cand_scores, iou_thresh=nms_iou)
    kept_idx = cand_idx[keep_local]

    kept_boxes = boxes_xyxy[kept_idx]
    kept_probs = probs[kept_idx]
    kept_logits = logits[kept_idx]
    kept_scores = max_probs[kept_idx]
    kept_cls = np.argmax(kept_probs, axis=1) if len(kept_idx) else np.zeros((0,), dtype=np.int64)

    # --- Family 2: Post-filter Classification IA-BCE Uncertainty ---
    if len(kept_idx) > 0:
        kp_clip = np.clip(kept_probs, EPS, 1.0 - EPS)
        bce_ent = -np.sum(
            kp_clip * np.log(kp_clip) + (1.0 - kp_clip) * np.log(1.0 - kp_clip), axis=1
        )
        p_norm = kept_probs / np.maximum(np.sum(kept_probs, axis=1, keepdims=True), EPS)
        shannon_ent = -np.sum(p_norm * np.log(np.clip(p_norm, EPS, 1.0)), axis=1)
        least_conf = 1.0 - kept_scores
        kp_sorted = np.sort(kept_probs, axis=1)
        margin_unc = 1.0 - (kp_sorted[:, -1] - (kp_sorted[:, -2] if nc >= 2 else 0.0))
        kl_sorted = np.sort(kept_logits, axis=1)
        logit_margin = kl_sorted[:, -1] - (kl_sorted[:, -2] if nc >= 2 else 0.0)
    else:
        bce_ent = np.zeros((0,), dtype=np.float32)
        shannon_ent = np.zeros((0,), dtype=np.float32)
        least_conf = np.zeros((0,), dtype=np.float32)
        margin_unc = np.zeros((0,), dtype=np.float32)
        logit_margin = np.zeros((0,), dtype=np.float32)

    features.update(agg_stats(bce_ent, "cls_bce_ent", include_sum=True))
    features.update(agg_stats(shannon_ent, "cls_shannon_ent", include_sum=True))
    features.update(agg_stats(least_conf, "cls_least_conf", include_sum=False))
    features.update(agg_stats(margin_unc, "cls_margin_unc", include_sum=False))
    features["cls_logit_margin_mean"] = float(np.mean(logit_margin)) if logit_margin.size else 0.0
    features["cls_logit_margin_min"] = float(np.min(logit_margin)) if logit_margin.size else 0.0

    # --- Family 3: Native RF-DETR Inter-Layer Localization Refinement Uncertainty ---
    if len(kept_idx) > 0:
        loc_iou_unc = layer_stats["iou_unc"][kept_idx]
        loc_var = layer_stats["coord_var"][kept_idx]
        loc_last = layer_stats["last_step_unc"][kept_idx]
        loc_asym = layer_stats["edge_asym"][kept_idx]
        loc_cls_js = layer_stats["cls_js_drift"][kept_idx]
        joint_lc_loc = least_conf * loc_iou_unc
        joint_bce_loc = bce_ent * np.sqrt(np.maximum(loc_var, 0.0))
    else:
        loc_iou_unc = np.zeros((0,), dtype=np.float32)
        loc_var = np.zeros((0,), dtype=np.float32)
        loc_last = np.zeros((0,), dtype=np.float32)
        loc_asym = np.zeros((0,), dtype=np.float32)
        loc_cls_js = np.zeros((0,), dtype=np.float32)
        joint_lc_loc = np.zeros((0,), dtype=np.float32)
        joint_bce_loc = np.zeros((0,), dtype=np.float32)

    features.update(agg_stats(loc_iou_unc, "loc_iou_unc", include_sum=False))
    features.update(agg_stats(loc_var, "loc_var", include_sum=False))
    features["loc_last_step_unc_mean"] = float(np.mean(loc_last)) if loc_last.size else 0.0
    features["loc_last_step_unc_max"] = float(np.max(loc_last)) if loc_last.size else 0.0
    features["loc_edge_asym_mean"] = float(np.mean(loc_asym)) if loc_asym.size else 0.0
    features["loc_edge_asym_max"] = float(np.max(loc_asym)) if loc_asym.size else 0.0
    features["loc_cls_js_drift_mean"] = float(np.mean(loc_cls_js)) if loc_cls_js.size else 0.0
    features["loc_cls_js_drift_max"] = float(np.max(loc_cls_js)) if loc_cls_js.size else 0.0
    features["joint_lc_x_loc_unc_mean"] = float(np.mean(joint_lc_loc)) if joint_lc_loc.size else 0.0
    features["joint_lc_x_loc_unc_max"] = float(np.max(joint_lc_loc)) if joint_lc_loc.size else 0.0
    features["joint_bce_x_loc_std_mean"] = (
        float(np.mean(joint_bce_loc)) if joint_bce_loc.size else 0.0
    )
    features["joint_bce_x_loc_std_max"] = (
        float(np.max(joint_bce_loc)) if joint_bce_loc.size else 0.0
    )

    # --- Family 5: Multi-threshold counts, query competition, geometry & class diversity ---
    n_005 = int(np.sum(kept_scores >= 0.05))
    n_010 = int(np.sum(kept_scores >= 0.10))
    n_025 = int(np.sum(kept_scores >= 0.25))
    n_050 = int(np.sum(kept_scores >= 0.50))
    n_ambig = int(np.sum((kept_scores >= 0.05) & (kept_scores < 0.25)))

    features["n_det_005"] = float(n_005)
    features["n_det_010"] = float(n_010)
    features["n_det_025"] = float(n_025)
    features["n_det_050"] = float(n_050)
    features["ratio_ambig_to_conf"] = float(n_ambig / (n_050 + 1.0))

    # Duplicate/competing query cluster statistics around kept boxes
    if len(kept_boxes) > 0 and len(cand_boxes) > 0:
        iou_kept_cand = pairwise_iou_numpy(kept_boxes, cand_boxes)
        cluster_sizes = []
        cluster_iou_stds = []
        cluster_score_stds = []
        for i in range(len(kept_boxes)):
            members = np.where(iou_kept_cand[i] >= 0.5)[0]
            cluster_sizes.append(float(len(members)))
            if len(members) > 1:
                cluster_iou_stds.append(float(np.std(iou_kept_cand[i, members])))
                cluster_score_stds.append(float(np.std(cand_scores[members])))
            else:
                cluster_iou_stds.append(0.0)
                cluster_score_stds.append(0.0)
        features["query_cluster_size_mean"] = float(np.mean(cluster_sizes))
        features["query_cluster_size_max"] = float(np.max(cluster_sizes))
        features["query_cluster_iou_std_mean"] = float(np.mean(cluster_iou_stds))
        features["query_cluster_score_std_mean"] = float(np.mean(cluster_score_stds))
    else:
        features["query_cluster_size_mean"] = 0.0
        features["query_cluster_size_max"] = 0.0
        features["query_cluster_iou_std_mean"] = 0.0
        features["query_cluster_score_std_mean"] = 0.0

    # Crowding (pairwise IoU among kept boxes)
    if len(kept_boxes) >= 2:
        pair_iou = pairwise_iou_numpy(kept_boxes, kept_boxes)
        upper = pair_iou[np.triu_indices(len(kept_boxes), k=1)]
        features["crowding_pair_iou_mean"] = float(np.mean(upper))
        features["crowding_pair_iou_max"] = float(np.max(upper))
    else:
        features["crowding_pair_iou_mean"] = 0.0
        features["crowding_pair_iou_max"] = 0.0

    # Geometry & object-scale distribution
    canvas_area = float(imgsz * imgsz)
    if len(kept_boxes) > 0:
        areas = (
            np.maximum(0.0, kept_boxes[:, 2] - kept_boxes[:, 0])
            * np.maximum(0.0, kept_boxes[:, 3] - kept_boxes[:, 1])
            / canvas_area
        )
        features["box_area_mean"] = float(np.mean(areas))
        features["box_area_min"] = float(np.min(areas))
        features["box_area_max"] = float(np.max(areas))
        features["box_area_std"] = float(np.std(areas))
        features["small_box_frac"] = float(np.mean(areas < 0.01))
        features["fg_coverage_sum"] = float(np.clip(np.sum(areas), 0.0, 5.0))
        features["frac_det_small"] = float(np.mean(areas < 0.02))
        features["frac_det_medium"] = float(np.mean((areas >= 0.02) & (areas < 0.15)))
        features["frac_det_large"] = float(np.mean(areas >= 0.15))

        _, cls_counts = np.unique(kept_cls, return_counts=True)
        cls_freq = cls_counts.astype(np.float32) / float(len(kept_cls))
        features["n_unique_classes"] = float(len(cls_counts))
        features["class_dist_entropy"] = float(-np.sum(cls_freq * np.log(np.clip(cls_freq, EPS, 1.0))))
    else:
        for k in (
            "box_area_mean",
            "box_area_min",
            "box_area_max",
            "box_area_std",
            "small_box_frac",
            "fg_coverage_sum",
            "frac_det_small",
            "frac_det_medium",
            "frac_det_large",
            "n_unique_classes",
            "class_dist_entropy",
        ):
            features[k] = 0.0

    post_nms_bundle = {
        "boxes_xyxy": kept_boxes,
        "probs": kept_probs,
        "scores": kept_scores,
    }
    return features, class_max_conf, post_nms_bundle


def compute_tta_consistency_features(
    orig_bundle: dict[str, np.ndarray],
    flip_bundle: dict[str, np.ndarray],
    emb_p4_orig: np.ndarray,
    emb_p4_flip: np.ndarray,
    emb_p5_orig: np.ndarray,
    emb_p5_flip: np.ndarray,
    imgsz: int,
    conf_thresh: float = 0.15,
    match_iou_thresh: float = 0.30,
) -> dict[str, float]:
    """Family 4: Horizontal-flip TTA epistemic consistency features."""
    orig_mask = orig_bundle["scores"] >= conf_thresh
    flip_mask = flip_bundle["scores"] >= conf_thresh

    b_orig = orig_bundle["boxes_xyxy"][orig_mask]
    p_orig = orig_bundle["probs"][orig_mask]
    b_flip = flip_bundle["boxes_xyxy"][flip_mask].copy()
    p_flip = flip_bundle["probs"][flip_mask]

    if len(b_flip) > 0:
        x1_old = b_flip[:, 0].copy()
        x2_old = b_flip[:, 2].copy()
        b_flip[:, 0] = float(imgsz) - x2_old
        b_flip[:, 2] = float(imgsz) - x1_old

    n_o = len(b_orig)
    n_f = len(b_flip)

    matched_ious: list[float] = []
    matched_o_idx: list[int] = []
    matched_f_idx: list[int] = []

    if n_o > 0 and n_f > 0:
        iou_mat = pairwise_iou_numpy(b_orig, b_flip)
        used_o: set[int] = set()
        used_f: set[int] = set()
        flat_order = np.argsort(-iou_mat.ravel())
        for flat_i in flat_order:
            i = int(flat_i // n_f)
            j = int(flat_i % n_f)
            val = float(iou_mat[i, j])
            if val < match_iou_thresh:
                break
            if i in used_o or j in used_f:
                continue
            used_o.add(i)
            used_f.add(j)
            matched_ious.append(val)
            matched_o_idx.append(i)
            matched_f_idx.append(j)

    n_matched = len(matched_ious)
    denom = n_o + n_f
    unmatched_rate = float((denom - 2 * n_matched) / denom) if denom > 0 else 0.0

    if n_matched > 0:
        iou_arr = np.array(matched_ious, dtype=np.float32)
        loc_instab_mean = float(np.mean(1.0 - iou_arr))
        loc_instab_max = float(np.max(1.0 - iou_arr))
        js_vals = js_divergence_probs(p_orig[matched_o_idx], p_flip[matched_f_idx])
        l1_vals = np.mean(np.abs(p_orig[matched_o_idx] - p_flip[matched_f_idx]), axis=1)
        cls_js_mean = float(np.mean(js_vals))
        cls_js_max = float(np.max(js_vals))
        cls_l1_mean = float(np.mean(l1_vals))
    else:
        loc_instab_mean = 1.0 if denom > 0 else 0.0
        loc_instab_max = 1.0 if denom > 0 else 0.0
        cls_js_mean = math.log(2.0) if denom > 0 else 0.0
        cls_js_max = math.log(2.0) if denom > 0 else 0.0
        cls_l1_mean = 0.0

    def _cos_dist(a: np.ndarray, b: np.ndarray) -> float:
        na = float(np.linalg.norm(a))
        nb = float(np.linalg.norm(b))
        if na < EPS or nb < EPS:
            return 0.0
        return float(1.0 - np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))

    return {
        "tta_loc_instability_mean": loc_instab_mean,
        "tta_loc_instability_max": loc_instab_max,
        "tta_cls_js_div_mean": cls_js_mean,
        "tta_cls_js_div_max": cls_js_max,
        "tta_cls_l1_mean": cls_l1_mean,
        "tta_unmatched_rate": unmatched_rate,
        "tta_det_count_diff": float(abs(n_o - n_f)),
        "tta_emb_p4_cos_dist": _cos_dist(emb_p4_orig, emb_p4_flip),
        "tta_emb_p5_cos_dist": _cos_dist(emb_p5_orig, emb_p5_flip),
    }


def compute_neck_features(
    neck_arrays: list[np.ndarray],
) -> tuple[dict[str, float], list[np.ndarray]]:
    """Family 1: Multi-scale DINOv2 + Projector Neck embeddings (GAP+GMP) & scalar energy stats."""
    features: dict[str, float] = {}
    embeddings: list[np.ndarray] = []
    scale_norms: list[float] = []

    for idx, feat in enumerate(neck_arrays):
        # feat shape: [C, H, W]
        tag = f"p{idx + 3}"
        gap = np.mean(feat, axis=(1, 2)).astype(np.float32)
        gmp = np.max(feat, axis=(1, 2)).astype(np.float32)
        emb = np.concatenate([gap, gmp], axis=0)
        embeddings.append(emb)

        spatial_l2 = np.linalg.norm(feat, axis=0)  # [H, W]
        ch_energy = np.mean(feat * feat, axis=(1, 2))
        ch_prob = ch_energy / np.maximum(np.sum(ch_energy), EPS)
        ch_ent = float(-np.sum(ch_prob * np.log(np.clip(ch_prob, EPS, 1.0))))
        mean_l2 = float(np.mean(spatial_l2))
        scale_norms.append(mean_l2)

        features[f"neck_{tag}_mean"] = float(np.mean(feat))
        features[f"neck_{tag}_std"] = float(np.std(feat))
        features[f"neck_{tag}_l2_mean"] = mean_l2
        features[f"neck_{tag}_l2_max"] = float(np.max(spatial_l2))
        features[f"neck_{tag}_ch_entropy"] = ch_ent

    denom = max(scale_norms[-1], EPS) if scale_norms else 1.0
    features["neck_p3_to_p5_norm_ratio"] = (
        float(scale_norms[0] / denom) if len(scale_norms) >= 3 else 0.0
    )
    features["neck_p4_to_p5_norm_ratio"] = (
        float(scale_norms[1] / denom) if len(scale_norms) >= 3 else 0.0
    )
    return features, embeddings


def compute_novelty_and_badge_features(
    emb_p4: np.ndarray,
    emb_p5: np.ndarray,
    splits: list[str],
    bce_ent_mean: np.ndarray,
    loc_unc_mean: np.ndarray,
    ref_emb_concat: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Family 6: Cosine k-NN novelty vs train pool (leave-one-out for train) & BADGE proxy."""
    emb_cat = np.concatenate([emb_p4, emb_p5], axis=1).astype(np.float32)
    norms = np.linalg.norm(emb_cat, axis=1, keepdims=True)
    emb_unit = emb_cat / np.maximum(norms, EPS)

    n = len(splits)
    if ref_emb_concat is not None:
        ref_norms = np.linalg.norm(ref_emb_concat, axis=1, keepdims=True)
        ref_unit = ref_emb_concat / np.maximum(ref_norms, EPS)
        use_loo = False
    else:
        train_mask = np.array([s == "train" for s in splits], dtype=bool)
        ref_indices = np.where(train_mask)[0]
        if len(ref_indices) == 0:
            ref_indices = np.arange(n)
        ref_unit = emb_unit[ref_indices]
        use_loo = True

    sim_mat = np.clip(emb_unit @ ref_unit.T, -1.0, 1.0)
    dist_mat = 1.0 - sim_mat

    d_1nn = np.zeros(n, dtype=np.float32)
    d_5nn = np.zeros(n, dtype=np.float32)

    if use_loo:
        train_idx_to_col = {int(idx): col for col, idx in enumerate(ref_indices)}
    else:
        train_idx_to_col = {}

    for i in range(n):
        row = dist_mat[i].copy()
        if i in train_idx_to_col and len(row) > 1:
            row[train_idx_to_col[i]] = np.inf
        sorted_d = np.sort(row)
        finite_d = sorted_d[np.isfinite(sorted_d)]
        if finite_d.size > 0:
            d_1nn[i] = float(finite_d[0])
            d_5nn[i] = float(np.mean(finite_d[: min(5, finite_d.size)]))

    raw_norms = norms[:, 0].astype(np.float32)
    return {
        "novelty_cos_1nn": d_1nn,
        "novelty_cos_5nn_mean": d_5nn,
        "badge_proxy_bce": raw_norms * bce_ent_mean.astype(np.float32),
        "badge_proxy_loc": raw_norms * loc_unc_mean.astype(np.float32),
    }


# ---------------------------------------------------------------------------
# PyTorch / RF-DETR extraction pipeline
# ---------------------------------------------------------------------------


def load_rgb_image(img_path: Path) -> np.ndarray:
    try:
        import cv2

        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Failed to read image: {img_path}")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    except ImportError:
        from PIL import Image

        return np.asarray(Image.open(img_path).convert("RGB"), dtype=np.uint8)


def load_yolo_labels(lbl_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read YOLO txt label file -> (cls_ids [M], xywh_norm [M, 4])."""
    if not lbl_path.is_file():
        return np.zeros((0,), dtype=np.int64), np.zeros((0, 4), dtype=np.float32)
    cls_list: list[int] = []
    box_list: list[list[float]] = []
    for line in lbl_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) >= 5:
            cls_list.append(int(float(parts[0])))
            box_list.append([float(x) for x in parts[1:5]])
    if not cls_list:
        return np.zeros((0,), dtype=np.int64), np.zeros((0, 4), dtype=np.float32)
    return np.array(cls_list, dtype=np.int64), np.array(box_list, dtype=np.float32)


def slice_outputs_for_item(obj: Any, idx: int) -> Any:
    """Recursively slice batch dimension 0 to [idx : idx + 1] for exact per-image SetCriterion loss."""
    if isinstance(obj, dict):
        return {k: slice_outputs_for_item(v, idx) for k, v in obj.items()}
    if isinstance(obj, tuple):
        return tuple(slice_outputs_for_item(v, idx) for v in obj)
    if isinstance(obj, list):
        return [slice_outputs_for_item(v, idx) for v in obj]
    if hasattr(obj, "shape") and len(obj.shape) >= 1:
        return obj[idx : idx + 1]
    return obj


def select_three_scale_maps(
    enc_batch: list[np.ndarray],
    proj_batch: list[np.ndarray],
) -> list[np.ndarray]:
    """Assemble 3 [B, C, H, W] multi-scale maps (p3, p4, p5) from DINOv2 encoder + projector."""
    if len(proj_batch) >= 3:
        return [proj_batch[0], proj_batch[1], proj_batch[-1]]

    proj_last = proj_batch[-1] if proj_batch else enc_batch[-1]
    if len(enc_batch) >= 3:
        # Mid-depth DINOv2 (layer 6), deep semantic DINOv2 (layer 12), detection projector map
        return [enc_batch[1], enc_batch[-1], proj_last]
    if len(enc_batch) == 2:
        return [enc_batch[0], enc_batch[1], proj_last]
    if len(enc_batch) == 1:
        return [enc_batch[0], proj_last, proj_last]
    return [proj_last, proj_last, proj_last]


def unpack_rfdetr_outputs_batch(
    outputs: dict[str, Any],
    nc: int,
    imgsz: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[np.ndarray], list[np.ndarray]]:
    """Unpack batched RF-DETR eval() output dict into NumPy arrays.

    Returns:
        boxes_xyxy:       [B, Q, 4] final boxes in [0, imgsz]
        probs:            [B, Q, nc] sigmoid class probabilities (excluding background col)
        logits:           [B, Q, nc] raw classification logits (excluding background col)
        stage_boxes_list: list of S [B, Q, 4] boxes across [enc?, aux..., final]
        stage_probs_list: list of S [B, Q, nc] probs across [enc?, aux..., final]
    """
    final_logits_t = outputs["pred_logits"][:, :, :nc].detach().float()
    final_boxes_t = outputs["pred_boxes"].detach().float()
    q_final = int(final_boxes_t.shape[1])

    logits_np = final_logits_t.cpu().numpy().astype(np.float32)
    probs_np = final_logits_t.sigmoid().cpu().numpy().astype(np.float32)
    boxes_xyxy = cxcywh_norm_to_xyxy_px(final_boxes_t.cpu().numpy(), imgsz=imgsz)

    stage_boxes_list: list[np.ndarray] = []
    stage_probs_list: list[np.ndarray] = []

    enc_out = outputs.get("enc_outputs")
    if isinstance(enc_out, dict) and "pred_boxes" in enc_out and "pred_logits" in enc_out:
        if int(enc_out["pred_boxes"].shape[1]) == q_final:
            enc_b = cxcywh_norm_to_xyxy_px(
                enc_out["pred_boxes"].detach().float().cpu().numpy(), imgsz=imgsz
            )
            enc_p = enc_out["pred_logits"][:, :, :nc].detach().float().sigmoid().cpu().numpy()
            stage_boxes_list.append(enc_b)
            stage_probs_list.append(enc_p.astype(np.float32))

    for aux in outputs.get("aux_outputs", []) or []:
        if isinstance(aux, dict) and "pred_boxes" in aux and "pred_logits" in aux:
            if int(aux["pred_boxes"].shape[1]) == q_final:
                aux_b = cxcywh_norm_to_xyxy_px(
                    aux["pred_boxes"].detach().float().cpu().numpy(), imgsz=imgsz
                )
                aux_p = aux["pred_logits"][:, :, :nc].detach().float().sigmoid().cpu().numpy()
                stage_boxes_list.append(aux_b)
                stage_probs_list.append(aux_p.astype(np.float32))

    stage_boxes_list.append(boxes_xyxy)
    stage_probs_list.append(probs_np)
    return boxes_xyxy, probs_np, logits_np, stage_boxes_list, stage_probs_list


def _load_class_names_from_yaml(data_dir: Path, fallback_names: list[str], nc: int) -> dict[int, str]:
    yaml_path = data_dir / "data.yaml"
    if yaml_path.is_file():
        try:
            import yaml

            parsed = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
            names_raw = parsed.get("names") if isinstance(parsed, dict) else None
            if isinstance(names_raw, dict) and len(names_raw) == nc:
                return {int(k): str(v) for k, v in names_raw.items()}
            if isinstance(names_raw, list) and len(names_raw) == nc:
                return {i: str(v) for i, v in enumerate(names_raw)}
        except Exception:
            pass
    if fallback_names and len(fallback_names) >= nc:
        return {i: str(fallback_names[i]) for i in range(nc)}
    return {i: str(i) for i in range(nc)}


def _normalize_device_str(device_str: str) -> str:
    d = device_str.strip()
    if not d:
        return ""
    if d.isdigit():
        return f"cuda:{d}"
    return d


def extract_dataset_npz(
    weights: Path,
    data_dir: Path,
    splits: list[str],
    out_npz: Path,
    imgsz: int = 0,
    batch_size: int = 16,
    workers: int = 4,
    device_str: str = "",
    use_tta: bool = True,
    with_labels: bool = True,
    ref_npz: Path | None = None,
    metrics_csv: Path | None = None,
    disable_metrics_csv: bool = False,
) -> Path:
    import torch
    import rfdetr
    from rfdetr._namespace import _namespace_from_configs
    from rfdetr.config import TrainConfig
    from rfdetr.models.lwdetr import build_criterion_and_postprocessors
    from ultralytics.engine.validator import _match_iou
    from ultralytics.utils.metrics import DetMetrics, box_iou

    if not weights.is_file():
        raise FileNotFoundError(f"Trained RF-DETR weights not found: {weights}")
    if batch_size < 1:
        raise ValueError(f"--batch-size must be >= 1, got {batch_size}")

    norm_dev = _normalize_device_str(device_str)
    device = torch.device(
        norm_dev if norm_dev else ("cuda:0" if torch.cuda.is_available() else "cpu")
    )

    rf_model = rfdetr.from_checkpoint(str(weights), device=str(device), trust_checkpoint=True)
    raw_model = rf_model.model.model
    if raw_model is None:
        raise RuntimeError("Loaded RF-DETR checkpoint does not expose base nn.Module weights.")
    raw_model = raw_model.to(device).eval()

    resolution = int(imgsz) if imgsz > 0 else int(rf_model.model.resolution)
    nc = int(rf_model.model_config.num_classes)

    # Build exact RF-DETR SetCriterion & PostProcess matching training config
    if with_labels:
        tc = TrainConfig(dataset_dir=str(data_dir.resolve()), dataset_file="yolo")
        crit_args = _namespace_from_configs(rf_model.model_config, tc)
        crit_args.device = str(device)
        criterion, postprocess = build_criterion_and_postprocessors(crit_args)
        criterion = criterion.to(device).eval()
        weight_dict = dict(criterion.weight_dict)
    else:
        criterion = None
        postprocess = rf_model.model.postprocess
        weight_dict = {}

    class_names = _load_class_names_from_yaml(data_dir, rf_model.class_names, nc=nc)
    det_metrics = DetMetrics(names=class_names) if with_labels else None
    iouv = np.linspace(0.5, 0.95, 10)

    # Register forward hooks on DINOv2 encoder & MultiScaleProjector
    captured_enc: list[Any] = []
    captured_proj: list[Any] = []

    def _enc_hook(_module: Any, _inputs: tuple[Any, ...], output: Any) -> None:
        captured_enc.clear()
        if isinstance(output, (list, tuple)):
            captured_enc.extend(output)
        else:
            captured_enc.append(output)

    def _proj_hook(_module: Any, _inputs: tuple[Any, ...], output: Any) -> None:
        captured_proj.clear()
        if isinstance(output, (list, tuple)):
            captured_proj.extend(output)
        else:
            captured_proj.append(output)

    backbone_mod = raw_model.backbone[0]
    h_enc = backbone_mod.encoder.register_forward_hook(_enc_hook)
    h_proj = backbone_mod.projector.register_forward_hook(_proj_hook)

    # Collect target samples across requested splits
    samples: list[tuple[str, str, Path, Path]] = []
    for split in splits:
        img_dir = data_dir / split / "images"
        lbl_dir = data_dir / split / "labels"
        if not img_dir.is_dir():
            raise FileNotFoundError(f"Split images directory not found: {img_dir}")
        for img_path in sorted(img_dir.iterdir()):
            if img_path.is_file() and img_path.suffix.lower() in IMAGE_EXTENSIONS:
                lbl_path = lbl_dir / f"{img_path.stem}.txt"
                samples.append((split, img_path.stem, img_path, lbl_path))

    if not samples:
        raise ValueError(f"No images found under {data_dir} for splits={splits}")

    print(
        f"[extract] Model={rf_model.__class__.__name__} ({weights.name}) | device={device} | "
        f"res={resolution} | nc={nc} | batch={batch_size} | workers={workers} | "
        f"TTA={use_tta} | labels={with_labels} | samples={len(samples)} ({splits})"
    )

    def _preprocess_sample(
        item: tuple[str, str, Path, Path],
    ) -> tuple[str, str, Path, np.ndarray, dict[str, float], np.ndarray, np.ndarray]:
        split, img_id, img_path, lbl_path = item
        img_rgb = load_rgb_image(img_path)
        img_sq = square_resize_numpy(img_rgb, resolution=resolution)
        img_feats = compute_image_complexity(img_rgb)
        if with_labels:
            gt_cls_np, gt_xywh_np = load_yolo_labels(lbl_path)
        else:
            gt_cls_np = np.zeros((0,), dtype=np.int64)
            gt_xywh_np = np.zeros((0, 4), dtype=np.float32)
        return split, img_id, img_path, img_sq, img_feats, gt_cls_np, gt_xywh_np

    mean_t = torch.tensor(IMAGENET_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(IMAGENET_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)

    tabular_rows: list[dict[str, float]] = []
    emb_p3_list: list[np.ndarray] = []
    emb_p4_list: list[np.ndarray] = []
    emb_p5_list: list[np.ndarray] = []
    class_max_conf_list: list[np.ndarray] = []
    loss_total_list: list[float] = []
    loss_box_list: list[float] = []
    loss_cls_list: list[float] = []
    loss_giou_list: list[float] = []
    num_gt_list: list[int] = []
    img_p_025_list: list[float] = []
    img_r_025_list: list[float] = []
    img_f1_025_list: list[float] = []
    tp_025_total = 0
    fp_025_total = 0
    fn_025_total = 0
    image_ids: list[str] = []
    split_names: list[str] = []

    use_pool = workers > 1 and batch_size > 1
    executor = ThreadPoolExecutor(max_workers=workers) if use_pool else None
    processed = 0
    log_interval = max(50, batch_size * 4)
    next_log_at = log_interval

    try:
        with torch.no_grad():
            for start in range(0, len(samples), batch_size):
                batch_samples = samples[start : start + batch_size]
                if executor is not None:
                    prepped = list(executor.map(_preprocess_sample, batch_samples))
                else:
                    prepped = [_preprocess_sample(item) for item in batch_samples]

                cur_bs = len(prepped)
                imgs_np = np.stack([p[3] for p in prepped], axis=0)  # [B, res, res, 3]
                tensor_batch = (
                    torch.from_numpy(imgs_np)
                    .permute(0, 3, 1, 2)
                    .contiguous()
                    .to(device=device, dtype=torch.float32)
                    / 255.0
                )
                tensor_batch = (tensor_batch - mean_t) / std_t

                # --- Batched Forward pass (original view) ---
                outputs = raw_model(tensor_batch)
                enc_orig_batch = [f.detach().float().cpu().numpy() for f in captured_enc]
                proj_orig_batch = [f.detach().float().cpu().numpy() for f in captured_proj]
                neck_orig_batch = select_three_scale_maps(enc_orig_batch, proj_orig_batch)

                boxes_b, probs_b, logits_b, stage_boxes_b, stage_probs_b = (
                    unpack_rfdetr_outputs_batch(outputs, nc=nc, imgsz=resolution)
                )

                # --- Batched PostProcess for detection metrics (when labeled) ---
                if with_labels and det_metrics is not None and postprocess is not None:
                    target_sizes = torch.full(
                        (cur_bs, 2), resolution, dtype=torch.long, device=device
                    )
                    # Restrict pred_logits to object classes [0..nc-1] so background is excluded
                    pp_outputs = {
                        "pred_logits": outputs["pred_logits"][:, :, :nc],
                        "pred_boxes": outputs["pred_boxes"],
                    }
                    pp_batch = postprocess(pp_outputs, target_sizes)
                else:
                    pp_batch = None

                # --- Optional batched TTA Horizontal-Flip pass ---
                if use_tta:
                    tensor_flip = torch.flip(tensor_batch, dims=[3])
                    outputs_flip = raw_model(tensor_flip)
                    enc_flip_batch = [f.detach().float().cpu().numpy() for f in captured_enc]
                    proj_flip_batch = [f.detach().float().cpu().numpy() for f in captured_proj]
                    neck_flip_batch = select_three_scale_maps(enc_flip_batch, proj_flip_batch)
                    f_boxes_b, f_probs_b, f_logits_b, f_stage_boxes_b, f_stage_probs_b = (
                        unpack_rfdetr_outputs_batch(outputs_flip, nc=nc, imgsz=resolution)
                    )
                else:
                    neck_flip_batch = None
                    f_boxes_b = f_probs_b = f_logits_b = None
                    f_stage_boxes_b = f_stage_probs_b = None

                # --- Per-image feature extraction, exact loss, and detection matching ---
                for bi in range(cur_bs):
                    split, img_id, img_path, _img_sq, img_feats, gt_cls_np, gt_xywh_np = prepped[bi]

                    neck_orig = [arr[bi] for arr in neck_orig_batch]
                    neck_feats, neck_embs = compute_neck_features(neck_orig)

                    layer_stats = compute_layer_refinement_stats(
                        stage_boxes_xyxy=[sb[bi] for sb in stage_boxes_b],
                        stage_probs=[sp[bi] for sp in stage_probs_b],
                        imgsz=resolution,
                    )
                    pred_feats, cls_max_conf, orig_bundle = extract_prediction_features(
                        boxes_xyxy=boxes_b[bi],
                        probs=probs_b[bi],
                        logits=logits_b[bi],
                        layer_stats=layer_stats,
                        imgsz=resolution,
                    )

                    if (
                        use_tta
                        and neck_flip_batch is not None
                        and f_boxes_b is not None
                        and f_probs_b is not None
                        and f_logits_b is not None
                        and f_stage_boxes_b is not None
                        and f_stage_probs_b is not None
                    ):
                        neck_flip = [arr[bi] for arr in neck_flip_batch]
                        _, neck_embs_flip = compute_neck_features(neck_flip)
                        f_layer_stats = compute_layer_refinement_stats(
                            stage_boxes_xyxy=[sb[bi] for sb in f_stage_boxes_b],
                            stage_probs=[sp[bi] for sp in f_stage_probs_b],
                            imgsz=resolution,
                        )
                        _, _, flip_bundle = extract_prediction_features(
                            boxes_xyxy=f_boxes_b[bi],
                            probs=f_probs_b[bi],
                            logits=f_logits_b[bi],
                            layer_stats=f_layer_stats,
                            imgsz=resolution,
                        )
                        tta_feats = compute_tta_consistency_features(
                            orig_bundle=orig_bundle,
                            flip_bundle=flip_bundle,
                            emb_p4_orig=neck_embs[1],
                            emb_p4_flip=neck_embs_flip[1],
                            emb_p5_orig=neck_embs[2],
                            emb_p5_flip=neck_embs_flip[2],
                            imgsz=resolution,
                        )
                    else:
                        tta_feats = {}

                    # Ground-truth exact per-image RF-DETR SetCriterion loss
                    if with_labels and criterion is not None:
                        n_gt = int(len(gt_cls_np))
                        target_item = [
                            {
                                "boxes": torch.from_numpy(gt_xywh_np.reshape(n_gt, 4)).to(
                                    device=device, dtype=torch.float32
                                ),
                                "labels": torch.from_numpy(gt_cls_np.reshape(n_gt)).to(
                                    device=device, dtype=torch.int64
                                ),
                            }
                        ]
                        outputs_item = (
                            outputs if cur_bs == 1 else slice_outputs_for_item(outputs, bi)
                        )
                        loss_dict = criterion(outputs_item, target_item)

                        l_box = 0.0
                        l_cls = 0.0
                        l_giou = 0.0
                        for k, w in weight_dict.items():
                            if k not in loss_dict:
                                continue
                            val = float(loss_dict[k].item()) * float(w)
                            if k.startswith("loss_bbox"):
                                l_box += val
                            elif k.startswith("loss_ce"):
                                l_cls += val
                            elif k.startswith("loss_giou"):
                                l_giou += val
                        l_tot = l_box + l_cls + l_giou

                        # Detection matching for mAP50-95 / mAP50 / mAP75 / P / R / F1
                        if det_metrics is not None and pp_batch is not None:
                            pp_out = pp_batch[bi]
                            scores_t = pp_out["scores"]
                            labels_t = pp_out["labels"]
                            boxes_t = pp_out["boxes"]

                            valid_pred = (scores_t >= 0.001) & (labels_t < nc)
                            pred_boxes = boxes_t[valid_pred].float()
                            pred_conf = scores_t[valid_pred].detach().float().cpu().numpy()
                            pred_cls_t = labels_t[valid_pred].float()
                            pred_cls_np = pred_cls_t.detach().cpu().numpy()

                            if n_gt > 0:
                                gt_xyxy = cxcywh_norm_to_xyxy_px(gt_xywh_np, imgsz=resolution)
                                gt_boxes_t = torch.from_numpy(gt_xyxy).to(
                                    device=device, dtype=torch.float32
                                )
                                gt_cls_t = torch.from_numpy(gt_cls_np.astype(np.float32)).to(device)
                            else:
                                gt_boxes_t = torch.zeros((0, 4), dtype=torch.float32, device=device)
                                gt_cls_t = torch.zeros((0,), dtype=torch.float32, device=device)

                            if n_gt == 0 or len(pred_cls_t) == 0:
                                tp_mat = np.zeros((len(pred_cls_t), len(iouv)), dtype=bool)
                            else:
                                iou_mat = (
                                    box_iou(gt_boxes_t, pred_boxes)
                                    * (gt_cls_t[:, None] == pred_cls_t)
                                ).detach().cpu().numpy()
                                tp_mat = _match_iou(iou_mat, iouv)

                            det_metrics.update_stats(
                                {
                                    "tp": tp_mat,
                                    "conf": pred_conf,
                                    "pred_cls": pred_cls_np,
                                    "target_cls": gt_cls_np.astype(np.float32),
                                    "target_img": np.unique(gt_cls_np.astype(np.float32)),
                                    "im_name": f"{split}/{img_path.name}",
                                }
                            )

                            mask_025 = pred_conf >= 0.25
                            n_pred_025 = int(np.sum(mask_025))
                            tp_img = int(np.sum(tp_mat[mask_025, 0])) if n_pred_025 > 0 else 0
                            fp_img = n_pred_025 - tp_img
                            fn_img = n_gt - tp_img
                            tp_025_total += tp_img
                            fp_025_total += fp_img
                            fn_025_total += fn_img
                            if n_pred_025 == 0 and n_gt == 0:
                                p_img = r_img = f1_img = 1.0
                            else:
                                p_img = tp_img / n_pred_025 if n_pred_025 > 0 else 0.0
                                r_img = tp_img / n_gt if n_gt > 0 else 0.0
                                f1_img = (
                                    (2.0 * p_img * r_img / (p_img + r_img))
                                    if (p_img + r_img) > 0
                                    else 0.0
                                )
                            img_p_025_list.append(float(p_img))
                            img_r_025_list.append(float(r_img))
                            img_f1_025_list.append(float(f1_img))
                    else:
                        n_gt = -1
                        l_box = l_cls = l_giou = l_tot = float("nan")

                    row: dict[str, float] = {}
                    row.update(neck_feats)
                    row.update(pred_feats)
                    row.update(tta_feats)
                    row.update(img_feats)
                    tabular_rows.append(row)

                    emb_p3_list.append(neck_embs[0])
                    emb_p4_list.append(neck_embs[1])
                    emb_p5_list.append(neck_embs[2])
                    class_max_conf_list.append(cls_max_conf)
                    loss_total_list.append(l_tot)
                    loss_box_list.append(l_box)
                    loss_cls_list.append(l_cls)
                    loss_giou_list.append(l_giou)
                    num_gt_list.append(n_gt)
                    image_ids.append(img_id)
                    split_names.append(split)

                processed += cur_bs
                if processed >= next_log_at or processed == len(samples):
                    print(f"  processed {processed:5d}/{len(samples)}", flush=True)
                    while next_log_at <= processed:
                        next_log_at += log_interval
    finally:
        h_enc.remove()
        h_proj.remove()
        if executor is not None:
            executor.shutdown(wait=True)

    emb_p3 = np.stack(emb_p3_list, axis=0).astype(np.float32)
    emb_p4 = np.stack(emb_p4_list, axis=0).astype(np.float32)
    emb_p5 = np.stack(emb_p5_list, axis=0).astype(np.float32)
    class_max_conf = np.stack(class_max_conf_list, axis=0).astype(np.float32)

    # --- Family 6: Novelty (cosine k-NN vs train pool) & BADGE proxy ---
    ref_emb_concat: np.ndarray | None = None
    if ref_npz is not None:
        ref_data = np.load(ref_npz, allow_pickle=False)
        ref_splits = ref_data["splits"]
        ref_train_mask = ref_splits == "train"
        if np.any(ref_train_mask):
            ref_emb_concat = np.concatenate(
                [ref_data["emb_p4"][ref_train_mask], ref_data["emb_p5"][ref_train_mask]], axis=1
            ).astype(np.float32)
        else:
            ref_emb_concat = np.concatenate([ref_data["emb_p4"], ref_data["emb_p5"]], axis=1).astype(
                np.float32
            )

    bce_ent_mean_arr = np.array([r["cls_bce_ent_mean"] for r in tabular_rows], dtype=np.float32)
    loc_unc_mean_arr = np.array([r["loc_iou_unc_mean"] for r in tabular_rows], dtype=np.float32)
    fam6 = compute_novelty_and_badge_features(
        emb_p4=emb_p4,
        emb_p5=emb_p5,
        splits=split_names,
        bce_ent_mean=bce_ent_mean_arr,
        loc_unc_mean=loc_unc_mean_arr,
        ref_emb_concat=ref_emb_concat,
    )
    for i, row in enumerate(tabular_rows):
        for k, arr in fam6.items():
            row[k] = float(arr[i])

    feature_names = list(tabular_rows[0].keys())
    X_tabular = np.array(
        [[row[k] for k in feature_names] for row in tabular_rows], dtype=np.float32
    )

    y_loss_total = np.array(loss_total_list, dtype=np.float32)
    y_loss_box = np.array(loss_box_list, dtype=np.float32)
    y_loss_cls = np.array(loss_cls_list, dtype=np.float32)
    y_loss_giou = np.array(loss_giou_list, dtype=np.float32)

    created_at_utc = datetime.now(timezone.utc).isoformat()
    split_counts = count_dataset_splits(data_dir)
    al_round = get_al_round(data_dir)

    # --- Compute full evaluation metrics (mAP50-95, mAP50, mAP75, P, R, F1, losses, Spearman rho) ---
    eval_metrics_summary: dict[str, Any] | None = None
    per_class_summary: list[dict[str, Any]] = []
    if with_labels and det_metrics is not None:
        det_metrics.process()
        per_class_summary = det_metrics.summary(decimals=6)

        box_m = det_metrics.box
        f1_arr = np.asarray(box_m.f1, dtype=np.float64)
        ap_arr = np.asarray(box_m.ap, dtype=np.float64)

        if per_class_summary:
            worst_entry = min(per_class_summary, key=lambda r: float(r.get("mAP50-95", 0.0)))
            best_entry = max(per_class_summary, key=lambda r: float(r.get("mAP50-95", 0.0)))
            worst_class = str(worst_entry["Class"])
            best_class = str(best_entry["Class"])
            ap_min = float(np.min(ap_arr)) if ap_arr.size > 0 else float("nan")
            ap_max = float(np.max(ap_arr)) if ap_arr.size > 0 else float("nan")
            ap_std = float(np.std(ap_arr)) if ap_arr.size > 0 else float("nan")
        else:
            worst_class = ""
            best_class = ""
            ap_min = ap_max = ap_std = float("nan")

        feat_idx = {name: i for i, name in enumerate(feature_names)}

        def _feat_spearman(col_name: str) -> float:
            if col_name not in feat_idx:
                return float("nan")
            return spearmanr_numpy(y_loss_total, X_tabular[:, feat_idx[col_name]])

        best_feat_name = ""
        best_feat_rho = float("nan")
        best_abs_rho = -1.0
        for col_i, col_name in enumerate(feature_names):
            rho = spearmanr_numpy(y_loss_total, X_tabular[:, col_i])
            if math.isfinite(rho) and abs(rho) > best_abs_rho:
                best_abs_rho = abs(rho)
                best_feat_rho = rho
                best_feat_name = col_name

        img_f1_arr = np.array(img_f1_025_list, dtype=np.float64)
        spearman_loss_vs_err = spearmanr_numpy(y_loss_total, 1.0 - img_f1_arr)

        eval_metrics_summary = {
            "al_round": al_round,
            "n_labeled_images": split_counts["labeled"],
            "n_train_images": split_counts["train"],
            "n_val_images": split_counts["val"],
            "n_test_images": split_counts["test"],
            "eval_splits": "+".join(splits),
            "eval_images": len(samples),
            "eval_instances": int(sum(max(0, n) for n in num_gt_list)),
            "eval_classes_present": len(per_class_summary),
            "mAP50_95": float(box_m.map),
            "mAP50": float(box_m.map50),
            "mAP75": float(box_m.map75),
            "precision": float(box_m.mp),
            "recall": float(box_m.mr),
            "f1": float(f1_arr.mean()) if f1_arr.size > 0 else 0.0,
            "fitness": float(det_metrics.fitness),
            "ap50_95_min_class": ap_min,
            "ap50_95_max_class": ap_max,
            "ap50_95_std_class": ap_std,
            "worst_class": worst_class,
            "best_class": best_class,
            "img_precision_at_025": float(np.mean(img_p_025_list)) if img_p_025_list else float("nan"),
            "img_recall_at_025": float(np.mean(img_r_025_list)) if img_r_025_list else float("nan"),
            "img_f1_at_025": float(np.mean(img_f1_025_list)) if img_f1_025_list else float("nan"),
            "tp_at_025": int(tp_025_total),
            "fp_at_025": int(fp_025_total),
            "fn_at_025": int(fn_025_total),
            "loss_total_mean": float(np.mean(y_loss_total)),
            "loss_total_std": float(np.std(y_loss_total)),
            "loss_total_median": float(np.median(y_loss_total)),
            "loss_total_p90": float(np.percentile(y_loss_total, 90)),
            "loss_box_mean": float(np.mean(y_loss_box)),
            "loss_cls_mean": float(np.mean(y_loss_cls)),
            # Stored in the 3rd loss slot (loss_dfl_mean in shared CSV schema = RF-DETR GIoU loss)
            "loss_dfl_mean": float(np.mean(y_loss_giou)),
            "spearman_loss_vs_img_error": spearman_loss_vs_err,
            "spearman_best_feat_rho": best_feat_rho,
            "spearman_best_feat_name": best_feat_name,
            "spearman_cls_bce_ent": _feat_spearman("cls_bce_ent_mean"),
            # Native localization uncertainty slot (inter-layer IoU drift in RF-DETR)
            "spearman_dfl_ent": _feat_spearman("loc_iou_unc_mean"),
            "spearman_tta_loc": _feat_spearman("tta_loc_instability_mean"),
            "spearman_novelty_1nn": _feat_spearman("novelty_cos_1nn"),
            "spearman_badge_bce": _feat_spearman("badge_proxy_bce"),
        }

    metadata = {
        "created_at_utc": created_at_utc,
        "model_family": "rf_detr",
        "model_class": rf_model.__class__.__name__,
        "weights": str(weights.resolve()),
        "data_dir": str(data_dir.resolve()),
        "splits": splits,
        "imgsz": resolution,
        "batch_size": batch_size,
        "use_tta": use_tta,
        "with_labels": with_labels,
        "ref_npz": str(ref_npz.resolve()) if ref_npz is not None else None,
        "num_samples": len(samples),
        "num_tabular_features": len(feature_names),
        "emb_shapes": {
            "emb_p3": list(emb_p3.shape),
            "emb_p4": list(emb_p4.shape),
            "emb_p5": list(emb_p5.shape),
        },
        "loss_gains": {
            "box": float(weight_dict.get("loss_bbox", 5.0)),
            "cls": float(weight_dict.get("loss_ce", 1.0)),
            "giou": float(weight_dict.get("loss_giou", 2.0)),
        },
        "evaluation_metrics": eval_metrics_summary,
        "per_class_metrics": per_class_summary,
    }

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        X_tabular=X_tabular,
        feature_names=np.array(feature_names),
        emb_p3=emb_p3,
        emb_p4=emb_p4,
        emb_p5=emb_p5,
        class_max_conf=class_max_conf,
        y_loss_total=y_loss_total,
        y_loss_box=y_loss_box,
        y_loss_cls=y_loss_cls,
        y_loss_giou=y_loss_giou,
        # Keep y_loss_dfl key alias (= y_loss_giou) for seamless compatibility with LossPredictorNet
        y_loss_dfl=y_loss_giou,
        num_gt_boxes=np.array(num_gt_list, dtype=np.int32),
        image_ids=np.array(image_ids),
        splits=np.array(split_names),
        metadata_json=np.array(json.dumps(metadata)),
    )

    print("\n=== RF-DETR Extraction Complete ===")
    print(f"Saved .npz:     {out_npz.resolve()}")
    print(f"X_tabular:      {X_tabular.shape} ({len(feature_names)} features)")
    print(f"Embeddings:     P3={emb_p3.shape}, P4={emb_p4.shape}, P5={emb_p5.shape}")
    if with_labels and eval_metrics_summary is not None:
        for sp in splits:
            m = np.array([s == sp for s in split_names])
            print(
                f"Loss [{sp:5s}]: total={np.mean(y_loss_total[m]):.4f} "
                f"(box_l1={np.mean(y_loss_box[m]):.4f}, "
                f"cls_ce={np.mean(y_loss_cls[m]):.4f}, "
                f"giou={np.mean(y_loss_giou[m]):.4f})"
            )

        em = eval_metrics_summary
        print("\n=== RF-DETR Evaluation Metrics ===")
        print(
            f"Dataset:        AL round #{em['al_round']} | "
            f"labeled={em['n_labeled_images']} (train={em['n_train_images']}, val={em['n_val_images']}) | "
            f"eval [{em['eval_splits']}]={em['eval_images']} imgs, {em['eval_instances']} instances "
            f"({em['eval_classes_present']} classes)"
        )
        print(
            f"Detection:      mAP50-95={em['mAP50_95']:.4f} | mAP50={em['mAP50']:.4f} | "
            f"mAP75={em['mAP75']:.4f} | P={em['precision']:.4f} | R={em['recall']:.4f} | "
            f"F1={em['f1']:.4f} | fitness={em['fitness']:.4f}"
        )
        print(
            f"Per-Image@0.25: P={em['img_precision_at_025']:.4f} | R={em['img_recall_at_025']:.4f} | "
            f"F1={em['img_f1_at_025']:.4f} (TP={em['tp_at_025']}, FP={em['fp_at_025']}, FN={em['fn_at_025']})"
        )
        if em["worst_class"] and em["best_class"]:
            print(
                f"Class AP50-95:  min={em['ap50_95_min_class']:.4f} ({em['worst_class']}) | "
                f"max={em['ap50_95_max_class']:.4f} ({em['best_class']}) | "
                f"std={em['ap50_95_std_class']:.4f}"
            )
        print(
            f"Spearman ρ:     loss vs (1-F1)={em['spearman_loss_vs_img_error']:.4f} | "
            f"best_feat={em['spearman_best_feat_rho']:.4f} ({em['spearman_best_feat_name']})"
        )
        print(
            f"                bce_ent={em['spearman_cls_bce_ent']:.4f} | "
            f"loc_unc={em['spearman_dfl_ent']:.4f} | "
            f"tta_loc={em['spearman_tta_loc']:.4f} | "
            f"novelty={em['spearman_novelty_1nn']:.4f} | "
            f"badge={em['spearman_badge_bce']:.4f}"
        )

        should_log_csv = (not disable_metrics_csv) and (
            metrics_csv is not None or "test" in splits
        )
        if should_log_csv:
            csv_target = metrics_csv if metrics_csv is not None else DEFAULT_METRICS_CSV
            row_to_log = {
                **em,
                "timestamp_utc": created_at_utc,
                "weights": str(weights.resolve()),
                "imgsz": resolution,
                "use_tta": use_tta,
                "out_npz": str(out_npz.resolve()),
            }
            run_id = append_performance_row(csv_target, row_to_log)
            per_class_path = append_per_class_rows(
                metrics_csv=csv_target,
                run_id=run_id,
                timestamp_utc=created_at_utc,
                al_round=em["al_round"],
                n_labeled_images=em["n_labeled_images"],
                eval_splits=em["eval_splits"],
                per_class_summary=per_class_summary,
            )
            print(f"Logged run #{run_id} -> {csv_target.resolve()}")
            print(f"Per-class CSV   -> {per_class_path.resolve()}")

    return out_npz


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract SOTA RF-DETR Active Learning features and per-image losses into a .npz file."
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=Path("runs/rf_detr/training/rf_detr/weights/best.pth"),
        help="Path to trained RF-DETR checkpoint (default: runs/rf_detr/training/rf_detr/weights/best.pth)",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="Root data directory containing train/val/test splits (default: data)",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "val"],
        help="Splits to extract (default: train val)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/al_features_rf_detr_trainval.npz"),
        help="Output .npz path (default: data/al_features_rf_detr_trainval.npz)",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=0,
        help="Optional resolution override; 0 uses checkpoint native resolution (default: 0)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="GPU inference batch size (default: 16)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Number of CPU threads for parallel image loading/resizing (default: 4)",
    )
    parser.add_argument("--device", type=str, default="", help="Device, e.g. '0' or 'cpu' (default: auto)")
    parser.add_argument(
        "--no-tta",
        action="store_true",
        help="Disable horizontal-flip TTA epistemic consistency features (2x faster)",
    )
    parser.add_argument(
        "--no-labels",
        action="store_true",
        help="Skip ground-truth loss computation (for unlabeled test/pool extraction)",
    )
    parser.add_argument(
        "--ref-npz",
        type=Path,
        default=None,
        help="Optional reference .npz (train embeddings) for novelty distance when extracting test pool",
    )
    parser.add_argument(
        "--metrics-csv",
        type=Path,
        default=None,
        help=(
            "Iterative CSV path for logging model evaluation metrics "
            "(default: auto-logs to performances_rf_detr.csv when extracting labeled 'test' split; "
            "pass explicitly to log any labeled split)"
        ),
    )
    parser.add_argument(
        "--no-metrics-csv",
        action="store_true",
        help="Disable iterative CSV logging of evaluation metrics",
    )
    args = parser.parse_args()

    extract_dataset_npz(
        weights=args.weights,
        data_dir=args.data_dir,
        splits=args.splits,
        out_npz=args.out,
        imgsz=args.imgsz,
        batch_size=args.batch_size,
        workers=args.workers,
        device_str=args.device,
        use_tta=not args.no_tta,
        with_labels=not args.no_labels,
        ref_npz=args.ref_npz,
        metrics_csv=args.metrics_csv,
        disable_metrics_csv=args.no_metrics_csv,
    )


if __name__ == "__main__":
    main()

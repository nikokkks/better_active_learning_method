#!/usr/bin/env python3
"""Extract SOTA Active Learning features and exact per-image YOLO losses to a .npz file.

Extracts 7 strictly label-free feature families from a trained Ultralytics YOLO model
(e.g. YOLO12n `best.pt`) on `train` + `val` (or unlabeled `test`), along with exact
per-image YOLO losses (`total`, `box`, `cls`, `dfl`) via `v8DetectionLoss`.

Feature families extracted per image:
  1. Multi-scale Neck feature maps (P3, P4, P5): GAP+GMP embeddings + scalar stats
  2. Classification BCE uncertainty (pre-NMS gray zone & post-NMS entropy/margin/LC)
  3. Native YOLO DFL localization uncertainty (4-edge 16-bin entropy/variance/peak/edge-asymmetry)
  4. TTA Horizontal-Flip epistemic consistency (IoU instability, JS divergence, unmatched rate, emb drift)
  5. Pre-NMS cluster competition, spatial crowding, scale distribution & class diversity
  6. Latent-space novelty (1-NN / 5-NN cosine distance to train pool, LOO for train) & BADGE proxy
  7. Intrinsic image complexity (aspect ratio, brightness, contrast, Laplacian sharpness, gradient)

Usage:
    # Extract train + val features & ground-truth losses for training the loss predictor
    python scripts/yolov12/active_learning/extract_features_and_loss.py \
        --weights runs/training/yolo12n/weights/best.pt \
        --data-dir data \
        --splits train val \
        --out data/al_features_trainval.npz

    # Extract unlabeled pool (test) features using train embeddings as novelty reference
    python scripts/yolov12/active_learning/extract_features_and_loss.py \
        --weights runs/training/yolo12n/weights/best.pt \
        --data-dir data \
        --splits test \
        --no-labels \
        --ref-npz data/al_features_trainval.npz \
        --out data/al_features_test.npz
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

try:
    from scripts.yolov12.active_learning.metrics_logger import (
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


# ---------------------------------------------------------------------------
# Pure-NumPy image & geometry helpers (testable without torch/ultralytics)
# ---------------------------------------------------------------------------


def letterbox_numpy(
    img_rgb: np.ndarray,
    imgsz: int = 640,
    pad_value: int = 114,
) -> tuple[np.ndarray, float, int, int]:
    """Resize RGB uint8 image with aspect-ratio preserving letterbox to (imgsz, imgsz)."""
    h0, w0 = img_rgb.shape[:2]
    scale = min(imgsz / h0, imgsz / w0)
    new_w = int(round(w0 * scale))
    new_h = int(round(h0 * scale))

    try:
        import cv2

        resized = cv2.resize(img_rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    except ImportError:
        from PIL import Image

        resized = np.asarray(
            Image.fromarray(img_rgb).resize((new_w, new_h), Image.BILINEAR),
            dtype=np.uint8,
        )

    pad_w = imgsz - new_w
    pad_h = imgsz - new_h
    pad_left = pad_w // 2
    pad_top = pad_h // 2

    canvas = np.full((imgsz, imgsz, 3), pad_value, dtype=np.uint8)
    canvas[pad_top : pad_top + new_h, pad_left : pad_left + new_w] = resized
    return canvas, scale, pad_left, pad_top


def transform_gt_to_letterbox(
    gt_xywh_norm: np.ndarray,
    orig_hw: tuple[int, int],
    scale: float,
    pad_left: int,
    pad_top: int,
    imgsz: int,
) -> np.ndarray:
    """Convert YOLO normalized (xc, yc, w, h) from original image to letterboxed canvas."""
    if gt_xywh_norm.size == 0:
        return np.zeros((0, 4), dtype=np.float32)

    h0, w0 = orig_hw
    xc = gt_xywh_norm[:, 0] * w0
    yc = gt_xywh_norm[:, 1] * h0
    bw = gt_xywh_norm[:, 2] * w0
    bh = gt_xywh_norm[:, 3] * h0

    x1 = (xc - bw / 2.0) * scale + pad_left
    x2 = (xc + bw / 2.0) * scale + pad_left
    y1 = (yc - bh / 2.0) * scale + pad_top
    y2 = (yc + bh / 2.0) * scale + pad_top

    x1 = np.clip(x1, 0.0, float(imgsz))
    x2 = np.clip(x2, 0.0, float(imgsz))
    y1 = np.clip(y1, 0.0, float(imgsz))
    y2 = np.clip(y2, 0.0, float(imgsz))

    out_xc = ((x1 + x2) / 2.0) / imgsz
    out_yc = ((y1 + y2) / 2.0) / imgsz
    out_w = np.clip((x2 - x1) / imgsz, 0.0, 1.0)
    out_h = np.clip((y2 - y1) / imgsz, 0.0, 1.0)
    return np.stack([out_xc, out_yc, out_w, out_h], axis=1).astype(np.float32)


def compute_image_complexity(img_rgb: np.ndarray) -> dict[str, float]:
    """Family 7: Intrinsic image statistics (aspect ratio, brightness, contrast, sharpness, edges)."""
    h0, w0 = img_rgb.shape[:2]
    gray = (
        0.299 * img_rgb[..., 0].astype(np.float32)
        + 0.587 * img_rgb[..., 1].astype(np.float32)
        + 0.114 * img_rgb[..., 2].astype(np.float32)
    ) / 255.0

    # 3x3 discrete Laplacian via slicing (zero extra dependency)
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


def nms_numpy(boxes_xyxy: np.ndarray, scores: np.ndarray, iou_thresh: float = 0.45) -> np.ndarray:
    """Class-agnostic greedy NMS returning kept indices."""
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


def softmax_numpy(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x_shift = x - np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(x_shift)
    return exp_x / np.maximum(np.sum(exp_x, axis=axis, keepdims=True), EPS)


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


def compute_dfl_box_stats(dfl_logits: np.ndarray) -> dict[str, np.ndarray]:
    """Compute per-anchor DFL localization uncertainty from [M, 4, reg_max] logits."""
    # q: [M, 4, K]
    q = softmax_numpy(dfl_logits, axis=-1)
    k_bins = q.shape[-1]
    bins = np.arange(k_bins, dtype=np.float32)[None, None, :]

    # Per-edge entropy [M, 4]
    edge_ent = -np.sum(q * np.log(np.clip(q, EPS, 1.0)), axis=-1)
    # Per-edge expected bin & variance [M, 4]
    mean_bin = np.sum(q * bins, axis=-1)
    edge_var = np.sum(q * (bins - mean_bin[..., None]) ** 2, axis=-1)
    # Peak sharpness uncertainty [M, 4]
    edge_peak_unc = 1.0 - np.max(q, axis=-1)
    # Boundary saturation mass (first + last bin) [M, 4]
    edge_bound_mass = q[..., 0] + q[..., -1]

    return {
        "entropy": np.mean(edge_ent, axis=-1),
        "variance": np.mean(edge_var, axis=-1),
        "peak_unc": np.mean(edge_peak_unc, axis=-1),
        "edge_asymmetry": np.max(edge_ent, axis=-1) - np.min(edge_ent, axis=-1),
        "boundary_mass": np.mean(edge_bound_mass, axis=-1),
    }


def extract_prediction_features(
    boxes_xyxy: np.ndarray,
    probs: np.ndarray,
    logits: np.ndarray,
    dfl_logits: np.ndarray | None,
    anchor_levels: np.ndarray,
    imgsz: int,
    conf_cand: float = 0.05,
    nms_iou: float = 0.45,
) -> tuple[dict[str, float], np.ndarray, dict[str, np.ndarray]]:
    """Compute Families 2, 3, and 5 from raw dense anchor predictions.

    Returns:
        features: scalar tabular feature dict
        class_max_conf: [nc] max predicted confidence per class
        post_nms_bundle: dict of post-NMS boxes/probs for TTA consistency matching
    """
    nc = probs.shape[1]
    max_probs = probs.max(axis=1)
    class_max_conf = probs.max(axis=0).astype(np.float32)

    features: dict[str, float] = {}

    # --- Pre-NMS dense signals (critical proxy for false negatives & background confusion) ---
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

    if dfl_logits is not None and dfl_logits.shape[-1] > 1:
        dfl_top10 = compute_dfl_box_stats(dfl_logits[top10_idx])
        features["prenms_top10_dfl_entropy_mean"] = float(np.mean(dfl_top10["entropy"]))
        features["prenms_top10_dfl_variance_mean"] = float(np.mean(dfl_top10["variance"]))
    else:
        features["prenms_top10_dfl_entropy_mean"] = 0.0
        features["prenms_top10_dfl_variance_mean"] = 0.0

    # --- Candidate filtering & NMS ---
    cand_idx = np.where(max_probs >= conf_cand)[0]
    if cand_idx.size > 1000:
        sub_order = np.argsort(-max_probs[cand_idx])[:1000]
        cand_idx = cand_idx[sub_order]

    cand_boxes = boxes_xyxy[cand_idx]
    cand_scores = max_probs[cand_idx]
    keep_local = nms_numpy(cand_boxes, cand_scores, iou_thresh=nms_iou)
    kept_idx = cand_idx[keep_local]

    kept_boxes = boxes_xyxy[kept_idx]
    kept_probs = probs[kept_idx]
    kept_logits = logits[kept_idx]
    kept_scores = max_probs[kept_idx]
    kept_levels = anchor_levels[kept_idx]
    kept_cls = np.argmax(kept_probs, axis=1) if len(kept_idx) else np.zeros((0,), dtype=np.int64)

    # --- Family 2: Post-NMS Classification BCE Uncertainty ---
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

    # --- Family 3: Native YOLO DFL Localization Uncertainty ---
    if len(kept_idx) > 0 and dfl_logits is not None and dfl_logits.shape[-1] > 1:
        dfl_stats = compute_dfl_box_stats(dfl_logits[kept_idx])
        dfl_ent = dfl_stats["entropy"]
        dfl_var = dfl_stats["variance"]
        dfl_peak = dfl_stats["peak_unc"]
        dfl_asym = dfl_stats["edge_asymmetry"]
        dfl_bound = dfl_stats["boundary_mass"]
        joint_lc_dfl = least_conf * dfl_ent
        joint_bce_dfl = bce_ent * np.sqrt(np.maximum(dfl_var, 0.0))
    else:
        dfl_ent = np.zeros((0,), dtype=np.float32)
        dfl_var = np.zeros((0,), dtype=np.float32)
        dfl_peak = np.zeros((0,), dtype=np.float32)
        dfl_asym = np.zeros((0,), dtype=np.float32)
        dfl_bound = np.zeros((0,), dtype=np.float32)
        joint_lc_dfl = np.zeros((0,), dtype=np.float32)
        joint_bce_dfl = np.zeros((0,), dtype=np.float32)

    features.update(agg_stats(dfl_ent, "dfl_ent", include_sum=False))
    features.update(agg_stats(dfl_var, "dfl_var", include_sum=False))
    features["dfl_peak_unc_mean"] = float(np.mean(dfl_peak)) if dfl_peak.size else 0.0
    features["dfl_peak_unc_max"] = float(np.max(dfl_peak)) if dfl_peak.size else 0.0
    features["dfl_edge_asym_mean"] = float(np.mean(dfl_asym)) if dfl_asym.size else 0.0
    features["dfl_edge_asym_max"] = float(np.max(dfl_asym)) if dfl_asym.size else 0.0
    features["dfl_bound_mass_mean"] = float(np.mean(dfl_bound)) if dfl_bound.size else 0.0
    features["dfl_bound_mass_max"] = float(np.max(dfl_bound)) if dfl_bound.size else 0.0
    features["joint_lc_x_dfl_ent_mean"] = float(np.mean(joint_lc_dfl)) if joint_lc_dfl.size else 0.0
    features["joint_lc_x_dfl_ent_max"] = float(np.max(joint_lc_dfl)) if joint_lc_dfl.size else 0.0
    features["joint_bce_x_dfl_std_mean"] = (
        float(np.mean(joint_bce_dfl)) if joint_bce_dfl.size else 0.0
    )
    features["joint_bce_x_dfl_std_max"] = (
        float(np.max(joint_bce_dfl)) if joint_bce_dfl.size else 0.0
    )

    # --- Family 5: Multi-threshold counts, NMS competition, geometry & class diversity ---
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

    # Pre-NMS cluster competition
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
        features["nms_cluster_size_mean"] = float(np.mean(cluster_sizes))
        features["nms_cluster_size_max"] = float(np.max(cluster_sizes))
        features["nms_cluster_iou_std_mean"] = float(np.mean(cluster_iou_stds))
        features["nms_cluster_score_std_mean"] = float(np.mean(cluster_score_stds))
    else:
        features["nms_cluster_size_mean"] = 0.0
        features["nms_cluster_size_max"] = 0.0
        features["nms_cluster_iou_std_mean"] = 0.0
        features["nms_cluster_score_std_mean"] = 0.0

    # Crowding (pairwise IoU among kept boxes)
    if len(kept_boxes) >= 2:
        pair_iou = pairwise_iou_numpy(kept_boxes, kept_boxes)
        upper = pair_iou[np.triu_indices(len(kept_boxes), k=1)]
        features["crowding_pair_iou_mean"] = float(np.mean(upper))
        features["crowding_pair_iou_max"] = float(np.max(upper))
    else:
        features["crowding_pair_iou_mean"] = 0.0
        features["crowding_pair_iou_max"] = 0.0

    # Geometry & pyramid scale distribution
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
        features["frac_det_p3"] = float(np.mean(kept_levels == 0))
        features["frac_det_p4"] = float(np.mean(kept_levels == 1))
        features["frac_det_p5"] = float(np.mean(kept_levels == 2))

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
            "frac_det_p3",
            "frac_det_p4",
            "frac_det_p5",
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

    # Un-flip x coordinates back to original frame
    if len(b_flip) > 0:
        x1_old = b_flip[:, 0].copy()
        x2_old = b_flip[:, 2].copy()
        b_flip[:, 0] = float(imgsz) - x2_old
        b_flip[:, 2] = float(imgsz) - x1_old

    n_o = len(b_orig)
    n_f = len(b_flip)

    # Greedy one-to-one matching by highest IoU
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
        # If one view had detections and the other had none -> maximal instability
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
    """Family 1: Multi-scale Neck P3/P4/P5 embeddings (GAP+GMP) & scalar energy stats."""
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
    dfl_ent_mean: np.ndarray,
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
        "badge_proxy_dfl": raw_norms * dfl_ent_mean.astype(np.float32),
    }


# ---------------------------------------------------------------------------
# PyTorch / Ultralytics extraction pipeline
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
        return np.zeros((0,), dtype=np.float32), np.zeros((0, 4), dtype=np.float32)
    cls_list: list[float] = []
    box_list: list[list[float]] = []
    for line in lbl_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) >= 5:
            cls_list.append(float(parts[0]))
            box_list.append([float(x) for x in parts[1:5]])
    if not cls_list:
        return np.zeros((0,), dtype=np.float32), np.zeros((0, 4), dtype=np.float32)
    return np.array(cls_list, dtype=np.float32), np.array(box_list, dtype=np.float32)


def slice_preds_for_item(obj: Any, idx: int) -> Any:
    """Recursively slice batch dimension 0 to [idx : idx + 1] for exact per-image loss."""
    if isinstance(obj, dict):
        return {k: slice_preds_for_item(v, idx) for k, v in obj.items()}
    if isinstance(obj, tuple):
        return tuple(slice_preds_for_item(v, idx) for v in obj)
    if isinstance(obj, list):
        return [slice_preds_for_item(v, idx) for v in obj]
    if hasattr(obj, "shape") and len(obj.shape) >= 1:
        return obj[idx : idx + 1]
    return obj


def unpack_head_outputs_batch(
    preds: Any,
    detect_head: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray]:
    """Unpack batched Ultralytics eval() output into NumPy arrays across Ultralytics 8.3 & 8.4+.

    Returns:
      boxes_xyxy:    [B, A, 4]
      probs:         [B, A, nc]
      logits:        [B, A, nc]
      dfl_logits:    [B, A, 4, reg_max] or None
      anchor_levels: [A]
    """
    import torch

    decoded, raw = preds if isinstance(preds, tuple) else (preds, None)
    reg_max = int(getattr(detect_head, "reg_max", 16))
    nc = int(getattr(detect_head, "nc", decoded.shape[1] - 4))

    # Decoded boxes: [B, 4 + nc, A] -> xywh -> xyxy [B, A, 4]
    dec = decoded.detach().float().cpu().numpy()  # [B, 4 + nc, A]
    xc, yc, bw, bh = dec[:, 0], dec[:, 1], dec[:, 2], dec[:, 3]
    boxes_xyxy = np.stack(
        [xc - bw / 2.0, yc - bh / 2.0, xc + bw / 2.0, yc + bh / 2.0], axis=2
    ).astype(np.float32)
    probs = np.transpose(dec[:, 4 : 4 + nc], (0, 2, 1)).astype(np.float32)  # [B, A, nc]

    dfl_logits: np.ndarray | None = None
    logits: np.ndarray

    if isinstance(raw, dict):
        if "one2many" in raw and isinstance(raw["one2many"], dict):
            raw = raw["one2many"]
        feats = raw["feats"]
        raw_boxes = raw["boxes"].detach().float().cpu().numpy()  # [B, 4*reg_max, A]
        raw_scores = raw["scores"].detach().float().cpu().numpy()  # [B, nc, A]
        logits = np.transpose(raw_scores, (0, 2, 1)).astype(np.float32)
        if reg_max > 1:
            bsz = raw_boxes.shape[0]
            dfl_logits = (
                np.transpose(raw_boxes, (0, 2, 1))
                .reshape(bsz, -1, 4, reg_max)
                .astype(np.float32)
            )
        level_sizes = [int(f.shape[2] * f.shape[3]) for f in feats]
    elif isinstance(raw, (list, tuple)) and len(raw) > 0:
        feats = raw
        no = int(getattr(detect_head, "no", 4 * reg_max + nc))
        cat = torch.cat([xi.view(xi.shape[0], no, -1) for xi in feats], dim=2)
        cat_np = cat.detach().float().cpu().numpy()  # [B, 4*reg_max + nc, A]
        raw_boxes = cat_np[:, : 4 * reg_max]
        raw_scores = cat_np[:, 4 * reg_max : 4 * reg_max + nc]
        logits = np.transpose(raw_scores, (0, 2, 1)).astype(np.float32)
        if reg_max > 1:
            bsz = raw_boxes.shape[0]
            dfl_logits = (
                np.transpose(raw_boxes, (0, 2, 1))
                .reshape(bsz, -1, 4, reg_max)
                .astype(np.float32)
            )
        level_sizes = [int(f.shape[2] * f.shape[3]) for f in feats]
    else:
        p_clip = np.clip(probs, EPS, 1.0 - EPS)
        logits = np.log(p_clip / (1.0 - p_clip)).astype(np.float32)
        level_sizes = [boxes_xyxy.shape[1]]

    anchor_levels = np.concatenate(
        [np.full(sz, lvl, dtype=np.int32) for lvl, sz in enumerate(level_sizes)]
    )
    return boxes_xyxy, probs, logits, dfl_logits, anchor_levels


def unpack_head_outputs(
    preds: Any,
    detect_head: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray]:
    """Unpack single-image Ultralytics eval() output into numpy arrays across Ultralytics 8.3 & 8.4+."""
    boxes_b, probs_b, logits_b, dfl_b, anchor_levels = unpack_head_outputs_batch(preds, detect_head)
    return (
        boxes_b[0],
        probs_b[0],
        logits_b[0],
        dfl_b[0] if dfl_b is not None else None,
        anchor_levels,
    )


def ensure_loss_hyp(raw_model: Any) -> None:
    """Ensure raw_model.args is a SimpleNamespace with box, cls, dfl gains for v8DetectionLoss."""
    args = getattr(raw_model, "args", None)
    if isinstance(args, dict):
        ns = SimpleNamespace(**args)
    elif args is None:
        ns = SimpleNamespace()
    else:
        ns = args

    if not hasattr(ns, "box"):
        ns.box = 7.5
    if not hasattr(ns, "cls"):
        ns.cls = 0.5
    if not hasattr(ns, "dfl"):
        ns.dfl = 1.5
    raw_model.args = ns


def extract_dataset_npz(
    weights: Path,
    data_dir: Path,
    splits: list[str],
    out_npz: Path,
    imgsz: int = 640,
    batch_size: int = 32,
    workers: int = 4,
    device_str: str = "",
    use_tta: bool = True,
    with_labels: bool = True,
    ref_npz: Path | None = None,
    metrics_csv: Path | None = None,
    disable_metrics_csv: bool = False,
) -> Path:
    import torch

    # Importing torchvision registers it in sys.modules so Ultralytics uses fast CUDA
    # torchvision.ops.nms instead of falling back to pure-Python TorchNMS (~100x faster).
    try:
        import torchvision  # noqa: F401
    except ImportError:
        pass

    from ultralytics import YOLO
    from ultralytics.engine.validator import _match_iou
    from ultralytics.utils.loss import v8DetectionLoss
    from ultralytics.utils.metrics import DetMetrics, box_iou
    from ultralytics.utils.nms import non_max_suppression

    if not weights.is_file():
        raise FileNotFoundError(f"Trained YOLO weights not found: {weights}")
    if batch_size < 1:
        raise ValueError(f"--batch-size must be >= 1, got {batch_size}")

    device = torch.device(
        device_str if device_str else ("cuda:0" if torch.cuda.is_available() else "cpu")
    )

    yolo = YOLO(str(weights))
    raw_model = yolo.model.to(device).eval()
    ensure_loss_hyp(raw_model)
    criterion = v8DetectionLoss(raw_model) if with_labels else None
    detect_head = raw_model.model[-1]
    end2end = bool(getattr(detect_head, "end2end", False))

    model_names_raw = getattr(raw_model, "names", None)
    if isinstance(model_names_raw, dict):
        class_names = {int(k): str(v) for k, v in model_names_raw.items()}
    elif isinstance(model_names_raw, (list, tuple)):
        class_names = {i: str(v) for i, v in enumerate(model_names_raw)}
    else:
        nc_fallback = int(getattr(detect_head, "nc", 0))
        class_names = {i: str(i) for i in range(nc_fallback)}

    det_metrics = DetMetrics(names=class_names) if with_labels else None
    iouv = np.linspace(0.5, 0.95, 10)

    captured_neck: list[Any] = []

    def _neck_pre_hook(_module: Any, inputs: tuple[Any, ...]) -> None:
        captured_neck.clear()
        feats = inputs[0]
        if isinstance(feats, (list, tuple)):
            captured_neck.extend(feats)

    hook_handle = detect_head.register_forward_pre_hook(_neck_pre_hook)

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
        f"[extract] Model={weights.name} | device={device} | imgsz={imgsz} | "
        f"batch={batch_size} | workers={workers} | TTA={use_tta} | "
        f"labels={with_labels} | samples={len(samples)} ({splits})"
    )

    def _preprocess_sample(
        item: tuple[str, str, Path, Path],
    ) -> tuple[str, str, Path, np.ndarray, tuple[int, int], float, int, int, dict[str, float], np.ndarray, np.ndarray]:
        split, img_id, img_path, lbl_path = item
        img_rgb = load_rgb_image(img_path)
        orig_hw = (img_rgb.shape[0], img_rgb.shape[1])
        img_lb, scale, pad_left, pad_top = letterbox_numpy(img_rgb, imgsz=imgsz)
        img_feats = compute_image_complexity(img_rgb)
        if with_labels:
            gt_cls_np, gt_xywh_np = load_yolo_labels(lbl_path)
            gt_lb_xywh = transform_gt_to_letterbox(
                gt_xywh_np, orig_hw, scale, pad_left, pad_top, imgsz
            )
        else:
            gt_cls_np = np.zeros((0,), dtype=np.float32)
            gt_lb_xywh = np.zeros((0, 4), dtype=np.float32)
        return split, img_id, img_path, img_lb, orig_hw, scale, pad_left, pad_top, img_feats, gt_cls_np, gt_lb_xywh

    tabular_rows: list[dict[str, float]] = []
    emb_p3_list: list[np.ndarray] = []
    emb_p4_list: list[np.ndarray] = []
    emb_p5_list: list[np.ndarray] = []
    class_max_conf_list: list[np.ndarray] = []
    loss_total_list: list[float] = []
    loss_box_list: list[float] = []
    loss_cls_list: list[float] = []
    loss_dfl_list: list[float] = []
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
                imgs_np = np.stack([p[3] for p in prepped], axis=0)  # [B, H, W, 3]
                tensor_batch = (
                    torch.from_numpy(imgs_np)
                    .permute(0, 3, 1, 2)
                    .contiguous()
                    .to(device=device, dtype=torch.float32)
                    / 255.0
                )

                # --- Batched Forward pass (original view) ---
                preds = raw_model(tensor_batch)
                neck_orig_batch = [f.detach().float().cpu().numpy() for f in captured_neck]
                boxes_b, probs_b, logits_b, dfl_b, anchor_levels = unpack_head_outputs_batch(
                    preds, detect_head
                )

                # --- Batched Ultralytics NMS for detection metrics (when labeled) ---
                if with_labels and det_metrics is not None:
                    decoded_batch = preds[0] if isinstance(preds, tuple) else preds
                    nms_batch = non_max_suppression(
                        decoded_batch,
                        conf_thres=0.001,
                        iou_thres=0.7,
                        multi_label=True,
                        max_det=300,
                        end2end=end2end,
                    )
                else:
                    nms_batch = None

                # --- Optional batched TTA Horizontal-Flip pass ---
                if use_tta:
                    tensor_flip = torch.flip(tensor_batch, dims=[3])
                    preds_flip = raw_model(tensor_flip)
                    neck_flip_batch = [f.detach().float().cpu().numpy() for f in captured_neck]
                    f_boxes_b, f_probs_b, f_logits_b, f_dfl_b, f_levels = unpack_head_outputs_batch(
                        preds_flip, detect_head
                    )
                else:
                    neck_flip_batch = None
                    f_boxes_b = f_probs_b = f_logits_b = f_dfl_b = f_levels = None

                # --- Per-image feature extraction, exact loss, and detection matching ---
                for bi in range(cur_bs):
                    (
                        split,
                        img_id,
                        img_path,
                        _img_lb,
                        _orig_hw,
                        _scale,
                        _pad_left,
                        _pad_top,
                        img_feats,
                        gt_cls_np,
                        gt_lb_xywh,
                    ) = prepped[bi]

                    neck_orig = [arr[bi] for arr in neck_orig_batch]
                    neck_feats, neck_embs = compute_neck_features(neck_orig)
                    pred_feats, cls_max_conf, orig_bundle = extract_prediction_features(
                        boxes_xyxy=boxes_b[bi],
                        probs=probs_b[bi],
                        logits=logits_b[bi],
                        dfl_logits=dfl_b[bi] if dfl_b is not None else None,
                        anchor_levels=anchor_levels,
                        imgsz=imgsz,
                    )

                    if use_tta and neck_flip_batch is not None and f_boxes_b is not None:
                        neck_flip = [arr[bi] for arr in neck_flip_batch]
                        _, neck_embs_flip = compute_neck_features(neck_flip)
                        _, _, flip_bundle = extract_prediction_features(
                            boxes_xyxy=f_boxes_b[bi],
                            probs=f_probs_b[bi],
                            logits=f_logits_b[bi],
                            dfl_logits=f_dfl_b[bi] if f_dfl_b is not None else None,
                            anchor_levels=f_levels,
                            imgsz=imgsz,
                        )
                        tta_feats = compute_tta_consistency_features(
                            orig_bundle=orig_bundle,
                            flip_bundle=flip_bundle,
                            emb_p4_orig=neck_embs[1],
                            emb_p4_flip=neck_embs_flip[1],
                            emb_p5_orig=neck_embs[2],
                            emb_p5_flip=neck_embs_flip[2],
                            imgsz=imgsz,
                        )
                    else:
                        tta_feats = {}

                    # Ground-truth exact per-image YOLO loss (sliced from batched head outputs)
                    if with_labels and criterion is not None:
                        n_gt = int(len(gt_cls_np))
                        batch_gt = {
                            "batch_idx": torch.zeros(n_gt, dtype=torch.float32, device=device),
                            "cls": torch.from_numpy(gt_cls_np.reshape(n_gt, 1)).to(device),
                            "bboxes": torch.from_numpy(gt_lb_xywh.reshape(n_gt, 4)).to(device),
                        }
                        preds_item = preds if cur_bs == 1 else slice_preds_for_item(preds, bi)
                        _, loss_items = criterion(preds_item, batch_gt)
                        if isinstance(loss_items, dict):
                            def _get_loss(keys: tuple[str, ...]) -> float:
                                for k in keys:
                                    if k in loss_items:
                                        v = loss_items[k]
                                        return float(v.item() if hasattr(v, "item") else v)
                                return 0.0

                            l_box = _get_loss(("box", "box_loss"))
                            l_cls = _get_loss(("cls", "cls_loss"))
                            l_dfl = _get_loss(("dfl", "dfl_loss"))
                        else:
                            l_box = float(loss_items[0].item())
                            l_cls = float(loss_items[1].item())
                            l_dfl = float(loss_items[2].item())
                        l_tot = l_box + l_cls + l_dfl

                        # Detection matching for mAP50-95 / mAP50 / mAP75 / P / R / F1
                        if det_metrics is not None and nms_batch is not None:
                            nms_out = nms_batch[bi]
                            pred_boxes = nms_out[:, :4]
                            pred_conf = nms_out[:, 4].detach().cpu().numpy()
                            pred_cls_t = nms_out[:, 5]
                            pred_cls_np = pred_cls_t.detach().cpu().numpy()

                            if n_gt > 0:
                                xc = gt_lb_xywh[:, 0] * imgsz
                                yc = gt_lb_xywh[:, 1] * imgsz
                                bw = gt_lb_xywh[:, 2] * imgsz
                                bh = gt_lb_xywh[:, 3] * imgsz
                                gt_xyxy = np.stack(
                                    [xc - bw / 2.0, yc - bh / 2.0, xc + bw / 2.0, yc + bh / 2.0],
                                    axis=1,
                                ).astype(np.float32)
                                gt_boxes_t = torch.from_numpy(gt_xyxy).to(device)
                                gt_cls_t = torch.from_numpy(gt_cls_np).to(device)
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
                                    "target_cls": gt_cls_np,
                                    "target_img": np.unique(gt_cls_np),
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
                        l_box = l_cls = l_dfl = l_tot = float("nan")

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
                    loss_dfl_list.append(l_dfl)
                    num_gt_list.append(n_gt)
                    image_ids.append(img_id)
                    split_names.append(split)

                processed += cur_bs
                if processed >= next_log_at or processed == len(samples):
                    print(f"  processed {processed:5d}/{len(samples)}", flush=True)
                    while next_log_at <= processed:
                        next_log_at += log_interval
    finally:
        hook_handle.remove()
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
    dfl_ent_mean_arr = np.array([r["dfl_ent_mean"] for r in tabular_rows], dtype=np.float32)
    fam6 = compute_novelty_and_badge_features(
        emb_p4=emb_p4,
        emb_p5=emb_p5,
        splits=split_names,
        bce_ent_mean=bce_ent_mean_arr,
        dfl_ent_mean=dfl_ent_mean_arr,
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
    y_loss_dfl = np.array(loss_dfl_list, dtype=np.float32)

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

        # Feature-vs-true-loss Spearman rho correlations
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
            "loss_dfl_mean": float(np.mean(y_loss_dfl)),
            "spearman_loss_vs_img_error": spearman_loss_vs_err,
            "spearman_best_feat_rho": best_feat_rho,
            "spearman_best_feat_name": best_feat_name,
            "spearman_cls_bce_ent": _feat_spearman("cls_bce_ent_mean"),
            "spearman_dfl_ent": _feat_spearman("dfl_ent_mean"),
            "spearman_tta_loc": _feat_spearman("tta_loc_instability_mean"),
            "spearman_novelty_1nn": _feat_spearman("novelty_cos_1nn"),
            "spearman_badge_bce": _feat_spearman("badge_proxy_bce"),
        }

    metadata = {
        "created_at_utc": created_at_utc,
        "weights": str(weights.resolve()),
        "data_dir": str(data_dir.resolve()),
        "splits": splits,
        "imgsz": imgsz,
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
            "box": float(raw_model.args.box),
            "cls": float(raw_model.args.cls),
            "dfl": float(raw_model.args.dfl),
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
        y_loss_dfl=y_loss_dfl,
        num_gt_boxes=np.array(num_gt_list, dtype=np.int32),
        image_ids=np.array(image_ids),
        splits=np.array(split_names),
        metadata_json=np.array(json.dumps(metadata)),
    )

    print("\n=== Extraction Complete ===")
    print(f"Saved .npz:     {out_npz.resolve()}")
    print(f"X_tabular:      {X_tabular.shape} ({len(feature_names)} features)")
    print(f"Embeddings:     P3={emb_p3.shape}, P4={emb_p4.shape}, P5={emb_p5.shape}")
    if with_labels and eval_metrics_summary is not None:
        for sp in splits:
            m = np.array([s == sp for s in split_names])
            print(
                f"Loss [{sp:5s}]: total={np.mean(y_loss_total[m]):.4f} "
                f"(box={np.mean(y_loss_box[m]):.4f}, "
                f"cls={np.mean(y_loss_cls[m]):.4f}, "
                f"dfl={np.mean(y_loss_dfl[m]):.4f})"
            )

        em = eval_metrics_summary
        print("\n=== Model Evaluation Metrics ===")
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
            f"dfl_ent={em['spearman_dfl_ent']:.4f} | "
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
                "imgsz": imgsz,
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
        description="Extract SOTA YOLO12n Active Learning features and per-image losses into a .npz file."
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=Path("runs/training/yolo12n/weights/best.pt"),
        help="Path to trained YOLO12n weights (default: runs/training/yolo12n/weights/best.pt)",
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
        default=Path("data/al_features_trainval.npz"),
        help="Output .npz path (default: data/al_features_trainval.npz)",
    )
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size (default: 640)")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="GPU inference batch size (default: 32)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Number of CPU threads for parallel image loading/letterboxing (default: 4)",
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
            "(default: auto-logs to performances.csv when extracting labeled 'test' split; "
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

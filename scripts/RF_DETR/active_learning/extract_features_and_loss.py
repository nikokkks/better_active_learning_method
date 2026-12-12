#!/usr/bin/env python3
"""Extract RF-DETR-native Active Learning features and exact per-image losses to a .npz file.

Extracts 8 strictly label-free feature families tailored specifically to RF-DETR's architecture
(DINOv2 windowed backbone + MultiScaleProjector + Two-Stage Encoder Proposals + Deformable
Transformer Decoder + Hungarian Bipartite Matching + Multi-Stage IA-BCE / L1 / GIoU SetCriterion),
along with exact per-image RF-DETR losses (`total`, `box` [L1], `cls` [IA-BCE], `giou` [GIoU]).

Feature families extracted per image:
  1. Multi-scale DINOv2 Encoder & Projector Neck maps (P3/P4/P5): GAP+GMP embeddings & energy stats
  2. Exact Multi-Stage IA-BCE Focal Energy, Surprisal (-log p) & Analytical Expected Loss
     (covers enc_outputs, aux_outputs, and final layer; normalized by soft object count)
  3. Native Multi-Stage L1 (cxcywh) + GIoU + Coordinate Refinement Uncertainty
     (direct proxies for SetCriterion's 5*L1 + 2*GIoU box losses across enc/aux/final)
  4. UQ-DETR Query Spectrum & Cal-DETR Cross-Layer Variance
     (fg-vs-bg separation gap, score tail mass/entropy, enc->final confidence trajectory & class flips)
  5. TTA Horizontal-Flip Bipartite Hungarian + L1 + GIoU + Encoder-Stage Consistency
     (optimal 1-to-1 assignment using RF-DETR cost weights on both final & enc_outputs)
  6. Internal Decoder Query Embeddings (hs), Deformable Cross-Attention & DINOv2 Unexplained Saliency
     (hs norm/drift/crowding, MSDeformAttn entropy & head offset spread, false-negative DINOv2 saliency)
  7. Hungarian Query Competition, Crowding, Scale/Truncation Geometry & Intrinsic Image Complexity
  8. Dual Latent-Space Novelty (DINOv2/Neck + Object-Centric Decoder Query `hs` k-NN) & BADGE Proxies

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
    from scipy.optimize import linear_sum_assignment as _scipy_linear_sum_assignment
except ImportError:
    _scipy_linear_sum_assignment = None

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
# Pure-NumPy image, geometry & matching helpers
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
    """Intrinsic image statistics (aspect ratio, brightness, contrast, sharpness, edges)."""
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


def paired_giou_numpy(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute element-wise [N] GIoU between two aligned arrays of xyxy boxes."""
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
    iou = inter / np.maximum(union, EPS)

    cx1 = np.minimum(boxes_a[:, 0], boxes_b[:, 0])
    cy1 = np.minimum(boxes_a[:, 1], boxes_b[:, 1])
    cx2 = np.maximum(boxes_a[:, 2], boxes_b[:, 2])
    cy2 = np.maximum(boxes_a[:, 3], boxes_b[:, 3])
    c_area = np.maximum(0.0, cx2 - cx1) * np.maximum(0.0, cy2 - cy1)
    return (iou - (c_area - union) / np.maximum(c_area, EPS)).astype(np.float32)


def pairwise_giou_numpy(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute [Na, Nb] GIoU matrix between xyxy boxes."""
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
    iou = inter / np.maximum(union, EPS)

    cx1 = np.minimum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    cy1 = np.minimum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    cx2 = np.maximum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    cy2 = np.maximum(boxes_a[:, None, 3], boxes_b[None, :, 3])
    c_area = np.maximum(0.0, cx2 - cx1) * np.maximum(0.0, cy2 - cy1)
    return (iou - (c_area - union) / np.maximum(c_area, EPS)).astype(np.float32)


def solve_bipartite_assignment(cost_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Solve minimum-cost 1-to-1 assignment (exact Hungarian via scipy, greedy fallback)."""
    if _scipy_linear_sum_assignment is not None:
        return _scipy_linear_sum_assignment(cost_mat)

    n_rows, n_cols = cost_mat.shape
    used_r: set[int] = set()
    used_c: set[int] = set()
    rows: list[int] = []
    cols: list[int] = []
    for flat_i in np.argsort(cost_mat.ravel()):
        r = int(flat_i // n_cols)
        c = int(flat_i % n_cols)
        if r in used_r or c in used_c:
            continue
        used_r.add(r)
        used_c.add(c)
        rows.append(r)
        cols.append(c)
        if len(rows) == min(n_rows, n_cols):
            break
    return np.array(rows, dtype=np.int64), np.array(cols, dtype=np.int64)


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


def neg_focal_energy(probs: np.ndarray) -> np.ndarray:
    """Exact RF-DETR IA-BCE negative focal term: -p^2 * log(1 - p) (gamma=2)."""
    p = np.clip(probs, EPS, 1.0 - 1e-6)
    return (-(p * p) * np.log(1.0 - p)).astype(np.float32)


def weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
    """Confidence-weighted mean with safe fallback to unweighted mean."""
    if values.size == 0:
        return 0.0
    w_sum = float(np.sum(weights))
    if w_sum <= EPS:
        return float(np.mean(values))
    return float(np.sum(values * weights) / w_sum)


def _cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < EPS or nb < EPS:
        return 0.0
    return float(1.0 - np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))


# ---------------------------------------------------------------------------
# RF-DETR-native feature family extractors
# ---------------------------------------------------------------------------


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

        if idx == 1:
            features[f"neck_{tag}_ch_entropy"] = ch_ent
        elif idx == 2:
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


def _dino_roi_pool(dino_map: np.ndarray, box_xyxy: np.ndarray, imgsz: int) -> np.ndarray:
    """Mean-pool [C, H, W] DINOv2 feature map inside a single pixel box [x1, y1, x2, y2]."""
    ch, hh, ww = dino_map.shape
    x1 = int(np.clip(math.floor(float(box_xyxy[0]) / imgsz * ww), 0, ww - 1))
    y1 = int(np.clip(math.floor(float(box_xyxy[1]) / imgsz * hh), 0, hh - 1))
    x2 = int(np.clip(math.ceil(float(box_xyxy[2]) / imgsz * ww), x1 + 1, ww))
    y2 = int(np.clip(math.ceil(float(box_xyxy[3]) / imgsz * hh), y1 + 1, hh))
    patch = dino_map[:, y1:y2, x1:x2]
    if patch.size == 0:
        return np.mean(dino_map.reshape(ch, -1), axis=1).astype(np.float32)
    return np.mean(patch.reshape(ch, -1), axis=1).astype(np.float32)


def _largest_connected_blob_frac(mask: np.ndarray) -> float:
    """Return area fraction of the largest 4-connected True component in a small 2D bool mask."""
    hh, ww = mask.shape
    if not np.any(mask):
        return 0.0
    visited = np.zeros_like(mask, dtype=bool)
    max_sz = 0
    ys, xs = np.where(mask)
    for sy, sx in zip(ys.tolist(), xs.tolist()):
        if visited[sy, sx]:
            continue
        stack = [(sy, sx)]
        visited[sy, sx] = True
        sz = 0
        while stack:
            cy, cx = stack.pop()
            sz += 1
            for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                if 0 <= ny < hh and 0 <= nx < ww and mask[ny, nx] and not visited[ny, nx]:
                    visited[ny, nx] = True
                    stack.append((ny, nx))
        if sz > max_sz:
            max_sz = sz
    return float(max_sz / max(hh * ww, 1))


def _compute_tta_stage_consistency(
    b_xy_o: np.ndarray,
    b_cx_o: np.ndarray,
    p_o: np.ndarray,
    l_o: np.ndarray,
    b_xy_f: np.ndarray,
    b_cx_f: np.ndarray,
    p_f: np.ndarray,
    l_f: np.ndarray,
    imgsz: int,
    prefix: str,
    conf_thresh: float = 0.15,
    match_iou_thresh: float = 0.25,
    include_legacy_iou: bool = False,
    unflip_x: bool = True,
    unscale_factor: float | None = None,
) -> dict[str, float]:
    """Bipartite Hungarian TTA consistency mirroring RF-DETR's 5*L1 + 2*(1-GIoU) + 2*cls_L1 cost."""
    out: dict[str, float] = {}
    so = p_o.max(axis=1)
    sf = p_f.max(axis=1)

    io = np.where(so >= conf_thresh)[0]
    if io.size > 100:
        io = io[np.argsort(-so[io])[:100]]
    if io.size:
        io = io[nms_numpy(b_xy_o[io], so[io], iou_thresh=0.55)]

    if_ = np.where(sf >= conf_thresh)[0]
    if if_.size > 100:
        if_ = if_[np.argsort(-sf[if_])[:100]]
    if if_.size:
        if_ = if_[nms_numpy(b_xy_f[if_], sf[if_], iou_thresh=0.55)]

    bo_xy, bo_cx, po, lo, sco = b_xy_o[io], b_cx_o[io], p_o[io], l_o[io], so[io]
    bf_xy, bf_cx, pf, lf, scf = (
        b_xy_f[if_].copy(),
        b_cx_f[if_].copy(),
        p_f[if_],
        l_f[if_],
        sf[if_],
    )

    if len(bf_xy) > 0:
        if unflip_x:
            x1_old = bf_xy[:, 0].copy()
            x2_old = bf_xy[:, 2].copy()
            bf_xy[:, 0] = float(imgsz) - x2_old
            bf_xy[:, 2] = float(imgsz) - x1_old
            bf_cx[:, 0] = 1.0 - bf_cx[:, 0]
        if unscale_factor is not None and 0.0 < unscale_factor < 1.0:
            # Invert centered downscale + zero-pad back into original [0, 1] / [0, imgsz] coordinates
            pad_px = 0.5 * (1.0 - unscale_factor) * float(imgsz)
            bf_xy = np.clip((bf_xy - pad_px) / unscale_factor, 0.0, float(imgsz))
            pad_norm = 0.5 * (1.0 - unscale_factor)
            bf_cx[:, 0] = np.clip((bf_cx[:, 0] - pad_norm) / unscale_factor, 0.0, 1.0)
            bf_cx[:, 1] = np.clip((bf_cx[:, 1] - pad_norm) / unscale_factor, 0.0, 1.0)
            bf_cx[:, 2] = np.clip(bf_cx[:, 2] / unscale_factor, 0.0, 1.0)
            bf_cx[:, 3] = np.clip(bf_cx[:, 3] / unscale_factor, 0.0, 1.0)

    no, nf = len(bo_xy), len(bf_xy)
    if no == 0 and nf == 0:
        out[f"{prefix}_box_l1_cw"] = 0.0
        out[f"{prefix}_giou_instab_cw"] = 0.0
        out[f"{prefix}_hungarian_cost_mean"] = 0.0
        out[f"{prefix}_hungarian_cost_max"] = 0.0
        out[f"{prefix}_unmatched_prob_sum"] = 0.0
        out[f"{prefix}_unmatched_prob_max"] = 0.0
        out[f"{prefix}_logit_l1_mean"] = 0.0
        out[f"{prefix}_top1_cls_flip"] = 0.0
        if include_legacy_iou:
            out["tta_loc_instability_mean"] = 0.0
            out["tta_loc_instability_max"] = 0.0
            out["tta_cls_l1_mean"] = 0.0
        return out

    if no == 0 or nf == 0:
        unm = sco if no > 0 else scf
        out[f"{prefix}_box_l1_cw"] = 0.5
        out[f"{prefix}_giou_instab_cw"] = 1.0
        out[f"{prefix}_hungarian_cost_mean"] = 4.5
        out[f"{prefix}_hungarian_cost_max"] = 4.5
        out[f"{prefix}_unmatched_prob_sum"] = float(np.sum(unm))
        out[f"{prefix}_unmatched_prob_max"] = float(np.max(unm))
        out[f"{prefix}_logit_l1_mean"] = 2.0
        out[f"{prefix}_top1_cls_flip"] = 1.0
        if include_legacy_iou:
            out["tta_loc_instability_mean"] = 1.0
            out["tta_loc_instability_max"] = 1.0
            out["tta_cls_l1_mean"] = 0.0
        return out

    l1_mat = np.sum(np.abs(bo_cx[:, None, :] - bf_cx[None, :, :]), axis=-1)
    giou_mat = pairwise_giou_numpy(bo_xy, bf_xy)
    cls_l1_mat = np.sum(np.abs(po[:, None, :] - pf[None, :, :]), axis=-1)
    cost_mat = 5.0 * l1_mat + 2.0 * (1.0 - giou_mat) + 2.0 * cls_l1_mat

    row_ind, col_ind = solve_bipartite_assignment(cost_mat)
    iou_mat = pairwise_iou_numpy(bo_xy, bf_xy)
    valid = iou_mat[row_ind, col_ind] >= match_iou_thresh
    m_r, m_c = row_ind[valid], col_ind[valid]

    mo_m = np.zeros(no, dtype=bool)
    mf_m = np.zeros(nf, dtype=bool)
    mo_m[m_r] = True
    mf_m[m_c] = True
    unm = np.concatenate([sco[~mo_m], scf[~mf_m]])
    out[f"{prefix}_unmatched_prob_sum"] = float(np.sum(unm))
    out[f"{prefix}_unmatched_prob_max"] = float(np.max(unm)) if unm.size else 0.0

    # Did the highest-confidence object flip its top-1 predicted class (or disappear)?
    top_o_i = int(np.argmax(sco))
    match_for_top = np.where(m_r == top_o_i)[0]
    if match_for_top.size > 0:
        mc_top = int(m_c[int(match_for_top[0])])
        top1_flip = float(int(np.argmax(po[top_o_i])) != int(np.argmax(pf[mc_top])))
    else:
        top1_flip = 1.0
    out[f"{prefix}_top1_cls_flip"] = top1_flip

    if len(m_r) > 0:
        m_l1 = l1_mat[m_r, m_c]
        m_giou_u = 1.0 - giou_mat[m_r, m_c]
        m_iou_u = 1.0 - iou_mat[m_r, m_c]
        m_cost = cost_mat[m_r, m_c]
        m_w = 0.5 * (sco[m_r] + scf[m_c])
        top_c = po[m_r].argmax(axis=1)
        m_logit_diff = np.abs(lo[m_r, top_c] - lf[m_c, top_c])

        out[f"{prefix}_box_l1_cw"] = weighted_mean(m_l1, m_w)
        out[f"{prefix}_giou_instab_cw"] = weighted_mean(m_giou_u, m_w)
        out[f"{prefix}_hungarian_cost_mean"] = weighted_mean(m_cost, m_w)
        out[f"{prefix}_hungarian_cost_max"] = float(np.max(m_cost))
        out[f"{prefix}_logit_l1_mean"] = weighted_mean(m_logit_diff, m_w)
        if include_legacy_iou:
            out["tta_loc_instability_mean"] = float(np.mean(m_iou_u))
            out["tta_loc_instability_max"] = float(np.max(m_iou_u))
            out["tta_cls_l1_mean"] = float(np.mean(np.mean(np.abs(po[m_r] - pf[m_c]), axis=1)))
    else:
        out[f"{prefix}_box_l1_cw"] = 0.5
        out[f"{prefix}_giou_instab_cw"] = 1.0
        out[f"{prefix}_hungarian_cost_mean"] = 4.5
        out[f"{prefix}_hungarian_cost_max"] = 4.5
        out[f"{prefix}_logit_l1_mean"] = 2.0
        if include_legacy_iou:
            out["tta_loc_instability_mean"] = 1.0
            out["tta_loc_instability_max"] = 1.0
            out["tta_cls_l1_mean"] = 0.0

    return out


def extract_rfdetr_image_features(
    stage_boxes_xyxy: list[np.ndarray],
    stage_boxes_cxcywh: list[np.ndarray],
    stage_probs: list[np.ndarray],
    stage_logits: list[np.ndarray],
    hs_layers: np.ndarray | None,
    ca_attn_ent: np.ndarray | None,
    ca_offset_norm: np.ndarray | None,
    ca_offset_head_std: np.ndarray | None,
    dino_deep_map: np.ndarray,
    neck_feats: dict[str, float],
    img_feats: dict[str, float],
    imgsz: int,
    hs_dim: int,
    flip_stage_boxes_xyxy: list[np.ndarray] | None = None,
    flip_stage_boxes_cxcywh: list[np.ndarray] | None = None,
    flip_stage_probs: list[np.ndarray] | None = None,
    flip_stage_logits: list[np.ndarray] | None = None,
    scale_stage_boxes_xyxy: list[np.ndarray] | None = None,
    scale_stage_boxes_cxcywh: list[np.ndarray] | None = None,
    scale_stage_probs: list[np.ndarray] | None = None,
    scale_stage_logits: list[np.ndarray] | None = None,
    scale_tta_factor: float = 0.85,
    emb_p4_orig: np.ndarray | None = None,
    emb_p4_flip: np.ndarray | None = None,
    emb_p5_orig: np.ndarray | None = None,
    emb_p5_flip: np.ndarray | None = None,
) -> tuple[dict[str, float], np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Compute RF-DETR-native tabular features (Families 2-7) + embeddings for Family 8."""
    feats: dict[str, float] = {}
    n_stages = len(stage_probs)
    final_boxes_xyxy = stage_boxes_xyxy[-1]
    final_boxes_cxcywh = stage_boxes_cxcywh[-1]
    final_probs = stage_probs[-1]
    final_logits = stage_logits[-1]
    nc = final_probs.shape[1]

    max_p_final = final_probs.max(axis=1)
    top1_c_final = final_probs.argmax(axis=1)
    class_max_conf = final_probs.max(axis=0).astype(np.float32)

    # Candidate clustering (NMS groups competing/duplicate DETR queries on the same object)
    cand_idx = np.where(max_p_final >= 0.05)[0]
    if cand_idx.size > 300:
        cand_idx = cand_idx[np.argsort(-max_p_final[cand_idx])[:300]]
    keep_local = nms_numpy(final_boxes_xyxy[cand_idx], max_p_final[cand_idx], iou_thresh=0.55)
    kept_idx = cand_idx[keep_local]

    kept_scores = max_p_final[kept_idx]
    kept_boxes_xyxy = final_boxes_xyxy[kept_idx]
    kept_boxes_cxcywh = final_boxes_cxcywh[kept_idx]
    kept_probs = final_probs[kept_idx]
    kept_logits = final_logits[kept_idx]

    # Confident foreground focus set (conf >= 0.25, fallback to top-1 query)
    fg_idx = kept_idx[kept_scores >= 0.25]
    if fg_idx.size == 0:
        fg_idx = np.array([int(np.argmax(max_p_final))], dtype=np.int64)
    fg_w = max_p_final[fg_idx]

    # Soft expected object count (SetCriterion normalizes all loss terms by num_boxes)
    soft_n_obj = float(np.sum(kept_scores))
    n_obj_est = max(1.0, soft_n_obj)
    n_005 = int(np.sum(kept_scores >= 0.05))
    n_010 = int(np.sum(kept_scores >= 0.10))
    n_025 = int(np.sum(kept_scores >= 0.25))
    n_050 = int(np.sum(kept_scores >= 0.50))
    n_ambig = int(np.sum((kept_scores >= 0.05) & (kept_scores < 0.25)))

    feats["rf_soft_obj_count"] = soft_n_obj
    feats["rf_inv_soft_obj_count"] = 1.0 / n_obj_est
    feats["n_det_005"] = float(n_005)
    feats["n_det_010"] = float(n_010)
    feats["n_det_025"] = float(n_025)
    feats["n_det_050"] = float(n_050)
    feats["ratio_ambig_to_conf"] = float(n_ambig / (n_050 + 1.0))

    # =========================================================================
    # FAMILY 2: Multi-Stage IA-BCE Focal Energy, Surprisal (-log p) & Expected Loss
    # =========================================================================
    total_neg_focal_all = 0.0
    total_dup_focal_all = 0.0
    total_rival_cls_focal_all = 0.0
    total_expected_iabce_all = 0.0
    total_fg_surprisal_all = 0.0
    stage_logit_margins: list[float] = []
    stage_fg_probs: list[float] = []
    stage_fg_min_probs: list[float] = []
    stage_max_probs: list[float] = []

    for s_i in range(n_stages):
        sp = stage_probs[s_i]
        sl = stage_logits[s_i]
        sb = stage_boxes_xyxy[s_i]
        s_max_p = sp.max(axis=1)
        s_top1_c = sp.argmax(axis=1)

        f_neg_mat = neg_focal_energy(sp)
        f_neg_sum = float(np.sum(f_neg_mat))
        total_neg_focal_all += f_neg_sum

        s_cand = np.where(s_max_p >= 0.05)[0]
        if s_cand.size > 300:
            s_cand = s_cand[np.argsort(-s_max_p[s_cand])[:300]]
        s_keep = (
            s_cand[nms_numpy(sb[s_cand], s_max_p[s_cand], iou_thresh=0.55)]
            if s_cand.size
            else np.zeros((0,), dtype=np.int64)
        )
        s_kept_mask = np.zeros(len(sp), dtype=bool)
        s_kept_mask[s_keep] = True

        # Non-kept queries are guaranteed Hungarian 1-to-1 unmatched negatives
        f_dup_sum = float(np.sum(f_neg_mat[~s_kept_mask]))
        total_dup_focal_all += f_dup_sum

        if s_keep.size > 0:
            row_tot = np.sum(f_neg_mat[s_keep], axis=1)
            row_top1 = f_neg_mat[s_keep, s_top1_c[s_keep]]
            f_rival = float(np.sum(row_tot - row_top1))

            pk = np.clip(s_max_p[s_keep], EPS, 1.0 - 1e-6)
            if s_i < n_stages - 1:
                est_iou = np.clip(paired_iou_numpy(sb[s_keep], final_boxes_xyxy[s_keep]), 0.1, 0.99)
            elif n_stages >= 2:
                est_iou = np.clip(
                    paired_iou_numpy(sb[s_keep], stage_boxes_xyxy[0][s_keep]), 0.1, 0.99
                )
            else:
                est_iou = np.full_like(pk, 0.8)
            t_q = np.clip((pk**0.25) * (est_iou**0.75), 0.01, 0.999)
            l_pos = -(t_q * np.log(pk) + (1.0 - t_q) * np.log(1.0 - pk))
            l_neg = -(pk * pk) * np.log(1.0 - pk)
            exp_kept_top1 = float(np.sum(pk * l_pos + (1.0 - pk) * l_neg))
        else:
            f_rival = 0.0
            exp_kept_top1 = 0.0

        total_rival_cls_focal_all += f_rival
        s_exp_iabce = (exp_kept_top1 + f_dup_sum + f_rival) / n_obj_est
        total_expected_iabce_all += s_exp_iabce

        fg_p_clip = np.clip(s_max_p[fg_idx], 1e-4, 1.0)
        fg_surp = -np.log(fg_p_clip)
        s_fg_surp_mean = float(np.mean(fg_surp))
        total_fg_surprisal_all += s_fg_surp_mean

        sl_fg_sorted = np.sort(sl[fg_idx], axis=1)
        s_margin = sl_fg_sorted[:, -1] - (sl_fg_sorted[:, -2] if nc >= 2 else 0.0)
        stage_logit_margins.append(weighted_mean(s_margin, fg_w))
        stage_fg_probs.append(weighted_mean(s_max_p[fg_idx], fg_w))
        stage_fg_min_probs.append(float(np.min(s_max_p[fg_idx])))
        stage_max_probs.append(float(np.max(s_max_p)))

        if s_i == 0 and n_stages >= 2:
            feats["rf_enc_neg_focal_per_obj"] = f_neg_sum / n_obj_est
            feats["rf_enc_dup_focal_per_obj"] = f_dup_sum / n_obj_est
            feats["rf_enc_exp_iabce"] = s_exp_iabce
            feats["rf_enc_fg_prob_mean"] = weighted_mean(s_max_p[fg_idx], fg_w)
            feats["rf_enc_fg_surprisal_mean"] = s_fg_surp_mean
            feats["rf_enc_fg_logit_margin"] = weighted_mean(s_margin, fg_w)
        elif s_i == n_stages - 1:
            feats["rf_final_neg_focal_per_obj"] = f_neg_sum / n_obj_est
            feats["rf_final_dup_focal_per_obj"] = f_dup_sum / n_obj_est
            feats["rf_final_rival_cls_focal_per_obj"] = f_rival / n_obj_est
            feats["rf_final_exp_iabce"] = s_exp_iabce
            feats["rf_final_fg_prob_mean"] = weighted_mean(s_max_p[fg_idx], fg_w)
            feats["rf_final_fg_prob_min"] = float(np.min(s_max_p[fg_idx]))
            feats["rf_final_fg_surprisal_mean"] = s_fg_surp_mean
            feats["rf_final_fg_surprisal_max"] = float(np.max(fg_surp))
            feats["rf_final_fg_logit_margin"] = weighted_mean(s_margin, fg_w)

    if n_stages < 2:
        for k in (
            "rf_enc_neg_focal_per_obj",
            "rf_enc_dup_focal_per_obj",
            "rf_enc_exp_iabce",
            "rf_enc_fg_prob_mean",
            "rf_enc_fg_surprisal_mean",
            "rf_enc_fg_logit_margin",
        ):
            feats[k] = 0.0

    feats["rf_all_stages_neg_focal_per_obj"] = total_neg_focal_all / n_obj_est
    feats["rf_all_stages_dup_focal_per_obj"] = total_dup_focal_all / n_obj_est
    feats["rf_all_stages_rival_cls_focal_per_obj"] = total_rival_cls_focal_all / n_obj_est
    feats["rf_all_stages_exp_iabce"] = total_expected_iabce_all
    feats["rf_all_stages_fg_surprisal_sum"] = total_fg_surprisal_all
    feats["rf_all_stages_fg_prob_mean"] = float(np.mean(stage_fg_probs))
    feats["rf_all_stages_fg_min_prob_mean"] = float(np.mean(stage_fg_min_probs))
    feats["rf_all_stages_fg_logit_margin_mean"] = float(np.mean(stage_logit_margins))
    feats["rf_all_stages_max_prob_mean"] = float(np.mean(stage_max_probs))

    # Final-stage pre-NMS & confidence-weighted classification uncertainty
    feats["prenms_max_prob"] = float(np.max(max_p_final)) if max_p_final.size else 0.0
    feats["prenms_gray_zone_count"] = float(np.sum((max_p_final >= 0.05) & (max_p_final <= 0.35)))
    top10_idx = np.argsort(-max_p_final)[: min(10, len(max_p_final))]
    p10 = np.clip(final_probs[top10_idx], EPS, 1.0 - EPS)
    feats["prenms_top10_bce_entropy_mean"] = float(
        np.mean(-np.sum(p10 * np.log(p10) + (1.0 - p10) * np.log(1.0 - p10), axis=1))
    )

    if kept_idx.size > 0:
        kp_clip = np.clip(kept_probs, EPS, 1.0 - EPS)
        bce_k = -np.sum(
            kp_clip * np.log(kp_clip) + (1.0 - kp_clip) * np.log(1.0 - kp_clip), axis=1
        )
        kp_s = np.sort(kept_probs, axis=1)
        marg_k = 1.0 - (kp_s[:, -1] - (kp_s[:, -2] if nc >= 2 else 0.0))
        kl_s = np.sort(kept_logits, axis=1)
        lmarg_k = kl_s[:, -1] - (kl_s[:, -2] if nc >= 2 else 0.0)
        top3_bce = np.sort(bce_k)[-min(3, bce_k.size) :]

        feats["cls_bce_ent_mean"] = float(np.mean(bce_k))
        feats["cls_bce_ent_max"] = float(np.max(bce_k))
        feats["cls_bce_ent_sum"] = float(np.sum(bce_k))
        feats["cls_bce_ent_top3_mean"] = float(np.mean(top3_bce))
        feats["cls_logit_margin_mean"] = float(np.mean(lmarg_k))
        feats["cls_logit_margin_min"] = float(np.min(lmarg_k))
        feats["rf_cw_cls_bce_ent"] = weighted_mean(bce_k, kept_scores)
        feats["rf_cw_cls_margin_unc"] = weighted_mean(marg_k, kept_scores)
        feats["rf_cw_cls_logit_margin"] = weighted_mean(lmarg_k, kept_scores)
        feats["rf_cw_cls_least_conf"] = weighted_mean(1.0 - kept_scores, kept_scores)
    else:
        for k in (
            "cls_bce_ent_mean",
            "cls_bce_ent_max",
            "cls_bce_ent_sum",
            "cls_bce_ent_top3_mean",
            "cls_logit_margin_mean",
            "cls_logit_margin_min",
            "rf_cw_cls_bce_ent",
            "rf_cw_cls_logit_margin",
        ):
            feats[k] = 0.0
        feats["rf_cw_cls_margin_unc"] = 1.0
        feats["rf_cw_cls_least_conf"] = 1.0

    # =========================================================================
    # FAMILY 3: Native Multi-Stage L1 (cxcywh) + GIoU + Coordinate Refinement
    # =========================================================================
    if n_stages >= 2:
        l1_drifts = [
            np.sum(np.abs(sb - final_boxes_cxcywh), axis=-1) for sb in stage_boxes_cxcywh[:-1]
        ]
        l1_enc_final = l1_drifts[0]
        l1_last_step = l1_drifts[-1]
        l1_sum_stages = np.sum(np.stack(l1_drifts, axis=0), axis=0)
        l1_path = np.sum(
            np.stack(
                [
                    np.sum(np.abs(stage_boxes_cxcywh[i + 1] - stage_boxes_cxcywh[i]), axis=-1)
                    for i in range(n_stages - 1)
                ],
                axis=0,
            ),
            axis=0,
        )
        diff_ef = np.abs(stage_boxes_cxcywh[0] - final_boxes_cxcywh)
        l1_center_ef = diff_ef[:, 0] + diff_ef[:, 1]
        l1_size_ef = diff_ef[:, 2] + diff_ef[:, 3]

        giou_drifts = [1.0 - paired_giou_numpy(sb, final_boxes_xyxy) for sb in stage_boxes_xyxy[:-1]]
        giou_enc_final = giou_drifts[0]
        giou_last_step = giou_drifts[-1]
        giou_sum_stages = np.sum(np.stack(giou_drifts, axis=0), axis=0)

        iou_drifts = [1.0 - paired_iou_numpy(sb, final_boxes_xyxy) for sb in stage_boxes_xyxy[:-1]]
        iou_unc = np.mean(np.stack(iou_drifts, axis=0), axis=0)

        norm_stages = np.stack([b / float(max(imgsz, 1)) for b in stage_boxes_xyxy], axis=0)
        edge_var = np.var(norm_stages, axis=0)
        edge_std = np.sqrt(np.maximum(edge_var, 0.0))
        coord_var = np.mean(edge_var, axis=-1) * 100.0
        edge_asym = np.max(edge_std, axis=-1) - np.min(edge_std, axis=-1)

        feats["rf_l1_sum_stages_fg_mean"] = weighted_mean(l1_sum_stages[fg_idx], fg_w)
        feats["rf_l1_enc_final_fg_mean"] = weighted_mean(l1_enc_final[fg_idx], fg_w)
        feats["rf_l1_path_fg_mean"] = weighted_mean(l1_path[fg_idx], fg_w)
        feats["rf_giou_sum_stages_fg_mean"] = weighted_mean(giou_sum_stages[fg_idx], fg_w)
        feats["rf_giou_enc_final_fg_mean"] = weighted_mean(giou_enc_final[fg_idx], fg_w)

        if kept_idx.size > 0:
            feats["loc_iou_unc_mean"] = float(np.mean(iou_unc[kept_idx]))
            feats["loc_iou_unc_max"] = float(np.max(iou_unc[kept_idx]))
            feats["loc_var_mean"] = float(np.mean(coord_var[kept_idx]))
            feats["loc_var_q75"] = float(np.percentile(coord_var[kept_idx], 75))
            feats["loc_edge_asym_mean"] = float(np.mean(edge_asym[kept_idx]))
            feats["rf_l1_sum_stages_cw"] = weighted_mean(l1_sum_stages[kept_idx], kept_scores)
            feats["rf_l1_enc_final_cw"] = weighted_mean(l1_enc_final[kept_idx], kept_scores)
            feats["rf_l1_last_step_cw"] = weighted_mean(l1_last_step[kept_idx], kept_scores)
            feats["rf_l1_path_cw"] = weighted_mean(l1_path[kept_idx], kept_scores)
            feats["rf_l1_center_ef_cw"] = weighted_mean(l1_center_ef[kept_idx], kept_scores)
            feats["rf_l1_size_ef_cw"] = weighted_mean(l1_size_ef[kept_idx], kept_scores)
            feats["rf_l1_enc_final_kept_max"] = float(np.max(l1_enc_final[kept_idx]))
            feats["rf_giou_sum_stages_cw"] = weighted_mean(giou_sum_stages[kept_idx], kept_scores)
            feats["rf_giou_enc_final_cw"] = weighted_mean(giou_enc_final[kept_idx], kept_scores)
            feats["rf_giou_last_step_cw"] = weighted_mean(giou_last_step[kept_idx], kept_scores)
            feats["rf_giou_enc_final_kept_max"] = float(np.max(giou_enc_final[kept_idx]))
        else:
            for k in (
                "loc_iou_unc_mean",
                "loc_iou_unc_max",
                "loc_var_mean",
                "loc_var_q75",
                "loc_edge_asym_mean",
                "rf_l1_sum_stages_cw",
                "rf_l1_enc_final_cw",
                "rf_l1_last_step_cw",
                "rf_l1_path_cw",
                "rf_l1_center_ef_cw",
                "rf_l1_size_ef_cw",
                "rf_l1_enc_final_kept_max",
                "rf_giou_sum_stages_cw",
                "rf_giou_enc_final_cw",
                "rf_giou_last_step_cw",
                "rf_giou_enc_final_kept_max",
            ):
                feats[k] = 0.0
    else:
        for k in (
            "rf_l1_sum_stages_fg_mean",
            "rf_l1_enc_final_fg_mean",
            "rf_l1_path_fg_mean",
            "rf_giou_sum_stages_fg_mean",
            "rf_giou_enc_final_fg_mean",
            "loc_iou_unc_mean",
            "loc_iou_unc_max",
            "loc_var_mean",
            "loc_var_q75",
            "loc_edge_asym_mean",
            "rf_l1_sum_stages_cw",
            "rf_l1_enc_final_cw",
            "rf_l1_last_step_cw",
            "rf_l1_path_cw",
            "rf_l1_center_ef_cw",
            "rf_l1_size_ef_cw",
            "rf_l1_enc_final_kept_max",
            "rf_giou_sum_stages_cw",
            "rf_giou_enc_final_cw",
            "rf_giou_last_step_cw",
            "rf_giou_enc_final_kept_max",
        ):
            feats[k] = 0.0

    # =========================================================================
    # FAMILY 4: UQ-DETR Query Spectrum & Cal-DETR Cross-Layer Variance
    # =========================================================================
    sorted_scores = np.sort(max_p_final)[::-1]
    k_fg_cap = int(min(max(1, n_025), max(1, len(sorted_scores) - 1)))
    fg_mean_s = float(np.mean(sorted_scores[:k_fg_cap]))
    bg_slice = sorted_scores[k_fg_cap : min(k_fg_cap + 10, len(sorted_scores))]
    bg_top10_s = float(np.mean(bg_slice)) if bg_slice.size else 0.0
    feats["uq_fg_bg_gap"] = fg_mean_s - bg_top10_s
    feats["uq_tail_mass_after_fg"] = float(
        np.sum(sorted_scores[k_fg_cap : min(k_fg_cap + 40, len(sorted_scores))])
    )
    s50 = sorted_scores[: min(50, len(sorted_scores))]
    s50_p = s50 / max(float(np.sum(s50)), EPS)
    feats["uq_top50_score_entropy"] = float(-np.sum(s50_p * np.log(np.clip(s50_p, EPS, 1.0))))
    s20 = sorted_scores[: min(20, len(sorted_scores))]
    if s20.size >= 2:
        drops = (s20[:-1] - s20[1:]) / np.maximum(s20[:-1], 0.05)
        feats["uq_max_score_drop_ratio"] = float(np.max(drops))
    else:
        feats["uq_max_score_drop_ratio"] = 0.0
    feats["uq_score_rank2"] = float(sorted_scores[1]) if len(sorted_scores) > 1 else 0.0
    feats["uq_score_rank5"] = float(sorted_scores[4]) if len(sorted_scores) > 4 else 0.0

    if n_stages >= 2:
        enc_max_p = stage_probs[0].max(axis=1)
        enc_top1_c = stage_probs[0].argmax(axis=1)
        feats["uq_conf_gain_enc_to_final"] = weighted_mean(
            max_p_final[fg_idx] - enc_max_p[fg_idx], fg_w
        )
        dropped = np.maximum(0.0, enc_max_p - max_p_final)
        feats["uq_enc_dropped_mass"] = float(np.sum(dropped))
        feats["uq_enc_dropped_max"] = float(np.max(dropped))

        q_arange = np.arange(len(final_logits))
        stage_top1_logits = np.stack([sl[q_arange, top1_c_final] for sl in stage_logits], axis=0)
        stage_top1_probs = np.stack([sp[q_arange, top1_c_final] for sp in stage_probs], axis=0)
        cal_logit_var = np.var(stage_top1_logits, axis=0)
        cal_prob_var = np.var(stage_top1_probs, axis=0)
        feats["cal_logit_var_fg_mean"] = weighted_mean(cal_logit_var[fg_idx], fg_w)
        feats["cal_prob_var_fg_mean"] = weighted_mean(cal_prob_var[fg_idx], fg_w)
        if kept_idx.size > 0:
            flips = (enc_top1_c[kept_idx] != top1_c_final[kept_idx]).astype(np.float32)
            feats["cal_cls_flip_rate_cw"] = weighted_mean(flips, kept_scores)
        else:
            feats["cal_cls_flip_rate_cw"] = 0.0
    else:
        for k in (
            "uq_conf_gain_enc_to_final",
            "uq_enc_dropped_mass",
            "uq_enc_dropped_max",
            "cal_logit_var_fg_mean",
            "cal_prob_var_fg_mean",
            "cal_cls_flip_rate_cw",
        ):
            feats[k] = 0.0

    # =========================================================================
    # FAMILY 5: TTA H-Flip + Scale-Jitter Bipartite Hungarian + L1 + GIoU + Encoder
    # =========================================================================
    if (
        flip_stage_boxes_xyxy is not None
        and flip_stage_boxes_cxcywh is not None
        and flip_stage_probs is not None
        and flip_stage_logits is not None
    ):
        feats.update(
            _compute_tta_stage_consistency(
                b_xy_o=final_boxes_xyxy,
                b_cx_o=final_boxes_cxcywh,
                p_o=final_probs,
                l_o=final_logits,
                b_xy_f=flip_stage_boxes_xyxy[-1],
                b_cx_f=flip_stage_boxes_cxcywh[-1],
                p_f=flip_stage_probs[-1],
                l_f=flip_stage_logits[-1],
                imgsz=imgsz,
                prefix="tta_rf_final",
                include_legacy_iou=True,
                unflip_x=True,
            )
        )
        if n_stages >= 2 and len(flip_stage_boxes_xyxy) >= 2:
            feats.update(
                _compute_tta_stage_consistency(
                    b_xy_o=stage_boxes_xyxy[0],
                    b_cx_o=stage_boxes_cxcywh[0],
                    p_o=stage_probs[0],
                    l_o=stage_logits[0],
                    b_xy_f=flip_stage_boxes_xyxy[0],
                    b_cx_f=flip_stage_boxes_cxcywh[0],
                    p_f=flip_stage_probs[0],
                    l_f=flip_stage_logits[0],
                    imgsz=imgsz,
                    prefix="tta_rf_enc",
                    include_legacy_iou=False,
                    unflip_x=True,
                )
            )
            feats["tta_rf_all_box_l1"] = (
                feats["tta_rf_final_box_l1_cw"] + feats["tta_rf_enc_box_l1_cw"]
            )
            feats["tta_rf_all_giou_instab"] = (
                feats["tta_rf_final_giou_instab_cw"] + feats["tta_rf_enc_giou_instab_cw"]
            )
            feats["tta_rf_all_hungarian_cost"] = (
                feats["tta_rf_final_hungarian_cost_mean"] + feats["tta_rf_enc_hungarian_cost_mean"]
            )
        else:
            feats["tta_rf_all_box_l1"] = feats["tta_rf_final_box_l1_cw"]
            feats["tta_rf_all_giou_instab"] = feats["tta_rf_final_giou_instab_cw"]
            feats["tta_rf_all_hungarian_cost"] = feats["tta_rf_final_hungarian_cost_mean"]

        feats["tta_emb_p4_cos_dist"] = (
            _cosine_distance(emb_p4_orig, emb_p4_flip)
            if emb_p4_orig is not None and emb_p4_flip is not None
            else 0.0
        )
        feats["tta_emb_p5_cos_dist"] = (
            _cosine_distance(emb_p5_orig, emb_p5_flip)
            if emb_p5_orig is not None and emb_p5_flip is not None
            else 0.0
        )

        # Scale-Jitter TTA (breaks overconfident symmetric errors that survive horizontal flip)
        if (
            scale_stage_boxes_xyxy is not None
            and scale_stage_boxes_cxcywh is not None
            and scale_stage_probs is not None
            and scale_stage_logits is not None
        ):
            sc_final = _compute_tta_stage_consistency(
                b_xy_o=final_boxes_xyxy,
                b_cx_o=final_boxes_cxcywh,
                p_o=final_probs,
                l_o=final_logits,
                b_xy_f=scale_stage_boxes_xyxy[-1],
                b_cx_f=scale_stage_boxes_cxcywh[-1],
                p_f=scale_stage_probs[-1],
                l_f=scale_stage_logits[-1],
                imgsz=imgsz,
                prefix="tta_scale_final",
                include_legacy_iou=False,
                unflip_x=False,
                unscale_factor=scale_tta_factor,
            )
            feats.update(sc_final)
            if n_stages >= 2 and len(scale_stage_boxes_xyxy) >= 2:
                sc_enc = _compute_tta_stage_consistency(
                    b_xy_o=stage_boxes_xyxy[0],
                    b_cx_o=stage_boxes_cxcywh[0],
                    p_o=stage_probs[0],
                    l_o=stage_logits[0],
                    b_xy_f=scale_stage_boxes_xyxy[0],
                    b_cx_f=scale_stage_boxes_cxcywh[0],
                    p_f=scale_stage_probs[0],
                    l_f=scale_stage_logits[0],
                    imgsz=imgsz,
                    prefix="tta_scale_enc",
                    include_legacy_iou=False,
                    unflip_x=False,
                    unscale_factor=scale_tta_factor,
                )
                feats["tta_scale_enc_hungarian_cost_mean"] = sc_enc["tta_scale_enc_hungarian_cost_mean"]
                feats["tta_scale_enc_box_l1_cw"] = sc_enc["tta_scale_enc_box_l1_cw"]
                feats["tta_scale_all_hungarian_cost"] = (
                    sc_final["tta_scale_final_hungarian_cost_mean"]
                    + sc_enc["tta_scale_enc_hungarian_cost_mean"]
                )
            else:
                feats["tta_scale_enc_hungarian_cost_mean"] = sc_final["tta_scale_final_hungarian_cost_mean"]
                feats["tta_scale_enc_box_l1_cw"] = sc_final["tta_scale_final_box_l1_cw"]
                feats["tta_scale_all_hungarian_cost"] = sc_final["tta_scale_final_hungarian_cost_mean"]

            # Joint flip+scale upper-tail interaction weighted by 1/soft_obj (SetCriterion normalization!)
            feats["tta_combined_hungarian_x_inv_obj"] = (
                (feats["tta_rf_all_hungarian_cost"] + feats["tta_scale_all_hungarian_cost"])
                / n_obj_est
            )
        else:
            feats["tta_combined_hungarian_x_inv_obj"] = feats["tta_rf_all_hungarian_cost"] / n_obj_est

    # Free-Energy OOD Score on raw foreground logits: E(q) = -logsumexp_c(l_{q,c}) (higher = more OOD)
    fg_logits_final = final_logits[fg_idx]  # [N_fg, nc]
    l_max = np.max(fg_logits_final, axis=1, keepdims=True)
    free_energy = -(l_max[:, 0] + np.log(np.sum(np.exp(fg_logits_final - l_max), axis=1) + EPS))
    feats["rf_free_energy_cw"] = weighted_mean(free_energy, fg_w)
    feats["rf_free_energy_max"] = float(np.max(free_energy))

    # Analytical composite SetCriterion self-consistency loss proxy (weights 1 / 5 / 2)
    tta_l1_term = feats.get("tta_rf_all_box_l1", 0.0) + 0.5 * feats.get("tta_scale_final_box_l1_cw", 0.0)
    tta_giou_term = feats.get("tta_rf_all_giou_instab", 0.0) + 0.5 * feats.get("tta_scale_final_giou_instab_cw", 0.0)
    feats["rf_composite_loss_proxy"] = (
        feats["rf_all_stages_exp_iabce"]
        + 5.0 * (feats["rf_l1_sum_stages_cw"] + tta_l1_term)
        + 2.0 * (feats["rf_giou_sum_stages_cw"] + tta_giou_term)
    )

    # =========================================================================
    # FAMILY 6: Internal Decoder HS, Deformable Cross-Attn & DINOv2 Saliency
    # =========================================================================
    top1_q = int(fg_idx[int(np.argmax(fg_w))])
    top1_pred_cls = int(top1_c_final[top1_q])
    top1_dino_roi_emb = _dino_roi_pool(dino_deep_map, final_boxes_xyxy[top1_q], imgsz=imgsz)

    fg_hs_emb = np.zeros((hs_dim,), dtype=np.float32)
    top1_hs_emb = np.zeros((hs_dim,), dtype=np.float32)
    if hs_layers is not None and hs_layers.ndim == 3 and hs_layers.shape[0] >= 1:
        h_last = hs_layers[-1]  # [Q, D]
        nl = np.maximum(np.linalg.norm(h_last, axis=-1), EPS)
        feats["dec_hs_norm_fg_mean"] = weighted_mean(nl[fg_idx], fg_w)
        feats["dec_hs_norm_fg_min"] = float(np.min(nl[fg_idx]))
        feats["dec_hs_norm_fg_std"] = float(np.std(nl[fg_idx])) if fg_idx.size > 1 else 0.0

        w_norm = fg_w / max(float(np.sum(fg_w)), EPS)
        fg_hs_emb = np.sum(h_last[fg_idx] * w_norm[:, None], axis=0).astype(np.float32)
        top1_hs_emb = h_last[top1_q].astype(np.float32)

        if hs_layers.shape[0] >= 2:
            h0 = hs_layers[0]
            n0 = np.maximum(np.linalg.norm(h0, axis=-1), EPS)
            cos_drift = 1.0 - np.clip(np.sum(h0 * h_last, axis=-1) / (n0 * nl), -1.0, 1.0)
            l2_drift = np.linalg.norm(h_last - h0, axis=-1)
            feats["dec_hs_cos_drift_fg_mean"] = weighted_mean(cos_drift[fg_idx], fg_w)
            feats["dec_hs_l2_drift_fg_mean"] = weighted_mean(l2_drift[fg_idx], fg_w)
        else:
            feats["dec_hs_cos_drift_fg_mean"] = 0.0
            feats["dec_hs_l2_drift_fg_mean"] = 0.0

        if len(fg_idx) >= 2:
            hu = h_last[fg_idx] / nl[fg_idx, None]
            pcos = hu @ hu.T
            up = pcos[np.triu_indices(len(fg_idx), k=1)]
            feats["dec_hs_pair_cos_max"] = float(np.max(up))
        else:
            feats["dec_hs_pair_cos_max"] = 0.0
    else:
        for k in (
            "dec_hs_norm_fg_mean",
            "dec_hs_norm_fg_min",
            "dec_hs_norm_fg_std",
            "dec_hs_cos_drift_fg_mean",
            "dec_hs_l2_drift_fg_mean",
            "dec_hs_pair_cos_max",
        ):
            feats[k] = 0.0

    if (
        ca_attn_ent is not None
        and ca_offset_norm is not None
        and ca_offset_head_std is not None
        and ca_attn_ent.shape[0] >= 1
    ):
        feats["ca_attn_ent_last_fg_mean"] = weighted_mean(ca_attn_ent[-1, fg_idx], fg_w)
        feats["ca_offset_norm_last_fg_mean"] = weighted_mean(ca_offset_norm[-1, fg_idx], fg_w)
        feats["ca_offset_head_std_last_fg_mean"] = weighted_mean(
            ca_offset_head_std[-1, fg_idx], fg_w
        )
    else:
        feats["ca_attn_ent_last_fg_mean"] = 0.0
        feats["ca_offset_norm_last_fg_mean"] = 0.0
        feats["ca_offset_head_std_last_fg_mean"] = 0.0

    # DINOv2 Unexplained Foreground Saliency & Connected Salient Blobs (False Negative detector)
    ch, hh, ww = dino_deep_map.shape
    border_mask = np.zeros((hh, ww), dtype=bool)
    border_mask[0, :] = True
    border_mask[-1, :] = True
    border_mask[:, 0] = True
    border_mask[:, -1] = True
    bg_proto = np.mean(dino_deep_map[:, border_mask], axis=1)
    bg_proto_n = bg_proto / max(float(np.linalg.norm(bg_proto)), EPS)
    flat_f = dino_deep_map.reshape(ch, -1)
    flat_n = np.maximum(np.linalg.norm(flat_f, axis=0), EPS)
    sal_map = (1.0 - np.clip((bg_proto_n @ flat_f) / flat_n, -1.0, 1.0)).reshape(hh, ww)

    det_mask = np.zeros((hh, ww), dtype=bool)
    for b in kept_boxes_xyxy[kept_scores >= 0.25]:
        x1 = int(np.clip(math.floor(b[0] / imgsz * ww), 0, ww - 1))
        y1 = int(np.clip(math.floor(b[1] / imgsz * hh), 0, hh - 1))
        x2 = int(np.clip(math.ceil(b[2] / imgsz * ww), x1 + 1, ww))
        y2 = int(np.clip(math.ceil(b[3] / imgsz * hh), y1 + 1, hh))
        det_mask[y1:y2, x1:x2] = True

    in_sal = float(np.mean(sal_map[det_mask])) if np.any(det_mask) else 0.05
    if np.any(~det_mask):
        out_sal = sal_map[~det_mask]
        feats["dino_unexp_sal_max"] = float(np.max(out_sal))
        feats["dino_unexp_sal_q90"] = float(np.percentile(out_sal, 90))
        sal_thr = max(0.25, 0.70 * in_sal)
        unexp_blob_mask = (~det_mask) & (sal_map >= sal_thr)
        feats["dino_unexp_sal_area_frac"] = float(np.mean(unexp_blob_mask))
        feats["dino_unexp_sal_blob_max"] = _largest_connected_blob_frac(unexp_blob_mask)
    else:
        feats["dino_unexp_sal_max"] = 0.0
        feats["dino_unexp_sal_q90"] = 0.0
        feats["dino_unexp_sal_area_frac"] = 0.0
        feats["dino_unexp_sal_blob_max"] = 0.0
    feats["dino_unexp_sal_ratio"] = feats["dino_unexp_sal_q90"] / max(in_sal, 0.05)

    # =========================================================================
    # FAMILY 7: Query Competition, Crowding, Scale/Truncation Geometry & Neck/Image
    # =========================================================================
    sum_cand_p = float(np.sum(max_p_final[cand_idx])) if cand_idx.size else 0.0
    feats["rf_dup_competition_ratio"] = sum_cand_p / max(soft_n_obj, EPS)

    if len(kept_boxes_xyxy) >= 2:
        pair_iou = pairwise_iou_numpy(kept_boxes_xyxy, kept_boxes_xyxy)
        upper = pair_iou[np.triu_indices(len(kept_boxes_xyxy), k=1)]
        feats["crowding_pair_iou_mean"] = float(np.mean(upper))
        feats["crowding_pair_iou_max"] = float(np.max(upper))
    else:
        feats["crowding_pair_iou_mean"] = 0.0
        feats["crowding_pair_iou_max"] = 0.0

    canvas_area = float(imgsz * imgsz)
    if len(kept_boxes_xyxy) > 0:
        areas = (
            np.maximum(0.0, kept_boxes_xyxy[:, 2] - kept_boxes_xyxy[:, 0])
            * np.maximum(0.0, kept_boxes_xyxy[:, 3] - kept_boxes_xyxy[:, 1])
            / canvas_area
        )
        bw = np.maximum(kept_boxes_cxcywh[:, 2], 1e-4)
        bh = np.maximum(kept_boxes_cxcywh[:, 3], 1e-4)
        ar = np.maximum(bw / bh, bh / bw)
        perim = 2.0 * (bw + bh)
        margin_px = 0.02 * imgsz
        touches = (
            (kept_boxes_xyxy[:, 0] <= margin_px)
            | (kept_boxes_xyxy[:, 1] <= margin_px)
            | (kept_boxes_xyxy[:, 2] >= imgsz - margin_px)
            | (kept_boxes_xyxy[:, 3] >= imgsz - margin_px)
        ).astype(np.float32)

        feats["box_area_mean"] = float(np.mean(areas))
        feats["box_area_min"] = float(np.min(areas))
        feats["box_area_max"] = float(np.max(areas))
        feats["fg_coverage_sum"] = float(np.clip(np.sum(areas), 0.0, 5.0))
        feats["small_box_frac"] = float(np.mean(areas < 0.01))
        feats["rf_box_perim_cw"] = weighted_mean(perim, kept_scores)
        feats["rf_box_ar_extreme_cw"] = weighted_mean(ar, kept_scores)
        feats["rf_box_border_touch_cw"] = weighted_mean(touches, kept_scores)
        _, cls_counts = np.unique(top1_c_final[kept_idx], return_counts=True)
        feats["n_unique_classes"] = float(len(cls_counts))
    else:
        for k in (
            "box_area_mean",
            "box_area_min",
            "box_area_max",
            "fg_coverage_sum",
            "small_box_frac",
            "rf_box_perim_cw",
            "rf_box_border_touch_cw",
            "n_unique_classes",
        ):
            feats[k] = 0.0
        feats["rf_box_ar_extreme_cw"] = 1.0

    feats.update(neck_feats)
    feats.update(img_feats)

    return feats, class_max_conf, fg_hs_emb, top1_hs_emb, top1_dino_roi_emb, top1_pred_cls


def _cosine_knn_distances(
    emb: np.ndarray,
    splits: list[str],
    ref_emb: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute 1-NN and 5-NN cosine distances vs train pool (LOO for train) + raw L2 norms."""
    emb_f32 = emb.astype(np.float32)
    norms = np.linalg.norm(emb_f32, axis=1, keepdims=True)
    emb_unit = emb_f32 / np.maximum(norms, EPS)

    n = len(splits)
    if ref_emb is not None and len(ref_emb) > 0:
        ref_f32 = ref_emb.astype(np.float32)
        ref_norms = np.linalg.norm(ref_f32, axis=1, keepdims=True)
        ref_unit = ref_f32 / np.maximum(ref_norms, EPS)
        use_loo = False
        ref_indices = np.zeros((0,), dtype=np.int64)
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
    train_idx_to_col = (
        {int(idx): col for col, idx in enumerate(ref_indices)} if use_loo else {}
    )

    for i in range(n):
        row = dist_mat[i].copy()
        if i in train_idx_to_col and len(row) > 1:
            row[train_idx_to_col[i]] = np.inf
        sorted_d = np.sort(row)
        finite_d = sorted_d[np.isfinite(sorted_d)]
        if finite_d.size > 0:
            d_1nn[i] = float(finite_d[0])
            d_5nn[i] = float(np.mean(finite_d[: min(5, finite_d.size)]))

    return d_1nn, d_5nn, norms[:, 0].astype(np.float32)


def _compute_class_proto_and_knn_disagreement(
    query_embs: np.ndarray,
    pred_cls: np.ndarray,
    ref_obj_embs: np.ndarray | None,
    ref_obj_labels: np.ndarray | None,
    ref_obj_img_idx: np.ndarray | None,
    nc: int,
    prefix: str,
    knn_k: int = 5,
) -> dict[str, np.ndarray]:
    """Label-free anti-overconfidence detector via train class prototypes & k-NN vote disagreement.

    Strictly applies Leave-One-Out whenever `ref_obj_img_idx` identifies objects from the same image.
    """
    n = len(query_embs)
    proto_dist = np.zeros(n, dtype=np.float32)
    proto_margin_ratio = np.ones(n, dtype=np.float32)
    knn_disagree = np.zeros(n, dtype=np.float32)

    if ref_obj_embs is None or ref_obj_labels is None or len(ref_obj_embs) < 2:
        return {
            f"{prefix}_pred_cls_proto_dist": proto_dist,
            f"{prefix}_proto_margin_ratio": proto_margin_ratio,
            f"{prefix}_knn_cls_disagreement": knn_disagree,
        }

    q_f32 = query_embs.astype(np.float32)
    q_unit = q_f32 / np.maximum(np.linalg.norm(q_f32, axis=1, keepdims=True), EPS)
    r_f32 = ref_obj_embs.astype(np.float32)
    r_unit = r_f32 / np.maximum(np.linalg.norm(r_f32, axis=1, keepdims=True), EPS)
    r_lbl = ref_obj_labels.astype(np.int64)
    has_loo = ref_obj_img_idx is not None and len(ref_obj_img_idx) == len(r_lbl)

    # Precompute class sums & counts for O(1) LOO prototype adjustment
    cls_sum = np.zeros((nc, r_unit.shape[1]), dtype=np.float32)
    cls_cnt = np.zeros((nc,), dtype=np.int32)
    for c in range(nc):
        cm = r_lbl == c
        if np.any(cm):
            cls_sum[c] = np.sum(r_unit[cm], axis=0)
            cls_cnt[c] = int(np.sum(cm))
    valid_cls = cls_cnt > 0
    protos = np.zeros_like(cls_sum)
    if np.any(valid_cls):
        p_raw = cls_sum[valid_cls] / np.maximum(cls_cnt[valid_cls, None], 1)
        protos[valid_cls] = p_raw / np.maximum(np.linalg.norm(p_raw, axis=1, keepdims=True), EPS)

    # Precompute index map image -> ref object positions for fast LOO masking
    img_to_cols: dict[int, np.ndarray] = {}
    if has_loo and ref_obj_img_idx is not None:
        for col, img_i in enumerate(ref_obj_img_idx.tolist()):
            img_to_cols.setdefault(int(img_i), []).append(col)
        img_to_cols = {k: np.array(v, dtype=np.int64) for k, v in img_to_cols.items()}

    # Batched cosine similarity to all reference objects [N, M] & class prototypes [N, nc]
    sim_obj = np.clip(q_unit @ r_unit.T, -1.0, 1.0)
    sim_proto = np.clip(q_unit @ protos.T, -1.0, 1.0)

    k_eff = min(knn_k, len(r_lbl))
    for i in range(n):
        c_hat = int(pred_cls[i])
        row_sim = sim_obj[i]
        loo_cols = img_to_cols.get(i)

        # 1. k-NN class vote disagreement
        if loo_cols is not None and len(r_lbl) > len(loo_cols):
            row_sim = row_sim.copy()
            row_sim[loo_cols] = -2.0
        if k_eff < len(r_lbl):
            top_cols = np.argpartition(-row_sim, k_eff - 1)[:k_eff]
        else:
            top_cols = np.arange(len(r_lbl))
        valid_top = top_cols[row_sim[top_cols] > -1.5]
        if valid_top.size > 0:
            weights = np.maximum(row_sim[valid_top] + 1.0, EPS)
            disagree = (r_lbl[valid_top] != c_hat).astype(np.float32)
            knn_disagree[i] = float(np.sum(disagree * weights) / np.sum(weights))

        # 2. Class-conditional prototype distance & rival-class margin ratio
        d_all = np.full(nc, 2.0, dtype=np.float32)
        d_all[valid_cls] = 1.0 - sim_proto[i, valid_cls]
        if loo_cols is not None:
            # Adjust prototypes for classes present in image i (strict LOO)
            for c_hit in np.unique(r_lbl[loo_cols]):
                c_int = int(c_hit)
                c_cols = loo_cols[r_lbl[loo_cols] == c_int]
                rem_cnt = int(cls_cnt[c_int]) - int(len(c_cols))
                if rem_cnt > 0:
                    adj_v = cls_sum[c_int] - np.sum(r_unit[c_cols], axis=0)
                    adj_n = float(np.linalg.norm(adj_v))
                    if adj_n > EPS:
                        d_all[c_int] = 1.0 - float(np.clip(np.dot(q_unit[i], adj_v / adj_n), -1.0, 1.0))
                else:
                    d_all[c_int] = 2.0

        d_pred = float(d_all[c_hat]) if (0 <= c_hat < nc and d_all[c_hat] < 1.99) else 0.5
        other_mask = np.ones(nc, dtype=bool)
        if 0 <= c_hat < nc:
            other_mask[c_hat] = False
        other_valid = d_all[other_mask & (d_all < 1.99)]
        d_rival = float(np.min(other_valid)) if other_valid.size > 0 else d_pred
        proto_dist[i] = d_pred
        proto_margin_ratio[i] = float(d_pred / max(d_rival, 0.05))

    return {
        f"{prefix}_pred_cls_proto_dist": proto_dist,
        f"{prefix}_proto_margin_ratio": proto_margin_ratio,
        f"{prefix}_knn_cls_disagreement": knn_disagree,
    }


def compute_novelty_and_badge_features(
    emb_p4: np.ndarray,
    emb_p5: np.ndarray,
    emb_hs: np.ndarray,
    top1_hs_emb: np.ndarray,
    top1_dino_roi_emb: np.ndarray,
    top1_pred_cls: np.ndarray,
    class_max_conf: np.ndarray,
    splits: list[str],
    bce_ent_mean: np.ndarray,
    loc_unc_mean: np.ndarray,
    inv_soft_obj: np.ndarray,
    nc: int,
    ref_emb_concat: np.ndarray | None = None,
    ref_emb_hs: np.ndarray | None = None,
    ref_hs_obj_embs: np.ndarray | None = None,
    ref_hs_obj_labels: np.ndarray | None = None,
    ref_hs_obj_img_idx: np.ndarray | None = None,
    ref_dino_roi_embs: np.ndarray | None = None,
    ref_dino_roi_labels: np.ndarray | None = None,
    ref_dino_roi_img_idx: np.ndarray | None = None,
    train_cls_counts: np.ndarray | None = None,
    val_cls_loss_sum: np.ndarray | None = None,
    val_cls_loss_cnt: np.ndarray | None = None,
    img_gt_cls_sets: list[list[int]] | None = None,
    y_loss_total: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Family 8: Dual latent novelty, anti-overconfidence prototypes/k-NN, class priors & BADGE."""
    emb_cat = np.concatenate([emb_p4, emb_p5], axis=1).astype(np.float32)
    d_1nn, d_5nn, raw_norms = _cosine_knn_distances(emb_cat, splits=splits, ref_emb=ref_emb_concat)
    hs_1nn, hs_5nn, _ = _cosine_knn_distances(emb_hs, splits=splits, ref_emb=ref_emb_hs)

    out: dict[str, np.ndarray] = {
        "novelty_cos_1nn": d_1nn,
        "novelty_cos_5nn_mean": d_5nn,
        "dec_hs_novelty_1nn": hs_1nn,
        "dec_hs_novelty_5nn": hs_5nn,
        # Amplified novelty for 1-object / few-object images (matches SetCriterion 1/num_boxes)
        "dec_hs_novelty_1nn_x_inv_obj": (hs_1nn * inv_soft_obj.astype(np.float32)).astype(np.float32),
        "badge_proxy_bce": raw_norms * bce_ent_mean.astype(np.float32),
        "badge_proxy_loc": raw_norms * loc_unc_mean.astype(np.float32),
    }

    # Anti-overconfidence: class-conditional prototypes & k-NN disagreement in `hs` and DINOv2 RoI spaces
    out.update(
        _compute_class_proto_and_knn_disagreement(
            query_embs=top1_hs_emb,
            pred_cls=top1_pred_cls,
            ref_obj_embs=ref_hs_obj_embs,
            ref_obj_labels=ref_hs_obj_labels,
            ref_obj_img_idx=ref_hs_obj_img_idx,
            nc=nc,
            prefix="hs",
        )
    )
    out.update(
        _compute_class_proto_and_knn_disagreement(
            query_embs=top1_dino_roi_emb,
            pred_cls=top1_pred_cls,
            ref_obj_embs=ref_dino_roi_embs,
            ref_obj_labels=ref_dino_roi_labels,
            ref_obj_img_idx=ref_dino_roi_img_idx,
            nc=nc,
            prefix="dino_roi",
        )
    )

    # Label-free per-class rarity & unseen-val difficulty priors (strict LOO on train/val)
    n = len(splits)
    pred_inv_freq = np.zeros(n, dtype=np.float32)
    pred_inv_freq_cw = np.zeros(n, dtype=np.float32)
    pred_val_prior = np.zeros(n, dtype=np.float32)

    if train_cls_counts is not None and len(train_cls_counts) == nc:
        tot_tr_inst = float(np.sum(train_cls_counts))
        base_inv_freq = np.log1p(tot_tr_inst / (train_cls_counts.astype(np.float32) + 1.0))
        for i in range(n):
            inv_f = base_inv_freq
            if splits[i] == "train" and img_gt_cls_sets is not None and img_gt_cls_sets[i]:
                adj_cnt = train_cls_counts.astype(np.float32).copy()
                for c_gt in img_gt_cls_sets[i]:
                    if 0 <= c_gt < nc:
                        adj_cnt[c_gt] = max(0.0, adj_cnt[c_gt] - 1.0)
                inv_f = np.log1p(max(1.0, float(np.sum(adj_cnt))) / (adj_cnt + 1.0))
            c_hat = int(top1_pred_cls[i])
            pred_inv_freq[i] = float(inv_f[c_hat]) if 0 <= c_hat < nc else 0.0
            cw_w = np.where(class_max_conf[i] >= 0.15, class_max_conf[i], 0.0)
            w_s = float(np.sum(cw_w))
            pred_inv_freq_cw[i] = float(np.sum(cw_w * inv_f) / w_s) if w_s > EPS else pred_inv_freq[i]

    if val_cls_loss_sum is not None and val_cls_loss_cnt is not None and len(val_cls_loss_cnt) == nc:
        tot_vc = float(np.sum(val_cls_loss_cnt))
        global_val_mean = float(np.sum(val_cls_loss_sum) / max(tot_vc, 1.0))
        smooth_m = 3.0  # Empirical Bayes shrinkage toward global val mean for rare classes
        for i in range(n):
            c_hat = int(top1_pred_cls[i])
            if 0 <= c_hat < nc:
                s_c = float(val_cls_loss_sum[c_hat])
                n_c = float(val_cls_loss_cnt[c_hat])
                # Strict LOO when evaluating on val split itself
                if (
                    splits[i] == "val"
                    and y_loss_total is not None
                    and math.isfinite(float(y_loss_total[i]))
                    and img_gt_cls_sets is not None
                    and c_hat in img_gt_cls_sets[i]
                ):
                    s_c = max(0.0, s_c - float(y_loss_total[i]))
                    n_c = max(0.0, n_c - 1.0)
                pred_val_prior[i] = float((s_c + smooth_m * global_val_mean) / (n_c + smooth_m))
            else:
                pred_val_prior[i] = global_val_mean

    out["pred_cls_inv_log_freq"] = pred_inv_freq
    out["pred_cls_inv_log_freq_cw"] = pred_inv_freq_cw
    out["pred_cls_val_loss_prior"] = pred_val_prior
    return out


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
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """Unpack batched RF-DETR eval() output dict across all refinement stages [enc?, aux..., final].

    Returns:
        stage_boxes_xyxy:   list of S [B, Q, 4] pixel xyxy boxes in [0, imgsz]
        stage_boxes_cxcywh: list of S [B, Q, 4] normalized (cx, cy, w, h) boxes
        stage_probs:        list of S [B, Q, nc] sigmoid class probabilities
        stage_logits:       list of S [B, Q, nc] raw classification logits
    """
    final_logits_t = outputs["pred_logits"][:, :, :nc].detach().float()
    final_boxes_t = outputs["pred_boxes"].detach().float()
    q_final = int(final_boxes_t.shape[1])

    stage_boxes_xyxy: list[np.ndarray] = []
    stage_boxes_cxcywh: list[np.ndarray] = []
    stage_probs: list[np.ndarray] = []
    stage_logits: list[np.ndarray] = []

    def _append_stage(logits_t: Any, boxes_t: Any) -> None:
        if int(boxes_t.shape[1]) != q_final:
            return
        b_cx = boxes_t.detach().float().cpu().numpy().astype(np.float32)
        l_np = logits_t[:, :, :nc].detach().float().cpu().numpy().astype(np.float32)
        p_np = logits_t[:, :, :nc].detach().float().sigmoid().cpu().numpy().astype(np.float32)
        stage_boxes_cxcywh.append(b_cx)
        stage_boxes_xyxy.append(cxcywh_norm_to_xyxy_px(b_cx, imgsz=imgsz))
        stage_logits.append(l_np)
        stage_probs.append(p_np)

    enc_out = outputs.get("enc_outputs")
    if isinstance(enc_out, dict) and "pred_boxes" in enc_out and "pred_logits" in enc_out:
        _append_stage(enc_out["pred_logits"], enc_out["pred_boxes"])

    for aux in outputs.get("aux_outputs", []) or []:
        if isinstance(aux, dict) and "pred_boxes" in aux and "pred_logits" in aux:
            _append_stage(aux["pred_logits"], aux["pred_boxes"])

    _append_stage(final_logits_t, final_boxes_t)
    return stage_boxes_xyxy, stage_boxes_cxcywh, stage_probs, stage_logits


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
    hs_dim = int(getattr(rf_model.model_config, "hidden_dim", 256))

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

    # Register forward hooks on DINOv2 encoder, MultiScaleProjector, Decoder `hs` & MSDeformAttn
    captured_enc: list[Any] = []
    captured_proj: list[Any] = []
    captured_hs: list[Any] = []
    captured_ca_attn: list[tuple[int, Any]] = []
    captured_ca_off: list[tuple[int, Any, Any]] = []
    capture_decoder_internals = [True]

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

    def _dec_hook(_module: Any, _inputs: tuple[Any, ...], output: Any) -> None:
        if not capture_decoder_internals[0]:
            return
        captured_hs.clear()
        hs = output[0] if isinstance(output, (list, tuple)) else output
        if hs is not None:
            captured_hs.append(hs)

    def _make_ca_hooks(layer_idx: int, n_heads: int) -> tuple[Any, Any]:
        def _attn_hook(_module: Any, _inputs: tuple[Any, ...], output: Any) -> None:
            if not capture_decoder_internals[0]:
                return
            bs_cur, q_cur, _ = output.shape
            probs = torch.softmax(
                output.detach().float().view(bs_cur, q_cur, n_heads, -1), dim=-1
            )
            ent = -(probs * torch.log(probs.clamp(min=1e-7))).sum(dim=-1).mean(dim=-1)  # [B, Q]
            captured_ca_attn.append((layer_idx, ent))

        def _off_hook(_module: Any, _inputs: tuple[Any, ...], output: Any) -> None:
            if not capture_decoder_internals[0]:
                return
            bs_cur, q_cur, _ = output.shape
            off = output.detach().float().view(bs_cur, q_cur, n_heads, -1, 2)
            mean_norm = torch.linalg.norm(off, dim=-1).mean(dim=(-1, -2))  # [B, Q]
            head_std = off.mean(dim=3).std(dim=2).mean(dim=-1)  # [B, Q]
            captured_ca_off.append((layer_idx, mean_norm, head_std))

        return _attn_hook, _off_hook

    hook_handles: list[Any] = []
    backbone_mod = raw_model.backbone[0]
    hook_handles.append(backbone_mod.encoder.register_forward_hook(_enc_hook))
    hook_handles.append(backbone_mod.projector.register_forward_hook(_proj_hook))

    decoder_mod = getattr(getattr(raw_model, "transformer", None), "decoder", None)
    if decoder_mod is not None:
        hook_handles.append(decoder_mod.register_forward_hook(_dec_hook))
        for li, layer in enumerate(getattr(decoder_mod, "layers", [])):
            ca = getattr(layer, "cross_attn", None)
            if ca is not None and hasattr(ca, "attention_weights") and hasattr(ca, "sampling_offsets"):
                n_h = int(getattr(ca, "n_heads", 8))
                h_a, h_o = _make_ca_hooks(li, n_h)
                hook_handles.append(ca.attention_weights.register_forward_hook(h_a))
                hook_handles.append(ca.sampling_offsets.register_forward_hook(h_o))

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
    emb_hs_list: list[np.ndarray] = []
    top1_hs_list: list[np.ndarray] = []
    top1_dino_roi_list: list[np.ndarray] = []
    top1_pred_cls_list: list[int] = []
    class_max_conf_list: list[np.ndarray] = []
    loss_total_list: list[float] = []
    loss_box_list: list[float] = []
    loss_cls_list: list[float] = []
    loss_giou_list: list[float] = []
    num_gt_list: list[int] = []
    img_gt_cls_sets: list[list[int]] = []
    # Reference banks built strictly from labeled `train` objects (+ `val` loss priors)
    train_hs_obj_embs_list: list[np.ndarray] = []
    train_hs_obj_labels_list: list[int] = []
    train_hs_obj_img_idx_list: list[int] = []
    train_dino_roi_embs_list: list[np.ndarray] = []
    train_dino_roi_labels_list: list[int] = []
    train_dino_roi_img_idx_list: list[int] = []
    train_cls_counts = np.zeros((nc,), dtype=np.int32)
    val_cls_loss_sum = np.zeros((nc,), dtype=np.float64)
    val_cls_loss_cnt = np.zeros((nc,), dtype=np.int32)

    img_p_025_list: list[float] = []
    img_r_025_list: list[float] = []
    img_f1_025_list: list[float] = []
    tp_025_total = 0
    fp_025_total = 0
    fn_025_total = 0
    image_ids: list[str] = []
    split_names: list[str] = []

    scale_tta_target = 0.85
    scaled_res = max(32, int(round(resolution * scale_tta_target)))
    scale_pad_total = resolution - scaled_res
    scale_pad_l = scale_pad_total // 2
    scale_pad_r = scale_pad_total - scale_pad_l
    actual_scale_factor = float(scaled_res) / float(resolution)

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
                captured_hs.clear()
                captured_ca_attn.clear()
                captured_ca_off.clear()
                capture_decoder_internals[0] = True
                outputs = raw_model(tensor_batch)

                enc_orig_batch = [f.detach().float().cpu().numpy() for f in captured_enc]
                proj_orig_batch = [f.detach().float().cpu().numpy() for f in captured_proj]
                neck_orig_batch = select_three_scale_maps(enc_orig_batch, proj_orig_batch)

                hs_orig_batch = (
                    captured_hs[0].detach().float().cpu().numpy() if captured_hs else None
                )
                if captured_ca_attn:
                    ca_ent_batch = np.stack(
                        [t.cpu().numpy() for _, t in sorted(captured_ca_attn, key=lambda z: z[0])],
                        axis=0,
                    )
                else:
                    ca_ent_batch = None
                if captured_ca_off:
                    sorted_off = sorted(captured_ca_off, key=lambda z: z[0])
                    ca_off_norm_batch = np.stack([t[1].cpu().numpy() for t in sorted_off], axis=0)
                    ca_off_std_batch = np.stack([t[2].cpu().numpy() for t in sorted_off], axis=0)
                else:
                    ca_off_norm_batch = None
                    ca_off_std_batch = None

                st_boxes_xy_b, st_boxes_cx_b, st_probs_b, st_logits_b = (
                    unpack_rfdetr_outputs_batch(outputs, nc=nc, imgsz=resolution)
                )

                # --- Batched PostProcess for detection metrics (when labeled) ---
                if with_labels and det_metrics is not None and postprocess is not None:
                    target_sizes = torch.full(
                        (cur_bs, 2), resolution, dtype=torch.long, device=device
                    )
                    pp_outputs = {
                        "pred_logits": outputs["pred_logits"][:, :, :nc],
                        "pred_boxes": outputs["pred_boxes"],
                    }
                    pp_batch = postprocess(pp_outputs, target_sizes)
                else:
                    pp_batch = None

                # --- Optional batched TTA passes (Horizontal-Flip + Scale-Jitter 0.85x) ---
                if use_tta:
                    capture_decoder_internals[0] = False
                    tensor_flip = torch.flip(tensor_batch, dims=[3])
                    outputs_flip = raw_model(tensor_flip)
                    enc_flip_batch = [f.detach().float().cpu().numpy() for f in captured_enc]
                    proj_flip_batch = [f.detach().float().cpu().numpy() for f in captured_proj]
                    neck_flip_batch = select_three_scale_maps(enc_flip_batch, proj_flip_batch)
                    f_st_boxes_xy_b, f_st_boxes_cx_b, f_st_probs_b, f_st_logits_b = (
                        unpack_rfdetr_outputs_batch(outputs_flip, nc=nc, imgsz=resolution)
                    )

                    # Centered downscale + zero-pad (breaks symmetric overconfident misclassifications)
                    tensor_small = torch.nn.functional.interpolate(
                        tensor_batch,
                        size=(scaled_res, scaled_res),
                        mode="bilinear",
                        align_corners=False,
                    )
                    tensor_scale = torch.nn.functional.pad(
                        tensor_small,
                        (scale_pad_l, scale_pad_r, scale_pad_l, scale_pad_r),
                        value=0.0,
                    )
                    outputs_scale = raw_model(tensor_scale)
                    s_st_boxes_xy_b, s_st_boxes_cx_b, s_st_probs_b, s_st_logits_b = (
                        unpack_rfdetr_outputs_batch(outputs_scale, nc=nc, imgsz=resolution)
                    )
                else:
                    neck_flip_batch = None
                    f_st_boxes_xy_b = f_st_boxes_cx_b = None
                    f_st_probs_b = f_st_logits_b = None
                    s_st_boxes_xy_b = s_st_boxes_cx_b = None
                    s_st_probs_b = s_st_logits_b = None

                # --- Per-image feature extraction, exact loss, and detection matching ---
                dino_deep_batch = enc_orig_batch[-1] if enc_orig_batch else neck_orig_batch[-1]
                for bi in range(cur_bs):
                    img_global_idx = len(tabular_rows)
                    split, img_id, img_path, _img_sq, img_feats, gt_cls_np, gt_xywh_np = prepped[bi]

                    neck_orig = [arr[bi] for arr in neck_orig_batch]
                    neck_feats, neck_embs = compute_neck_features(neck_orig)

                    if use_tta and neck_flip_batch is not None:
                        neck_flip = [arr[bi] for arr in neck_flip_batch]
                        _, neck_embs_flip = compute_neck_features(neck_flip)
                        emb_p4_f = neck_embs_flip[1]
                        emb_p5_f = neck_embs_flip[2]
                    else:
                        emb_p4_f = None
                        emb_p5_f = None

                    hs_item = hs_orig_batch[:, bi] if hs_orig_batch is not None else None
                    final_boxes_item = st_boxes_xy_b[-1][bi]
                    dino_map_item = dino_deep_batch[bi]

                    (
                        row,
                        cls_max_conf,
                        fg_hs_emb,
                        top1_hs_emb,
                        top1_dino_roi_emb,
                        top1_pred_cls,
                    ) = extract_rfdetr_image_features(
                        stage_boxes_xyxy=[sb[bi] for sb in st_boxes_xy_b],
                        stage_boxes_cxcywh=[sb[bi] for sb in st_boxes_cx_b],
                        stage_probs=[sp[bi] for sp in st_probs_b],
                        stage_logits=[sl[bi] for sl in st_logits_b],
                        hs_layers=hs_item,
                        ca_attn_ent=ca_ent_batch[:, bi] if ca_ent_batch is not None else None,
                        ca_offset_norm=(
                            ca_off_norm_batch[:, bi] if ca_off_norm_batch is not None else None
                        ),
                        ca_offset_head_std=(
                            ca_off_std_batch[:, bi] if ca_off_std_batch is not None else None
                        ),
                        dino_deep_map=dino_map_item,
                        neck_feats=neck_feats,
                        img_feats=img_feats,
                        imgsz=resolution,
                        hs_dim=hs_dim,
                        flip_stage_boxes_xyxy=(
                            [sb[bi] for sb in f_st_boxes_xy_b]
                            if f_st_boxes_xy_b is not None
                            else None
                        ),
                        flip_stage_boxes_cxcywh=(
                            [sb[bi] for sb in f_st_boxes_cx_b]
                            if f_st_boxes_cx_b is not None
                            else None
                        ),
                        flip_stage_probs=(
                            [sp[bi] for sp in f_st_probs_b] if f_st_probs_b is not None else None
                        ),
                        flip_stage_logits=(
                            [sl[bi] for sl in f_st_logits_b] if f_st_logits_b is not None else None
                        ),
                        scale_stage_boxes_xyxy=(
                            [sb[bi] for sb in s_st_boxes_xy_b]
                            if s_st_boxes_xy_b is not None
                            else None
                        ),
                        scale_stage_boxes_cxcywh=(
                            [sb[bi] for sb in s_st_boxes_cx_b]
                            if s_st_boxes_cx_b is not None
                            else None
                        ),
                        scale_stage_probs=(
                            [sp[bi] for sp in s_st_probs_b] if s_st_probs_b is not None else None
                        ),
                        scale_stage_logits=(
                            [sl[bi] for sl in s_st_logits_b] if s_st_logits_b is not None else None
                        ),
                        scale_tta_factor=actual_scale_factor,
                        emb_p4_orig=neck_embs[1],
                        emb_p4_flip=emb_p4_f,
                        emb_p5_orig=neck_embs[2],
                        emb_p5_flip=emb_p5_f,
                    )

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

                        # Build labeled reference banks strictly from `train` objects (+ `val` class loss priors)
                        unique_gt_cls = sorted({int(c) for c in gt_cls_np.tolist() if 0 <= int(c) < nc})
                        img_gt_cls_sets.append(unique_gt_cls)
                        if split == "train" and n_gt > 0:
                            gt_xyxy_np = cxcywh_norm_to_xyxy_px(gt_xywh_np, imgsz=resolution)
                            iou_gt_q = (
                                pairwise_iou_numpy(gt_xyxy_np, final_boxes_item)
                                if len(final_boxes_item) > 0
                                else np.zeros((n_gt, 0), dtype=np.float32)
                            )
                            h_last_item = (
                                hs_item[-1] if (hs_item is not None and hs_item.ndim == 3) else None
                            )
                            for gi in range(n_gt):
                                c_gt = int(gt_cls_np[gi])
                                if not (0 <= c_gt < nc):
                                    continue
                                train_cls_counts[c_gt] += 1
                                # DINOv2 RoI embedding directly from GT box
                                roi_emb = _dino_roi_pool(dino_map_item, gt_xyxy_np[gi], imgsz=resolution)
                                train_dino_roi_embs_list.append(roi_emb)
                                train_dino_roi_labels_list.append(c_gt)
                                train_dino_roi_img_idx_list.append(img_global_idx)
                                # Best-IoU decoder query `hs` embedding for this GT object
                                if h_last_item is not None and iou_gt_q.shape[1] > 0:
                                    q_best = int(np.argmax(iou_gt_q[gi]))
                                    train_hs_obj_embs_list.append(h_last_item[q_best].astype(np.float32))
                                    train_hs_obj_labels_list.append(c_gt)
                                    train_hs_obj_img_idx_list.append(img_global_idx)
                        elif split == "val" and unique_gt_cls and math.isfinite(l_tot):
                            for c_gt in unique_gt_cls:
                                val_cls_loss_sum[c_gt] += l_tot
                                val_cls_loss_cnt[c_gt] += 1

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
                        img_gt_cls_sets.append([])

                    tabular_rows.append(row)
                    emb_p3_list.append(neck_embs[0])
                    emb_p4_list.append(neck_embs[1])
                    emb_p5_list.append(neck_embs[2])
                    emb_hs_list.append(fg_hs_emb)
                    top1_hs_list.append(top1_hs_emb)
                    top1_dino_roi_list.append(top1_dino_roi_emb)
                    top1_pred_cls_list.append(top1_pred_cls)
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
        for h in hook_handles:
            h.remove()
        if executor is not None:
            executor.shutdown(wait=True)

    emb_p3 = np.stack(emb_p3_list, axis=0).astype(np.float32)
    emb_p4 = np.stack(emb_p4_list, axis=0).astype(np.float32)
    emb_p5 = np.stack(emb_p5_list, axis=0).astype(np.float32)
    emb_hs = np.stack(emb_hs_list, axis=0).astype(np.float32)
    top1_hs_arr = np.stack(top1_hs_list, axis=0).astype(np.float32)
    top1_dino_roi_arr = np.stack(top1_dino_roi_list, axis=0).astype(np.float32)
    top1_pred_cls_arr = np.array(top1_pred_cls_list, dtype=np.int64)
    class_max_conf = np.stack(class_max_conf_list, axis=0).astype(np.float32)

    y_loss_total = np.array(loss_total_list, dtype=np.float32)
    y_loss_box = np.array(loss_box_list, dtype=np.float32)
    y_loss_cls = np.array(loss_cls_list, dtype=np.float32)
    y_loss_giou = np.array(loss_giou_list, dtype=np.float32)

    # Assemble local reference banks (strictly from `train` split when available)
    local_hs_obj_embs = (
        np.stack(train_hs_obj_embs_list, axis=0).astype(np.float32)
        if train_hs_obj_embs_list
        else None
    )
    local_hs_obj_labels = (
        np.array(train_hs_obj_labels_list, dtype=np.int64) if train_hs_obj_labels_list else None
    )
    local_hs_obj_img_idx = (
        np.array(train_hs_obj_img_idx_list, dtype=np.int64) if train_hs_obj_img_idx_list else None
    )
    local_dino_roi_embs = (
        np.stack(train_dino_roi_embs_list, axis=0).astype(np.float32)
        if train_dino_roi_embs_list
        else None
    )
    local_dino_roi_labels = (
        np.array(train_dino_roi_labels_list, dtype=np.int64) if train_dino_roi_labels_list else None
    )
    local_dino_roi_img_idx = (
        np.array(train_dino_roi_img_idx_list, dtype=np.int64)
        if train_dino_roi_img_idx_list
        else None
    )

    # --- Family 8: Dual Novelty, Anti-Overconfidence Prototypes/k-NN, Class Priors & BADGE ---
    ref_emb_concat: np.ndarray | None = None
    ref_emb_hs: np.ndarray | None = None
    ref_hs_obj_embs = local_hs_obj_embs
    ref_hs_obj_labels = local_hs_obj_labels
    ref_hs_obj_img_idx = local_hs_obj_img_idx
    ref_dino_roi_embs = local_dino_roi_embs
    ref_dino_roi_labels = local_dino_roi_labels
    ref_dino_roi_img_idx = local_dino_roi_img_idx
    eff_train_cls_counts = train_cls_counts if int(np.sum(train_cls_counts)) > 0 else None
    eff_val_cls_loss_sum = val_cls_loss_sum if int(np.sum(val_cls_loss_cnt)) > 0 else None
    eff_val_cls_loss_cnt = val_cls_loss_cnt if int(np.sum(val_cls_loss_cnt)) > 0 else None

    if ref_npz is not None:
        ref_data = np.load(ref_npz, allow_pickle=False)
        ref_splits = ref_data["splits"]
        ref_train_mask = ref_splits == "train"
        if np.any(ref_train_mask):
            ref_emb_concat = np.concatenate(
                [ref_data["emb_p4"][ref_train_mask], ref_data["emb_p5"][ref_train_mask]], axis=1
            ).astype(np.float32)
            if "emb_hs" in ref_data:
                ref_emb_hs = ref_data["emb_hs"][ref_train_mask].astype(np.float32)
        else:
            ref_emb_concat = np.concatenate([ref_data["emb_p4"], ref_data["emb_p5"]], axis=1).astype(
                np.float32
            )
            if "emb_hs" in ref_data:
                ref_emb_hs = ref_data["emb_hs"].astype(np.float32)

        # Load class-conditional object banks & class priors from ref_npz (100% label-free at test!)
        if "ref_hs_obj_embs" in ref_data and "ref_hs_obj_labels" in ref_data:
            ref_hs_obj_embs = ref_data["ref_hs_obj_embs"].astype(np.float32)
            ref_hs_obj_labels = ref_data["ref_hs_obj_labels"].astype(np.int64)
            ref_hs_obj_img_idx = None  # External reference -> no LOO masking
        if "ref_dino_roi_embs" in ref_data and "ref_dino_roi_labels" in ref_data:
            ref_dino_roi_embs = ref_data["ref_dino_roi_embs"].astype(np.float32)
            ref_dino_roi_labels = ref_data["ref_dino_roi_labels"].astype(np.int64)
            ref_dino_roi_img_idx = None
        if "ref_train_cls_counts" in ref_data:
            eff_train_cls_counts = ref_data["ref_train_cls_counts"].astype(np.int32)
        if "ref_val_cls_loss_sum" in ref_data and "ref_val_cls_loss_cnt" in ref_data:
            eff_val_cls_loss_sum = ref_data["ref_val_cls_loss_sum"].astype(np.float64)
            eff_val_cls_loss_cnt = ref_data["ref_val_cls_loss_cnt"].astype(np.int32)

    bce_ent_mean_arr = np.array([r["cls_bce_ent_mean"] for r in tabular_rows], dtype=np.float32)
    loc_unc_mean_arr = np.array([r["loc_iou_unc_mean"] for r in tabular_rows], dtype=np.float32)
    inv_soft_obj_arr = np.array([r["rf_inv_soft_obj_count"] for r in tabular_rows], dtype=np.float32)
    fam8 = compute_novelty_and_badge_features(
        emb_p4=emb_p4,
        emb_p5=emb_p5,
        emb_hs=emb_hs,
        top1_hs_emb=top1_hs_arr,
        top1_dino_roi_emb=top1_dino_roi_arr,
        top1_pred_cls=top1_pred_cls_arr,
        class_max_conf=class_max_conf,
        splits=split_names,
        bce_ent_mean=bce_ent_mean_arr,
        loc_unc_mean=loc_unc_mean_arr,
        inv_soft_obj=inv_soft_obj_arr,
        nc=nc,
        ref_emb_concat=ref_emb_concat,
        ref_emb_hs=ref_emb_hs,
        ref_hs_obj_embs=ref_hs_obj_embs,
        ref_hs_obj_labels=ref_hs_obj_labels,
        ref_hs_obj_img_idx=ref_hs_obj_img_idx,
        ref_dino_roi_embs=ref_dino_roi_embs,
        ref_dino_roi_labels=ref_dino_roi_labels,
        ref_dino_roi_img_idx=ref_dino_roi_img_idx,
        train_cls_counts=eff_train_cls_counts,
        val_cls_loss_sum=eff_val_cls_loss_sum,
        val_cls_loss_cnt=eff_val_cls_loss_cnt,
        img_gt_cls_sets=img_gt_cls_sets if ref_npz is None else None,
        y_loss_total=y_loss_total if ref_npz is None else None,
    )
    for i, row in enumerate(tabular_rows):
        for k, arr in fam8.items():
            row[k] = float(arr[i])

    feature_names = list(tabular_rows[0].keys())
    X_tabular = np.array(
        [[row[k] for k in feature_names] for row in tabular_rows], dtype=np.float32
    )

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
            "spearman_cls_bce_ent": _feat_spearman("rf_cw_cls_bce_ent"),
            # Native localization uncertainty slot (inter-layer IoU drift in RF-DETR)
            "spearman_dfl_ent": _feat_spearman("loc_iou_unc_mean"),
            "spearman_tta_loc": _feat_spearman("tta_rf_final_giou_instab_cw"),
            # Object-centric decoder query `hs` 1-NN novelty (far stronger than global GAP novelty)
            "spearman_novelty_1nn": _feat_spearman("dec_hs_novelty_1nn"),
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
            "emb_hs": list(emb_hs.shape),
        },
        "loss_gains": {
            "box": float(weight_dict.get("loss_bbox", 5.0)),
            "cls": float(weight_dict.get("loss_ce", 1.0)),
            "giou": float(weight_dict.get("loss_giou", 2.0)),
        },
        "evaluation_metrics": eval_metrics_summary,
        "per_class_metrics": per_class_summary,
    }

    npz_payload: dict[str, Any] = {
        "X_tabular": X_tabular,
        "feature_names": np.array(feature_names),
        "emb_p3": emb_p3,
        "emb_p4": emb_p4,
        "emb_p5": emb_p5,
        "emb_hs": emb_hs,
        "class_max_conf": class_max_conf,
        "y_loss_total": y_loss_total,
        "y_loss_box": y_loss_box,
        "y_loss_cls": y_loss_cls,
        "y_loss_giou": y_loss_giou,
        # Keep y_loss_dfl key alias (= y_loss_giou) for seamless compatibility with LossPredictorNet
        "y_loss_dfl": y_loss_giou,
        "num_gt_boxes": np.array(num_gt_list, dtype=np.int32),
        "image_ids": np.array(image_ids),
        "splits": np.array(split_names),
        "metadata_json": np.array(json.dumps(metadata)),
    }
    if with_labels and len(img_p_025_list) == len(image_ids):
        npz_payload["img_precision_at_025"] = np.array(img_p_025_list, dtype=np.float32)
        npz_payload["img_recall_at_025"] = np.array(img_r_025_list, dtype=np.float32)
        npz_payload["img_f1_at_025"] = np.array(img_f1_025_list, dtype=np.float32)
    # Persist compact labeled reference banks in trainval .npz so --ref-npz carries them to test
    if local_hs_obj_embs is not None and local_hs_obj_labels is not None:
        npz_payload["ref_hs_obj_embs"] = local_hs_obj_embs
        npz_payload["ref_hs_obj_labels"] = local_hs_obj_labels
    if local_dino_roi_embs is not None and local_dino_roi_labels is not None:
        npz_payload["ref_dino_roi_embs"] = local_dino_roi_embs
        npz_payload["ref_dino_roi_labels"] = local_dino_roi_labels
    if int(np.sum(train_cls_counts)) > 0:
        npz_payload["ref_train_cls_counts"] = train_cls_counts
    if int(np.sum(val_cls_loss_cnt)) > 0:
        npz_payload["ref_val_cls_loss_sum"] = val_cls_loss_sum
        npz_payload["ref_val_cls_loss_cnt"] = val_cls_loss_cnt

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, **npz_payload)

    print("\n=== RF-DETR Extraction Complete ===")
    print(f"Saved .npz:     {out_npz.resolve()}")
    print(f"X_tabular:      {X_tabular.shape} ({len(feature_names)} RF-DETR-native features)")
    print(f"Embeddings:     P3={emb_p3.shape}, P4={emb_p4.shape}, P5={emb_p5.shape}, HS={emb_hs.shape}")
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
            f"                cw_bce={em['spearman_cls_bce_ent']:.4f} | "
            f"loc_unc={em['spearman_dfl_ent']:.4f} | "
            f"tta_giou={em['spearman_tta_loc']:.4f} | "
            f"hs_novelty={em['spearman_novelty_1nn']:.4f} | "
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
        description="Extract RF-DETR-native Active Learning features and per-image losses into a .npz file."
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
        help="Disable horizontal-flip & scale-jitter TTA epistemic consistency features (~3x faster)",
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

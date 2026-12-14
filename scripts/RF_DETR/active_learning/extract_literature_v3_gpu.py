#!/usr/bin/env python3
"""Unified Single-Pass GPU Extractor for Literature V3 Features (84 features: Families A, B, C, G).

Extracts all 84 strictly inference-time (100% label-free) GPU & image-domain literature features
in ONE unified batched pass per dataset split — eliminating duplicate 384px & 512px forward passes:

  - Family A (15): High-Resolution (512px) Upscale TTA (False-Negative & Small-Object Discovery)
  - Family B (25): LAAL Noise+Photometric TTA, ViT Half-Patch Shift Equivariance & 5-View BALD MI
  - Family C (16): Box-Edge Gradient Alignment, Rosenholtz Visual Clutter, Roy NMS & DETR Competition
  - Family G (28): SAHI 2x2 Overlapping Tiling (1.56x zoom), 512px Mirror Consistency & 320px Scale-Cliff

Automatically resolves RF-DETR variant (Nano/Small/Base/Medium/Large), resolution, and num_classes
from the trained checkpoint via `rfdetr.from_checkpoint(...)`.

Usage:
    # Single split (matching AL loop paths)
    python scripts/RF_DETR/active_learning/extract_literature_v3_gpu.py \
        --weights runs/rf_detr/training/run/weights/best.pth \
        --data-dir data_bench_al \
        --ref-npz data_bench_al/al_features_rf_detr_trainval.npz \
        --out data_bench_al/lit_v3_gpu_features_trainval.npz

    # Multiple splits at once (default names al_features_rf_detr_<split>.npz -> lit_v3_gpu_features_<split>.npz)
    python scripts/RF_DETR/active_learning/extract_literature_v3_gpu.py \
        --weights runs/rf_detr/training/run/weights/best.pth \
        --data-dir data_bench_al \
        --splits trainval pool test_eval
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
    IMAGENET_MEAN,
    IMAGENET_STD,
    _normalize_device_str,
    load_rgb_image,
    square_resize_numpy,
    unpack_rfdetr_outputs_batch,
    weighted_mean,
)
from extract_literature_features import (  # noqa: E402
    _binary_entropy,
    _compute_detr_query_and_geometry_feats,
    _compute_visual_clutter_and_box_alignment,
    _match_views_full,
    _view_fg_prob_and_energy,
)
from extract_sahi_multiscale_features import (  # noqa: E402
    SAHI_TILES,
    _merge_sahi_tiles,
)

FAMILY_G_NAMES: list[str] = [
    # SAHI 2x2 Tiling (14)
    "lit_sahi_unmatched_prob_sum",
    "lit_sahi_unmatched_prob_max",
    "lit_sahi_unmatched_small_prob_sum",
    "lit_sahi_det_count_gain",
    "lit_sahi_soft_obj_gain",
    "lit_sahi_hungarian_cost_mean",
    "lit_sahi_hungarian_cost_max",
    "lit_sahi_giou_instab_cw",
    "lit_sahi_box_l1_cw",
    "lit_sahi_cls_jsd_cw",
    "lit_sahi_fg_prob_mean",
    "lit_sahi_free_energy_cw",
    "lit_sahi_expected_iabce",
    "lit_sahi_tile_overlap_disagree",
    # High-Res 512px Mirror Self-Consistency (6)
    "lit_hi512_flip_hungarian_cost_mean",
    "lit_hi512_flip_giou_instab_cw",
    "lit_hi512_flip_box_l1_cw",
    "lit_hi512_flip_fg_prob_mean",
    "lit_hi512_flip_free_energy_cw",
    "lit_hi512_flip_expected_iabce",
    # 320px Scale-Cliff & 4-Scale Pyramid Gradient (8)
    "lit_lo320_hungarian_cost_mean",
    "lit_lo320_giou_instab_cw",
    "lit_lo320_box_l1_cw",
    "lit_lo320_free_energy_cw",
    "lit_lo320_expected_iabce",
    "lit_scale_slope_fg_prob",
    "lit_scale_slope_free_energy",
    "lit_scale_tri_giou_mean",
]


def _resolve_scale_resolutions(base_res: int, hi_res: int, lo_res: int) -> tuple[int, int]:
    """Resolve high-res upscale and low-res scale-cliff resolutions compatible with DINOv2 windows."""
    if hi_res <= 0:
        hi_res = 512 if base_res == 384 else max(base_res + 64, int(round(base_res * 4.0 / 3.0 / 32.0)) * 32)
    if lo_res <= 0:
        lo_res = 320 if base_res == 384 else max(192, int(round(base_res * 5.0 / 6.0 / 32.0)) * 32)
    return int(hi_res), int(lo_res)


def _locate_image(data_dir: Path, split: str, image_id: str) -> Path:
    p = data_dir / split / "images" / f"{image_id}.jpg"
    if p.is_file():
        return p
    img_dir = data_dir / split / "images"
    if img_dir.is_dir():
        matches = list(img_dir.glob(f"{image_id}.*"))
        if matches:
            return matches[0]
    raise FileNotFoundError(f"Missing image for {split}/{image_id} in {data_dir}")


def extract_unified_v3_for_npz(
    mdl: torch.nn.Module,
    ref_npz_path: Path,
    data_dir: Path,
    out_npz_path: Path,
    resolution: int = 384,
    hi_resolution: int = 0,
    lo_resolution: int = 0,
    nc: int = 20,
    batch_size: int = 16,
    workers: int = 8,
    max_samples: int = 0,
    device: torch.device | str = "cuda",
) -> Path:
    """Run one unified GPU pass computing all 84 literature v3 features (Families A, B, C, G)."""
    dev = torch.device(device)
    hi_res, lo_res = _resolve_scale_resolutions(resolution, hi_resolution, lo_resolution)

    ref = np.load(ref_npz_path, allow_pickle=False)
    image_ids = [str(x) for x in ref["image_ids"]]
    splits = [str(x) for x in ref["splits"]]
    if max_samples > 0:
        image_ids = image_ids[:max_samples]
        splits = splits[:max_samples]
    n_total = len(image_ids)
    if n_total == 0:
        raise ValueError(f"Reference .npz has 0 samples: {ref_npz_path}")

    items = [(sp, iid, _locate_image(data_dir, sp, iid)) for sp, iid in zip(splits, image_ids)]

    def _prep(
        item: tuple[str, str, Path],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[np.ndarray]]:
        rgb = load_rgb_image(item[2])
        h0, w0 = rgb.shape[:2]
        sq_base = square_resize_numpy(rgb, resolution=resolution)
        sq_hi = square_resize_numpy(rgb, resolution=hi_res)
        sq_lo = square_resize_numpy(rgb, resolution=lo_res)
        tiles: list[np.ndarray] = []
        for x0, y0, x1, y1 in SAHI_TILES:
            ix0, iy0 = int(round(x0 * w0)), int(round(y0 * h0))
            ix1 = max(ix0 + 2, int(round(x1 * w0)))
            iy1 = max(iy0 + 2, int(round(y1 * h0)))
            tiles.append(square_resize_numpy(rgb[iy0:iy1, ix0:ix1], resolution=resolution))
        return sq_base, sq_hi, sq_lo, tiles

    mean_t = torch.tensor(IMAGENET_MEAN, device=dev, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(IMAGENET_STD, device=dev, dtype=torch.float32).view(1, 3, 1, 1)
    rng_gen = torch.Generator(device=dev)
    rng_gen.manual_seed(2026)

    shift_px = 8  # Exact half-patch shift for DINOv2 16x16 patches
    use_amp = dev.type == "cuda"
    rows: list[dict[str, float]] = []
    t0 = time.perf_counter()

    print(
        f"[lit-v3-gpu] Extracting 84 features (A+B+C+G) | ref={ref_npz_path.name} "
        f"| N={n_total} | res={lo_res}/{resolution}/{hi_res}+SAHI(2x2) | batch={batch_size} | dev={dev}",
        flush=True,
    )

    executor = ThreadPoolExecutor(max_workers=max(1, workers))
    try:
        with torch.no_grad():
            for start in range(0, n_total, batch_size):
                batch_items = items[start : start + batch_size]
                prepped = list(executor.map(_prep, batch_items))
                cur_bs = len(prepped)

                imgs_base_np = np.stack([p[0] for p in prepped], axis=0)  # [B, res, res, 3]
                imgs_hi_np = np.stack([p[1] for p in prepped], axis=0)    # [B, hi, hi, 3]
                imgs_lo_np = np.stack([p[2] for p in prepped], axis=0)    # [B, lo, lo, 3]
                tiles_flat = [t for p in prepped for t in p[3]]

                x_base_01 = (
                    torch.from_numpy(imgs_base_np)
                    .permute(0, 3, 1, 2)
                    .to(device=dev, dtype=torch.float32)
                    / 255.0
                )
                x_hi_01 = (
                    torch.from_numpy(imgs_hi_np)
                    .permute(0, 3, 1, 2)
                    .to(device=dev, dtype=torch.float32)
                    / 255.0
                )
                x_lo_01 = (
                    torch.from_numpy(imgs_lo_np)
                    .permute(0, 3, 1, 2)
                    .to(device=dev, dtype=torch.float32)
                    / 255.0
                )
                x_sahi_01 = (
                    torch.from_numpy(np.stack(tiles_flat, axis=0))
                    .permute(0, 3, 1, 2)
                    .to(device=dev, dtype=torch.float32)
                    / 255.0
                )

                # View 0: Base native resolution
                x_v0 = (x_base_01 - mean_t) / std_t
                # View 1: Horizontal Flip at native resolution
                x_v1 = torch.flip(x_v0, dims=[3])
                # View 2: High-Resolution (512px) upscale & View 2f: High-Res Mirror
                x_v2 = (x_hi_01 - mean_t) / std_t
                x_v2f = torch.flip(x_v2, dims=[3])
                # View 3: LAAL Gaussian Noise (sigma=0.055) + Photometric Contrast/Gamma
                noise = torch.randn(x_base_01.shape, generator=rng_gen, device=dev, dtype=torch.float32) * 0.055
                x_laal_01 = torch.clamp(
                    torch.pow(torch.clamp(x_base_01, 1e-4, 1.0), 1.18) * 0.88 + 0.04 + noise,
                    0.0,
                    1.0,
                )
                x_v3 = (x_laal_01 - mean_t) / std_t
                # View 4: ViT Half-Patch Shift (+8px, +8px reflect-pad crop)
                x_pad = F.pad(x_base_01, (shift_px, 0, shift_px, 0), mode="reflect")
                x_v4 = (x_pad[:, :, :resolution, :resolution] - mean_t) / std_t
                # View 5: Low-Resolution (320px) Scale-Cliff
                x_v5 = (x_lo_01 - mean_t) / std_t
                # View 6: 4x SAHI overlapping tiles packed into [4*B, 3, res, res]
                x_v6 = (x_sahi_01 - mean_t) / std_t

                if use_amp:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        out_v0 = mdl(x_v0)
                        out_v1 = mdl(x_v1)
                        out_v2 = mdl(x_v2)
                        out_v2f = mdl(x_v2f)
                        out_v3 = mdl(x_v3)
                        out_v4 = mdl(x_v4)
                        out_v5 = mdl(x_v5)
                        out_v6 = mdl(x_v6)
                else:
                    out_v0 = mdl(x_v0)
                    out_v1 = mdl(x_v1)
                    out_v2 = mdl(x_v2)
                    out_v2f = mdl(x_v2f)
                    out_v3 = mdl(x_v3)
                    out_v4 = mdl(x_v4)
                    out_v5 = mdl(x_v5)
                    out_v6 = mdl(x_v6)

                v0_xy, v0_cx, v0_p, v0_l = unpack_rfdetr_outputs_batch(out_v0, nc=nc, imgsz=resolution)
                v1_xy, v1_cx, v1_p, v1_l = unpack_rfdetr_outputs_batch(out_v1, nc=nc, imgsz=resolution)
                v2_xy, v2_cx, v2_p, v2_l = unpack_rfdetr_outputs_batch(out_v2, nc=nc, imgsz=resolution)
                v2f_xy, v2f_cx, v2f_p, v2f_l = unpack_rfdetr_outputs_batch(out_v2f, nc=nc, imgsz=resolution)
                v3_xy, v3_cx, v3_p, v3_l = unpack_rfdetr_outputs_batch(out_v3, nc=nc, imgsz=resolution)
                v4_xy, v4_cx, v4_p, v4_l = unpack_rfdetr_outputs_batch(out_v4, nc=nc, imgsz=resolution)
                v5_xy, v5_cx, v5_p, v5_l = unpack_rfdetr_outputs_batch(out_v5, nc=nc, imgsz=resolution)
                _, v6_cx, v6_p, v6_l = unpack_rfdetr_outputs_batch(out_v6, nc=nc, imgsz=resolution)

                # Un-flip View 1 (native flip) boxes
                v1_fin_cx = v1_cx[-1].copy()
                v1_fin_cx[..., 0] = 1.0 - v1_fin_cx[..., 0]
                v1_fin_xy = v1_xy[-1].copy()
                old_x1 = v1_fin_xy[..., 0].copy()
                v1_fin_xy[..., 0] = resolution - v1_fin_xy[..., 2]
                v1_fin_xy[..., 2] = resolution - old_x1

                # Un-flip View 2f (512px flip) boxes
                v2f_fin_cx = v2f_cx[-1].copy()
                v2f_fin_cx[..., 0] = 1.0 - v2f_fin_cx[..., 0]
                v2f_fin_xy = v2f_xy[-1].copy()
                old_hx1 = v2f_fin_xy[..., 0].copy()
                v2f_fin_xy[..., 0] = resolution - v2f_fin_xy[..., 2]
                v2f_fin_xy[..., 2] = resolution - old_hx1

                # Un-shift View 4 (ViT half-patch shift) boxes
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
                    b2f_xy, b2f_cx, p2f = v2f_fin_xy[bi], v2f_fin_cx[bi], v2f_p[-1][bi]
                    b3_xy, b3_cx, p3 = v3_xy[-1][bi], v3_cx[-1][bi], v3_p[-1][bi]
                    b5_xy, b5_cx, p5 = v5_xy[-1][bi], v5_cx[-1][bi], v5_p[-1][bi]

                    # Merge 4 SAHI tiles for image bi
                    t_lo, t_hi = bi * 4, (bi + 1) * 4
                    sahi_xy, sahi_cx, sahi_p, sahi_l, sahi_ov_dis = _merge_sahi_tiles(
                        [v6_cx[-1][k] for k in range(t_lo, t_hi)],
                        [v6_p[-1][k] for k in range(t_lo, t_hi)],
                        [v6_l[-1][k] for k in range(t_lo, t_hi)],
                        resolution=resolution,
                    )

                    # Bipartite Hungarian view matchings (m_hi reused across Families A, B, and G!)
                    m_flip = _match_views_full(b0_xy, b0_cx, p0, v1_fin_xy[bi], v1_fin_cx[bi], v1_p[-1][bi], resolution)
                    m_hi = _match_views_full(b0_xy, b0_cx, p0, b2_xy, b2_cx, p2, resolution)
                    m_noise = _match_views_full(b0_xy, b0_cx, p0, b3_xy, b3_cx, p3, resolution)
                    m_shift = _match_views_full(b0_xy, b0_cx, p0, v4_fin_xy[bi], v4_fin_cx[bi], v4_p[-1][bi], resolution)
                    m_sahi = _match_views_full(b0_xy, b0_cx, p0, sahi_xy, sahi_cx, sahi_p, resolution)
                    m_hif = _match_views_full(b2_xy, b2_cx, p2, b2f_xy, b2f_cx, p2f, resolution)
                    m_lo = _match_views_full(b0_xy, b0_cx, p0, b5_xy, b5_cx, p5, resolution)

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

                    s0 = p0.max(axis=-1)
                    s1 = v1_p[-1][bi].max(axis=-1)
                    s2 = p2.max(axis=-1)
                    s3 = p3.max(axis=-1)
                    s4 = v4_p[-1][bi].max(axis=-1)
                    ss = sahi_p.max(axis=-1) if len(sahi_p) else np.zeros((0,), dtype=np.float32)

                    cnts = np.array(
                        [
                            float(np.sum(s0 >= 0.25)),
                            float(np.sum(s1 >= 0.25)),
                            float(np.sum(s2 >= 0.25)),
                            float(np.sum(s3 >= 0.25)),
                            float(np.sum(s4 >= 0.25)),
                        ],
                        dtype=np.float32,
                    )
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
                        )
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

                    # Family C: Visual clutter & box-edge alignment + DETR query competition
                    vis_feats = _compute_visual_clutter_and_box_alignment(imgs_base_np[bi], b0_xy, s0, resolution)
                    detr_feats = _compute_detr_query_and_geometry_feats(
                        [sb[bi] for sb in v0_xy],
                        [sb[bi] for sb in v0_cx],
                        [sp[bi] for sp in v0_p],
                        [sl[bi] for sl in v0_l],
                    )

                    # Per-view foreground confidence, free energy, expected IABCE
                    p0_fg, fe0_cw, iabce0 = _view_fg_prob_and_energy(p0, v0_l[-1][bi])
                    p1_fg, fe1_cw, iabce1 = _view_fg_prob_and_energy(v1_p[-1][bi], v1_l[-1][bi])
                    p2_fg, fe2_cw, iabce2 = _view_fg_prob_and_energy(p2, v2_l[-1][bi])
                    p2f_fg, fe2f_cw, iabce2f = _view_fg_prob_and_energy(p2f, v2f_l[-1][bi])
                    p3_fg, fe3_cw, iabce3 = _view_fg_prob_and_energy(p3, v3_l[-1][bi])
                    p4_fg, fe4_cw, iabce4 = _view_fg_prob_and_energy(v4_p[-1][bi], v4_l[-1][bi])
                    p5_fg, fe5_cw, iabce5 = _view_fg_prob_and_energy(p5, v5_l[-1][bi])
                    if len(sahi_p) > 0:
                        p_sahi_fg, fe_sahi, iabce_sahi = _view_fg_prob_and_energy(sahi_p, sahi_l)
                    else:
                        p_sahi_fg, fe_sahi, iabce_sahi = 0.0, 2.0, 0.693

                    mv_fe_arr = np.array([fe0_cw, fe1_cw, fe2_cw, fe3_cw, fe4_cw], dtype=np.float32)
                    mv_fg_arr = np.array([p0_fg, p1_fg, p2_fg, p3_fg, p4_fg], dtype=np.float32)
                    mv_iabce_arr = np.array([iabce0, iabce1, iabce2, iabce3, iabce4], dtype=np.float32)

                    row: dict[str, float] = {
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
                        # Family B: LAAL Noise/Photo + ViT Half-Patch Shift + 5-View Consensus (25)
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
                    # Family C (16)
                    row.update(vis_feats)
                    row.update(detr_feats)
                    # Family G: SAHI 2x2 + High-Res Mirror + 320px Scale-Cliff (28)
                    row.update(
                        {
                            "lit_sahi_unmatched_prob_sum": m_sahi["unmatched_pert_sum"],
                            "lit_sahi_unmatched_prob_max": m_sahi["unmatched_pert_max"],
                            "lit_sahi_unmatched_small_prob_sum": m_sahi["unmatched_pert_small_sum"],
                            "lit_sahi_det_count_gain": float(np.sum(ss >= 0.25) - np.sum(s0 >= 0.25)),
                            "lit_sahi_soft_obj_gain": float(np.sum(ss[ss >= 0.05]) - np.sum(s0[s0 >= 0.05])),
                            "lit_sahi_hungarian_cost_mean": m_sahi["hung_mean"],
                            "lit_sahi_hungarian_cost_max": m_sahi["hung_max"],
                            "lit_sahi_giou_instab_cw": m_sahi["giou_cw"],
                            "lit_sahi_box_l1_cw": m_sahi["l1_cw"],
                            "lit_sahi_cls_jsd_cw": m_sahi["jsd_cw"],
                            "lit_sahi_fg_prob_mean": p_sahi_fg,
                            "lit_sahi_free_energy_cw": fe_sahi,
                            "lit_sahi_expected_iabce": iabce_sahi,
                            "lit_sahi_tile_overlap_disagree": sahi_ov_dis,
                            "lit_hi512_flip_hungarian_cost_mean": m_hif["hung_mean"],
                            "lit_hi512_flip_giou_instab_cw": m_hif["giou_cw"],
                            "lit_hi512_flip_box_l1_cw": m_hif["l1_cw"],
                            "lit_hi512_flip_fg_prob_mean": p2f_fg,
                            "lit_hi512_flip_free_energy_cw": fe2f_cw,
                            "lit_hi512_flip_expected_iabce": iabce2f,
                            "lit_lo320_hungarian_cost_mean": m_lo["hung_mean"],
                            "lit_lo320_giou_instab_cw": m_lo["giou_cw"],
                            "lit_lo320_box_l1_cw": m_lo["l1_cw"],
                            "lit_lo320_free_energy_cw": fe5_cw,
                            "lit_lo320_expected_iabce": iabce5,
                            "lit_scale_slope_fg_prob": float(p2_fg - p5_fg),
                            "lit_scale_slope_free_energy": float(fe5_cw - fe2_cw),
                            "lit_scale_tri_giou_mean": float((m_lo["giou_cw"] + m_hi["giou_cw"] + m_sahi["giou_cw"]) / 3.0),
                        }
                    )
                    rows.append(row)

                done = min(start + cur_bs, n_total)
                if done == n_total or done % 512 < batch_size:
                    dt = time.perf_counter() - t0
                    print(
                        f"  [{ref_npz_path.stem}] {done:5d}/{n_total} ({done / max(dt, 1e-3):.1f} img/s)",
                        flush=True,
                    )
    finally:
        executor.shutdown(wait=True)

    feat_names = list(rows[0].keys())
    X_extra = np.array([[r[k] for k in feat_names] for r in rows], dtype=np.float32)
    X_extra = np.nan_to_num(X_extra, nan=0.0, posinf=0.0, neginf=0.0)

    out_npz_path.parent.mkdir(parents=True, exist_ok=True)
    # Save pure unicode arrays (dtype=str, NOT object) so np.load(..., allow_pickle=False) works!
    np.savez_compressed(
        out_npz_path,
        X_extra=X_extra,
        feature_names=np.asarray(feat_names, dtype=str),
        image_ids=np.asarray(image_ids, dtype=str),
        splits=np.asarray(splits, dtype=str),
    )
    print(
        f"[lit-v3-gpu] Saved {out_npz_path} -> shape={X_extra.shape} ({len(feat_names)} features) "
        f"in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    return out_npz_path


def load_rfdetr_from_weights(
    weights: Path,
    device_str: str = "",
    imgsz: int = 0,
) -> tuple[torch.nn.Module, int, int, torch.device]:
    """Load any trained RF-DETR checkpoint dynamically (Nano/Small/Base/Medium/Large)."""
    import rfdetr

    if not weights.is_file():
        raise FileNotFoundError(f"Trained RF-DETR weights not found: {weights}")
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
    return raw_model, resolution, nc, device


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Unified single-pass GPU extractor for Literature V3 features (84 features: A+B+C+G)."
    )
    parser.add_argument("--weights", type=Path, required=True, help="Trained RF-DETR checkpoint (.pth)")
    parser.add_argument("--data-dir", type=Path, required=True, help="Dataset directory containing <split>/images/")
    parser.add_argument(
        "--ref-npz",
        type=Path,
        default=None,
        help="Optional single reference al_features_rf_detr_*.npz (paired with --out)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output .npz path when --ref-npz is given (default: <data-dir>/lit_v3_gpu_features_<stem>.npz)",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["trainval", "pool"],
        help="Split suffixes to extract when --ref-npz is not given (e.g. trainval pool test_eval)",
    )
    parser.add_argument("--imgsz", type=int, default=0, help="Base resolution (0 = checkpoint native resolution)")
    parser.add_argument("--hi-resolution", type=int, default=0, help="High-res TTA resolution (0 = auto, 512 for 384)")
    parser.add_argument("--lo-resolution", type=int, default=0, help="Low-res scale-cliff resolution (0 = auto, 320 for 384)")
    parser.add_argument("--batch-size", type=int, default=16, help="GPU batch size (default: 16)")
    parser.add_argument("--workers", type=int, default=8, help="Image preprocessing threads (default: 8)")
    parser.add_argument("--device", type=str, default="", help="Device: '' (auto), 0, cuda:0, cpu")
    parser.add_argument("--max-samples", type=int, default=0, help="Optional cap on samples for quick smoke testing")
    args = parser.parse_args()

    mdl, resolution, nc, device = load_rfdetr_from_weights(
        weights=args.weights,
        device_str=args.device,
        imgsz=args.imgsz,
    )

    if args.ref_npz is not None:
        if args.out is not None:
            out_p = args.out
        else:
            stem = args.ref_npz.stem
            suffix = stem.replace("al_features_rf_detr_", "") if stem.startswith("al_features_rf_detr_") else stem
            out_p = args.data_dir / f"lit_v3_gpu_features_{suffix}.npz"
        extract_unified_v3_for_npz(
            mdl=mdl,
            ref_npz_path=args.ref_npz,
            data_dir=args.data_dir,
            out_npz_path=out_p,
            resolution=resolution,
            hi_resolution=args.hi_resolution,
            lo_resolution=args.lo_resolution,
            nc=nc,
            batch_size=args.batch_size,
            workers=args.workers,
            max_samples=args.max_samples,
            device=device,
        )
        return

    for sp in args.splits:
        ref_p = args.data_dir / f"al_features_rf_detr_{sp}.npz"
        if not ref_p.is_file():
            print(f"[lit-v3-gpu] Skipping missing split file: {ref_p}", flush=True)
            continue
        out_p = args.data_dir / f"lit_v3_gpu_features_{sp}.npz"
        extract_unified_v3_for_npz(
            mdl=mdl,
            ref_npz_path=ref_p,
            data_dir=args.data_dir,
            out_npz_path=out_p,
            resolution=resolution,
            hi_resolution=args.hi_resolution,
            lo_resolution=args.lo_resolution,
            nc=nc,
            batch_size=args.batch_size,
            workers=args.workers,
            max_samples=args.max_samples,
            device=device,
        )


if __name__ == "__main__":
    main()

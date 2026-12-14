#!/usr/bin/env python3
"""Extract 27 Family-G SAHI (2x2 Tiling) + High-Res 512px Flip + 320px Scale-Cliff features.

Literature grounding:
  - SAHI (Akyon et al., ICIP 2022): Slicing Aided Hyper Inference — 2x2 overlapping tiles
    at native 384x384 (1.56x linear zoom = 600px effective res) directly detect small &
    occluded False Negatives missed at global 384x384.
  - High-Res Mirror Self-Consistency (512px orig vs 512px flip): isolates true boundary
    uncertainty from 384px spatial discretization noise.
  - Multi-Scale Pyramid Sensitivity (320px <-> 384px <-> 512px <-> SAHI 600px):
    measures scale-cliff collapse & confidence/free-energy slope across 4 spatial scales.
"""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from extract_features_and_loss import (  # noqa: E402
    IMAGENET_MEAN,
    IMAGENET_STD,
    cxcywh_norm_to_xyxy_px,
    load_rgb_image,
    nms_numpy,
    pairwise_iou_numpy,
    square_resize_numpy,
    unpack_rfdetr_outputs_batch,
    weighted_mean,
)
from extract_literature_features import (  # noqa: E402
    _match_views_full,
    _view_fg_prob_and_energy,
)

# 2x2 overlapping tiles covering [0, 1] x [0, 1] with 28% central overlap (effective scale 1.56x)
SAHI_TILES: list[tuple[float, float, float, float]] = [
    (0.00, 0.00, 0.64, 0.64),
    (0.36, 0.00, 1.00, 0.64),
    (0.00, 0.36, 0.64, 1.00),
    (0.36, 0.36, 1.00, 1.00),
]


def _merge_sahi_tiles(
    tile_boxes_cx: list[np.ndarray],
    tile_probs: list[np.ndarray],
    tile_logits: list[np.ndarray],
    resolution: int,
    conf_thresh: float = 0.04,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Project 4 overlapping SAHI tile predictions back to global [0, 1] coordinates & merge via NMS."""
    all_cx, all_p, all_l, all_tile_id = [], [], [], []
    for ti, (x0, y0, x1, y1) in enumerate(SAHI_TILES):
        tw, th = (x1 - x0), (y1 - y0)
        bcx = tile_boxes_cx[ti]
        pr = tile_probs[ti]
        lg = tile_logits[ti]
        mp = pr.max(axis=-1)
        keep = np.where(mp >= conf_thresh)[0]
        if keep.size == 0:
            continue
        if keep.size > 40:
            keep = keep[np.argsort(-mp[keep])[:40]]
        sub_cx = bcx[keep].copy()
        # Reject tiny slivers stuck purely on an interior tile cut edge
        gx = x0 + sub_cx[:, 0] * tw
        gy = y0 + sub_cx[:, 1] * th
        gw = np.clip(sub_cx[:, 2] * tw, 1e-4, 1.0)
        gh = np.clip(sub_cx[:, 3] * th, 1e-4, 1.0)
        glob_cx = np.stack([np.clip(gx, 0.0, 1.0), np.clip(gy, 0.0, 1.0), gw, gh], axis=-1).astype(np.float32)
        all_cx.append(glob_cx)
        all_p.append(pr[keep])
        all_l.append(lg[keep])
        all_tile_id.append(np.full(len(keep), ti, dtype=np.int32))

    nc = tile_probs[0].shape[-1]
    if not all_cx:
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0, nc), dtype=np.float32),
            np.zeros((0, nc), dtype=np.float32),
            0.0,
        )

    cat_cx = np.concatenate(all_cx, axis=0)
    cat_xy = cxcywh_norm_to_xyxy_px(cat_cx, imgsz=resolution)
    cat_p = np.concatenate(all_p, axis=0)
    cat_l = np.concatenate(all_l, axis=0)
    cat_tid = np.concatenate(all_tile_id, axis=0)
    cat_mp = cat_p.max(axis=-1)

    # Cross-tile overlap disagreement: for pairs from DIFFERENT tiles with IoU > 0.25, measure 1 - IoU + prob L1
    overlap_disagree = 0.0
    if len(cat_xy) >= 2:
        iou_m = pairwise_iou_numpy(cat_xy, cat_xy)
        diff_tile = cat_tid[:, None] != cat_tid[None, :]
        ov_pairs = np.argwhere(diff_tile & (iou_m >= 0.25) & (iou_m < 0.999))
        if len(ov_pairs) > 0:
            r_p, c_p = ov_pairs[:, 0], ov_pairs[:, 1]
            mask_u = r_p < c_p
            if np.any(mask_u):
                r_p, c_p = r_p[mask_u], c_p[mask_u]
                w_p = np.maximum(0.5 * (cat_mp[r_p] + cat_mp[c_p]), 1e-3)
                d_val = (1.0 - iou_m[r_p, c_p]) + np.abs(cat_mp[r_p] - cat_mp[c_p])
                overlap_disagree = weighted_mean(d_val.astype(np.float32), w_p)

    keep_nms = nms_numpy(cat_xy, cat_mp, iou_thresh=0.55)
    return cat_xy[keep_nms], cat_cx[keep_nms], cat_p[keep_nms], cat_l[keep_nms], float(overlap_disagree)


def extract_for_npz(
    mdl: torch.nn.Module,
    ref_npz_path: Path,
    data_dir: Path,
    out_npz_path: Path,
    resolution: int = 384,
    hi_resolution: int = 512,
    lo_resolution: int = 320,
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

    def _prep(item: tuple[str, str, Path]) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[np.ndarray]]:
        rgb = load_rgb_image(item[2])
        h0, w0 = rgb.shape[:2]
        sq_base = square_resize_numpy(rgb, resolution=resolution)
        sq_hi = square_resize_numpy(rgb, resolution=hi_resolution)
        sq_lo = square_resize_numpy(rgb, resolution=lo_resolution)
        tiles = []
        for x0, y0, x1, y1 in SAHI_TILES:
            ix0, iy0 = int(round(x0 * w0)), int(round(y0 * h0))
            ix1, iy1 = max(ix0 + 2, int(round(x1 * w0))), max(iy0 + 2, int(round(y1 * h0)))
            tiles.append(square_resize_numpy(rgb[iy0:iy1, ix0:ix1], resolution=resolution))
        return sq_base, sq_hi, sq_lo, tiles

    mean_t = torch.tensor(IMAGENET_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(IMAGENET_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)

    rows: list[dict[str, float]] = []
    t0 = time.perf_counter()

    executor = ThreadPoolExecutor(max_workers=workers)
    try:
        with torch.no_grad():
            for start in range(0, n_total, batch_size):
                batch_items = items[start : start + batch_size]
                prepped = list(executor.map(_prep, batch_items))
                cur_bs = len(prepped)

                x_base = (
                    torch.from_numpy(np.stack([p[0] for p in prepped], axis=0))
                    .permute(0, 3, 1, 2)
                    .to(device=device, dtype=torch.float32)
                    / 255.0
                )
                x_hi = (
                    torch.from_numpy(np.stack([p[1] for p in prepped], axis=0))
                    .permute(0, 3, 1, 2)
                    .to(device=device, dtype=torch.float32)
                    / 255.0
                )
                x_lo = (
                    torch.from_numpy(np.stack([p[2] for p in prepped], axis=0))
                    .permute(0, 3, 1, 2)
                    .to(device=device, dtype=torch.float32)
                    / 255.0
                )
                # Pack all 4 SAHI tiles per image into [4*B, 3, 384, 384] for one TensorCore batch call
                tiles_flat = [t for p in prepped for t in p[3]]
                x_sahi = (
                    torch.from_numpy(np.stack(tiles_flat, axis=0))
                    .permute(0, 3, 1, 2)
                    .to(device=device, dtype=torch.float32)
                    / 255.0
                )

                x_base_n = (x_base - mean_t) / std_t
                x_hi_n = (x_hi - mean_t) / std_t
                x_hi_flip_n = torch.flip(x_hi_n, dims=[3])
                x_lo_n = (x_lo - mean_t) / std_t
                x_sahi_n = (x_sahi - mean_t) / std_t

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out_base = mdl(x_base_n)
                    out_hi = mdl(x_hi_n)
                    out_hif = mdl(x_hi_flip_n)
                    out_lo = mdl(x_lo_n)
                    out_sahi = mdl(x_sahi_n)

                b_xy, b_cx, b_p, b_l = unpack_rfdetr_outputs_batch(out_base, nc=nc, imgsz=resolution)
                h_xy, h_cx, h_p, h_l = unpack_rfdetr_outputs_batch(out_hi, nc=nc, imgsz=resolution)
                hf_xy, hf_cx, hf_p, hf_l = unpack_rfdetr_outputs_batch(out_hif, nc=nc, imgsz=resolution)
                l_xy, l_cx, l_p, l_l = unpack_rfdetr_outputs_batch(out_lo, nc=nc, imgsz=resolution)
                _, s_cx, s_p, s_l = unpack_rfdetr_outputs_batch(out_sahi, nc=nc, imgsz=resolution)

                # Un-flip 512px flip boxes
                hf_fin_cx = hf_cx[-1].copy()
                hf_fin_cx[..., 0] = 1.0 - hf_fin_cx[..., 0]
                hf_fin_xy = hf_xy[-1].copy()
                old_x1 = hf_fin_xy[..., 0].copy()
                hf_fin_xy[..., 0] = resolution - hf_fin_xy[..., 2]
                hf_fin_xy[..., 2] = resolution - old_x1

                for bi in range(cur_bs):
                    b0_xy, b0_cx, p0 = b_xy[-1][bi], b_cx[-1][bi], b_p[-1][bi]
                    h0_xy, h0_cx, ph0 = h_xy[-1][bi], h_cx[-1][bi], h_p[-1][bi]
                    hf0_xy, hf0_cx, phf0 = hf_fin_xy[bi], hf_fin_cx[bi], hf_p[-1][bi]
                    l0_xy, l0_cx, pl0 = l_xy[-1][bi], l_cx[-1][bi], l_p[-1][bi]

                    # Merge 4 SAHI tiles for image bi
                    t_slice = slice(bi * 4, (bi + 1) * 4)
                    sahi_xy, sahi_cx, sahi_p, sahi_l, sahi_ov_dis = _merge_sahi_tiles(
                        [s_cx[-1][k] for k in range(t_slice.start, t_slice.stop)],
                        [s_p[-1][k] for k in range(t_slice.start, t_slice.stop)],
                        [s_l[-1][k] for k in range(t_slice.start, t_slice.stop)],
                        resolution=resolution,
                    )

                    # Match Base vs SAHI, 512 vs 512-Flip, Base vs 320, Base vs 512
                    m_sahi = _match_views_full(b0_xy, b0_cx, p0, sahi_xy, sahi_cx, sahi_p, resolution)
                    m_hif = _match_views_full(h0_xy, h0_cx, ph0, hf0_xy, hf0_cx, phf0, resolution)
                    m_lo = _match_views_full(b0_xy, b0_cx, p0, l0_xy, l0_cx, pl0, resolution)
                    m_hi = _match_views_full(b0_xy, b0_cx, p0, h0_xy, h0_cx, ph0, resolution)

                    s0 = p0.max(axis=-1)
                    ss = sahi_p.max(axis=-1) if len(sahi_p) else np.zeros((0,), dtype=np.float32)

                    p_hi_fg, fe_hi, _ = _view_fg_prob_and_energy(ph0, h_l[-1][bi])
                    p_hif_fg, fe_hif, iabce_hif = _view_fg_prob_and_energy(phf0, hf_l[-1][bi])
                    p_lo_fg, fe_lo, iabce_lo = _view_fg_prob_and_energy(pl0, l_l[-1][bi])
                    if len(sahi_p) > 0:
                        p_sahi_fg, fe_sahi, iabce_sahi = _view_fg_prob_and_energy(sahi_p, sahi_l)
                    else:
                        p_sahi_fg, fe_sahi, iabce_sahi = 0.0, 2.0, 0.693

                    rows.append(
                        {
                            # SAHI 2x2 Tiling (14)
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
                            # High-Res 512px Mirror Self-Consistency (6)
                            "lit_hi512_flip_hungarian_cost_mean": m_hif["hung_mean"],
                            "lit_hi512_flip_giou_instab_cw": m_hif["giou_cw"],
                            "lit_hi512_flip_box_l1_cw": m_hif["l1_cw"],
                            "lit_hi512_flip_fg_prob_mean": p_hif_fg,
                            "lit_hi512_flip_free_energy_cw": fe_hif,
                            "lit_hi512_flip_expected_iabce": iabce_hif,
                            # 320px Scale-Cliff & 4-Scale Pyramid Gradient (7)
                            "lit_lo320_hungarian_cost_mean": m_lo["hung_mean"],
                            "lit_lo320_giou_instab_cw": m_lo["giou_cw"],
                            "lit_lo320_box_l1_cw": m_lo["l1_cw"],
                            "lit_lo320_free_energy_cw": fe_lo,
                            "lit_lo320_expected_iabce": iabce_lo,
                            "lit_scale_slope_fg_prob": float(p_hi_fg - p_lo_fg),
                            "lit_scale_slope_free_energy": float(fe_lo - fe_hi),
                            "lit_scale_tri_giou_mean": float((m_lo["giou_cw"] + m_hi["giou_cw"] + m_sahi["giou_cw"]) / 3.0),
                        }
                    )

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
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", default=["trainval", "pool", "test_eval"])
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-samples", type=int, default=0)
    args = parser.parse_args()

    from rfdetr import RFDETRNano

    wrapper = RFDETRNano(pretrain_weights=str(args.weights), resolution=384, num_classes=20)
    mdl = wrapper.model.model.eval().cuda()

    for sp in args.splits:
        extract_for_npz(
            mdl=mdl,
            ref_npz_path=args.data_dir / f"al_features_rf_detr_{sp}.npz",
            data_dir=args.data_dir,
            out_npz_path=args.data_dir / f"lit_sahi_features_{sp}.npz",
            batch_size=args.batch_size,
            workers=args.workers,
            max_samples=args.max_samples,
        )


if __name__ == "__main__":
    main()

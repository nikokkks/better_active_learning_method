#!/usr/bin/env python3
"""Native Torchvision v2 data augmentations for RF-DETR (zero Albumentations/Kornia dependency).

Safely injects bounding-box-preserving photometric transforms (ColorJitter / PhotometricDistort,
RandomGrayscale, RandomAutocontrast, GaussianBlur) before ImageNet normalization, and optional
zero-mean RandomErasing (Cutout) after ImageNet normalization, ONLY on the ``train`` split.

All transform wrappers live at module top-level so PyTorch DataLoader multiprocessing workers
(both ``fork`` and ``spawn``) can pickle them cleanly.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterator

import torch
from torch import Tensor
from torchvision.transforms import v2 as T2

VALID_AUG_PRESETS = ("default", "light", "medium", "medium_no_erase", "strong")


class TargetPreservingImageTransform:
    """Apply a pure image-level torchvision transform while leaving bbox targets untouched."""

    def __init__(self, transform: Any) -> None:
        self.transform = transform

    def __call__(
        self,
        image: Tensor,
        target: dict[str, Any] | None = None,
    ) -> tuple[Tensor, dict[str, Any] | None]:
        return self.transform(image), target


def build_pre_norm_transform(preset: str) -> TargetPreservingImageTransform | None:
    """Build photometric augmentation applied to [0, 1] float32 CHW tensors before Normalize."""
    p = preset.strip().lower()
    if p == "default":
        return None
    if p == "light":
        tf = T2.Compose(
            [
                T2.RandomPhotometricDistort(
                    brightness=(0.85, 1.15),
                    contrast=(0.85, 1.15),
                    saturation=(0.85, 1.15),
                    hue=(-0.03, 0.03),
                    p=0.50,
                ),
                T2.RandomGrayscale(p=0.03),
            ]
        )
        return TargetPreservingImageTransform(tf)
    if p in ("medium", "medium_no_erase"):
        tf = T2.Compose(
            [
                T2.RandomApply(
                    [T2.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.25, hue=0.05)],
                    p=0.75,
                ),
                T2.RandomGrayscale(p=0.05),
                T2.RandomAutocontrast(p=0.10),
                T2.RandomApply([T2.GaussianBlur(kernel_size=3, sigma=(0.1, 1.2))], p=0.15),
            ]
        )
        return TargetPreservingImageTransform(tf)
    if p == "strong":
        tf = T2.Compose(
            [
                T2.RandomApply(
                    [T2.ColorJitter(brightness=0.35, contrast=0.35, saturation=0.35, hue=0.08)],
                    p=0.85,
                ),
                T2.RandomGrayscale(p=0.10),
                T2.RandomAutocontrast(p=0.15),
                T2.RandomApply([T2.GaussianBlur(kernel_size=5, sigma=(0.1, 1.5))], p=0.20),
            ]
        )
        return TargetPreservingImageTransform(tf)
    raise ValueError(f"Unknown aug preset {preset!r}. Choose from {VALID_AUG_PRESETS}.")


def build_post_norm_transform(
    preset: str,
    erasing_p: float | None = None,
) -> TargetPreservingImageTransform | None:
    """Build Cutout/RandomErasing applied after ImageNet Normalize (value=0.0 -> channel mean)."""
    p = preset.strip().lower()
    if erasing_p is not None:
        eff_p = float(erasing_p)
        scale = (0.01, 0.08) if p != "strong" else (0.01, 0.12)
    elif p == "medium":
        eff_p = 0.25
        scale = (0.01, 0.08)
    elif p == "strong":
        eff_p = 0.35
        scale = (0.01, 0.12)
    else:
        eff_p = 0.0
        scale = (0.01, 0.08)

    if eff_p <= 0.0:
        return None
    return TargetPreservingImageTransform(
        T2.RandomErasing(p=eff_p, scale=scale, ratio=(0.3, 3.3), value=0.0)
    )


@contextmanager
def patched_rfdetr_augmentations(
    preset: str = "default",
    erasing_p: float | None = None,
) -> Iterator[None]:
    """Temporarily inject native Torchvision v2 augmentations into RF-DETR's train pipeline."""
    pre_norm = build_pre_norm_transform(preset)
    post_norm = build_post_norm_transform(preset, erasing_p=erasing_p)
    if pre_norm is None and post_norm is None:
        yield
        return

    import rfdetr.datasets.coco as rf_coco

    Compose = rf_coco.Compose
    Normalize = rf_coco.Normalize

    orig_builder = rf_coco._build_torchvision_pipeline

    def _augmented_torchvision_pipeline(
        image_set: str,
        resolution: int,
        scales: list[int],
        *,
        square: bool,
        aug_config: dict[str, dict[str, Any]] | None,
        scale_jitter: bool = True,
        gpu_postprocess: bool,
        keypoint_flip_pairs: list[int] | None,
    ) -> Compose:
        composed = orig_builder(
            image_set,
            resolution,
            scales,
            square=square,
            aug_config=aug_config,
            scale_jitter=scale_jitter,
            gpu_postprocess=gpu_postprocess,
            keypoint_flip_pairs=keypoint_flip_pairs,
        )
        if image_set != "train" or gpu_postprocess:
            return composed

        old_transforms = list(composed.transforms)
        new_transforms: list[Any] = []
        inserted_pre = False
        for t in old_transforms:
            if isinstance(t, Normalize) and pre_norm is not None and not inserted_pre:
                new_transforms.append(pre_norm)
                inserted_pre = True
            new_transforms.append(t)
        if pre_norm is not None and not inserted_pre:
            new_transforms.append(pre_norm)
        if post_norm is not None:
            new_transforms.append(post_norm)
        return Compose(new_transforms)

    rf_coco._build_torchvision_pipeline = _augmented_torchvision_pipeline
    try:
        yield
    finally:
        rf_coco._build_torchvision_pipeline = orig_builder

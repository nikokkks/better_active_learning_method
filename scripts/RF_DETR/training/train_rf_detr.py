#!/usr/bin/env python3
"""Train RF-DETR on the train/val split in data/ and save the best epoch checkpoint.

RF-DETR natively reads the Ultralytics YOLO dataset layout (`data/data.yaml` +
`data/{train,val}/{images,labels}`), evaluates validation mAP50-95 after each epoch,
tracks both live and EMA weights, and saves `checkpoint_best_total.pth` corresponding
to the overall best validation mAP50-95 checkpoint.

Supports full optimization tuning: cosine/step LR schedules, linear warmup, layer-wise
ViT LR decay, weight decay, stochastic depth (`drop_path`), EMA decay/tau, longer
early stopping with configurable `min_delta`, and native Torchvision v2 data
augmentation presets (`default`, `light`, `medium`, `medium_no_erase`, `strong`).

Usage:
    python scripts/RF_DETR/training/train_rf_detr.py
    python scripts/RF_DETR/training/train_rf_detr.py --model nano --epochs 100 --patience 35 \\
        --lr 8e-5 --lr-encoder 1.2e-4 --weight-decay 1e-3 --lr-scheduler cosine \\
        --warmup-epochs 3 --drop-path 0.1 --aug-preset medium --seed 42
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

# Ensure sibling import of tv_augmentations works regardless of CWD
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from tv_augmentations import VALID_AUG_PRESETS, patched_rfdetr_augmentations  # noqa: E402


MODEL_REGISTRY = {
    "nano": "RFDETRNano",
    "small": "RFDETRSmall",
    "base": "RFDETRBase",
    "medium": "RFDETRMedium",
    "large": "RFDETRLarge",
}


def parse_best_epoch(metrics_csv: Path) -> dict[str, Any]:
    """Read PyTorch Lightning / RF-DETR metrics.csv and identify the best epoch by mAP50-95."""
    if not metrics_csv.is_file():
        return {}

    rows: list[dict[str, float]] = []
    with metrics_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for raw_row in reader:
            cleaned: dict[str, float] = {}
            for key, val in raw_row.items():
                if key is None or val is None:
                    continue
                k = key.strip()
                v = val.strip()
                if not v:
                    continue
                try:
                    cleaned[k] = float(v)
                except ValueError:
                    continue
            if cleaned:
                rows.append(cleaned)

    if not rows:
        return {}

    preferred_keys = [
        "val/ema_mAP_50_95",
        "val/mAP_50_95",
        "val/ema_map",
        "val/map",
    ]
    metric_key = ""
    for cand in preferred_keys:
        if any(cand in r for r in rows):
            metric_key = cand
            break
    if not metric_key:
        all_keys = {k for r in rows for k in r}
        candidates = sorted(k for k in all_keys if "map" in k.lower() and "val" in k.lower())
        metric_key = candidates[0] if candidates else ""

    if not metric_key:
        return {}

    valid_rows = [r for r in rows if metric_key in r]
    if not valid_rows:
        return {}

    best_row = max(valid_rows, key=lambda r: r.get(metric_key, float("-inf")))
    prefix = "val/ema_" if "ema_" in metric_key else "val/"
    map50 = best_row.get(f"{prefix}mAP_50") or best_row.get("val/mAP_50")
    map75 = best_row.get(f"{prefix}mAP_75") or best_row.get("val/mAP_75")
    mar = best_row.get(f"{prefix}mAR") or best_row.get("val/mAR")
    f1 = best_row.get("val/F1")
    prec = best_row.get(f"{prefix}precision") or best_row.get("val/precision")
    rec = best_row.get(f"{prefix}recall") or best_row.get("val/recall")

    epochs_seen = [int(r["epoch"]) for r in valid_rows if "epoch" in r]
    return {
        "selection_metric": metric_key,
        "best_epoch": int(best_row["epoch"]) if "epoch" in best_row else None,
        "mAP50-95": best_row.get(metric_key),
        "mAP50": map50,
        "mAP75": map75,
        "mAR": mar,
        "F1": f1,
        "precision": prec,
        "recall": rec,
        "total_epochs_run": (max(epochs_seen) + 1) if epochs_seen else len(valid_rows),
    }


def _instantiate_rfdetr(model_spec: str, device: str, resolution: int) -> tuple[Any, str]:
    """Instantiate an RF-DETR model from a variant name or checkpoint path."""
    import rfdetr

    key = model_spec.strip().lower()
    for short_name in MODEL_REGISTRY:
        if key in (short_name, f"rfdetr-{short_name}", f"rf-detr-{short_name}", f"rf_detr_{short_name}"):
            cls_name = MODEL_REGISTRY[short_name]
            model_cls = getattr(rfdetr, cls_name)
            init_kwargs: dict[str, Any] = {}
            if device:
                init_kwargs["device"] = device
            if resolution > 0:
                init_kwargs["resolution"] = resolution
            return model_cls(**init_kwargs), cls_name

    ckpt_path = Path(model_spec)
    if ckpt_path.is_file():
        load_kwargs: dict[str, Any] = {"trust_checkpoint": True}
        if device:
            load_kwargs["device"] = device
        if resolution > 0:
            load_kwargs["resolution"] = resolution
        model = rfdetr.from_checkpoint(str(ckpt_path), **load_kwargs)
        return model, model.__class__.__name__

    raise ValueError(
        f"Unsupported --model '{model_spec}'. Choose one of {sorted(MODEL_REGISTRY.keys())} "
        "or provide an existing RF-DETR .pth checkpoint path."
    )


def _normalize_device_arg(device: str) -> str:
    d = device.strip()
    if not d:
        return ""
    if d.isdigit():
        return f"cuda:{d}"
    return d


def train_rf_detr(
    data_yaml: Path,
    model_spec: str = "nano",
    epochs: int = 100,
    imgsz: int = 0,
    batch: int = 8,
    grad_accum_steps: int = 2,
    lr: float = 1e-4,
    lr_encoder: float = 1.5e-4,
    weight_decay: float = 1e-4,
    lr_scheduler: str = "step",
    lr_min_factor: float = 0.01,
    lr_drop: int = 100,
    warmup_epochs: float = 0.0,
    lr_vit_layer_decay: float = 0.8,
    lr_component_decay: float = 0.7,
    drop_path: float = 0.0,
    ema_decay: float = 0.993,
    ema_tau: int = 100,
    clip_max_norm: float = 0.1,
    patience: int = 15,
    min_delta: float = 0.001,
    smooth_alpha: float = 0.0,
    aug_preset: str = "default",
    erasing_p: float | None = None,
    scale_jitter: bool = True,
    multi_scale: str = "per-batch",
    expanded_scales: bool = True,
    device: str = "",
    workers: int = 4,
    persistent_workers: bool | None = None,
    pin_memory: bool | None = None,
    seed: int = 42,
    project: Path = Path("runs/rf_detr/training"),
    name: str = "rf_detr",
    exist_ok: bool = False,
    best_out: Path | None = None,
) -> Path:
    if not data_yaml.is_file():
        raise FileNotFoundError(
            f"Dataset YAML not found: {data_yaml}. "
            "Run `python3 scripts/RF_DETR/split_dataset.py` first to generate data/."
        )

    try:
        import rfdetr  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "rfdetr is not installed in the active Python environment. "
            "Install it via `uv pip install \"rfdetr[train]\"`."
        ) from exc

    dataset_dir = data_yaml.parent.resolve()
    save_dir = (project / name).resolve()
    if save_dir.exists() and not exist_ok:
        idx = 2
        while (project / f"{name}{idx}").exists():
            idx += 1
        save_dir = (project / f"{name}{idx}").resolve()
    save_dir.mkdir(parents=True, exist_ok=True)

    # Clear stale metrics.csv when overwriting an existing run dir so parse_best_epoch is exact
    stale_metrics = save_dir / "metrics.csv"
    if exist_ok and stale_metrics.is_file():
        stale_metrics.unlink()

    norm_device = _normalize_device_arg(device)
    model, model_cls_name = _instantiate_rfdetr(model_spec, device=norm_device, resolution=imgsz)
    effective_res = int(getattr(model.model_config, "resolution", imgsz or 384))

    sched_kwargs: dict[str, Any] = {}
    if lr_scheduler.strip().lower() == "cosine":
        sched_kwargs["min_factor"] = float(lr_min_factor)
    elif lr_scheduler.strip().lower() == "step":
        sched_kwargs["lr_drop"] = int(lr_drop)

    train_kwargs: dict[str, Any] = {
        "dataset_dir": str(dataset_dir),
        "dataset_file": "yolo",
        "output_dir": str(save_dir),
        "epochs": epochs,
        "batch_size": batch,
        "grad_accum_steps": grad_accum_steps,
        "lr": lr,
        "lr_encoder": lr_encoder,
        "weight_decay": weight_decay,
        "lr_scheduler": lr_scheduler,
        "lr_scheduler_kwargs": sched_kwargs,
        "warmup_epochs": warmup_epochs,
        "lr_vit_layer_decay": lr_vit_layer_decay,
        "lr_component_decay": lr_component_decay,
        "drop_path": drop_path,
        "ema_decay": ema_decay,
        "ema_tau": ema_tau,
        "clip_max_norm": clip_max_norm,
        "scale_jitter": scale_jitter,
        "multi_scale": multi_scale,
        "expanded_scales": expanded_scales,
        "num_workers": workers,
        "seed": seed,
        "use_ema": True,
        "best_model_metric": "map",
        "smooth_alpha": smooth_alpha,
        "early_stopping": patience > 0,
        "early_stopping_patience": max(1, patience),
        "early_stopping_min_delta": min_delta,
        "early_stopping_use_ema": True,
        "tensorboard": False,
        "wandb": False,
        "mlflow": False,
        "clearml": False,
        "run_test": False,
        "checkpoint_interval": max(10, epochs),
    }
    if imgsz > 0:
        train_kwargs["resolution"] = imgsz
    if norm_device:
        train_kwargs["device"] = norm_device
    if persistent_workers is not None:
        train_kwargs["persistent_workers"] = persistent_workers
    if pin_memory is not None:
        train_kwargs["pin_memory"] = pin_memory

    print(
        f"[train_rf_detr] Variant={model_cls_name} | res={effective_res} | "
        f"epochs={epochs} | batch={batch}x{grad_accum_steps} | "
        f"lr={lr} (enc={lr_encoder}, sched={lr_scheduler}, warmup={warmup_epochs}) | "
        f"wd={weight_decay} | drop_path={drop_path} | ema={ema_decay}/{ema_tau} | "
        f"aug={aug_preset} (erase={erasing_p}) | patience={patience} (min_delta={min_delta}) | "
        f"seed={seed} | data={dataset_dir} | out={save_dir}"
    )

    t0 = time.perf_counter()
    with patched_rfdetr_augmentations(preset=aug_preset, erasing_p=erasing_p):
        model.train(**train_kwargs)
    train_time_sec = time.perf_counter() - t0

    # Locate the winning best checkpoint produced by BestModelCallback
    best_candidates = [
        save_dir / "checkpoint_best_total.pth",
        save_dir / "checkpoint_best_ema.pth",
        save_dir / "checkpoint_best_regular.pth",
        save_dir / "last_ema.pth",
        save_dir / "last.pth",
    ]
    best_src = next((p for p in best_candidates if p.is_file()), None)
    if best_src is None:
        raise FileNotFoundError(
            f"Expected best RF-DETR checkpoint in {save_dir}, but none of "
            f"{[p.name for p in best_candidates]} were created."
        )

    best_pt = save_dir / "weights" / "best.pth"
    best_pt.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_src, best_pt)

    if best_out is not None:
        best_out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_src, best_out)

    best_info = parse_best_epoch(save_dir / "metrics.csv")
    split_info_path = data_yaml.parent / "split_info.json"
    split_info = (
        json.loads(split_info_path.read_text(encoding="utf-8"))
        if split_info_path.is_file()
        else None
    )

    summary = {
        "model": model_spec,
        "model_class": model_cls_name,
        "resolution": effective_res,
        "data_yaml": str(data_yaml.resolve()),
        "save_dir": str(save_dir),
        "raw_best_checkpoint": str(best_src.resolve()),
        "best_weights": str(best_pt.resolve()),
        "copied_best_weights": str(best_out.resolve()) if best_out is not None else None,
        "train_time_sec": round(train_time_sec, 2),
        "hyperparameters": {
            "epochs": epochs,
            "resolution": effective_res,
            "batch": batch,
            "grad_accum_steps": grad_accum_steps,
            "effective_batch": batch * grad_accum_steps,
            "lr": lr,
            "lr_encoder": lr_encoder,
            "weight_decay": weight_decay,
            "lr_scheduler": lr_scheduler,
            "lr_scheduler_kwargs": sched_kwargs,
            "warmup_epochs": warmup_epochs,
            "lr_vit_layer_decay": lr_vit_layer_decay,
            "lr_component_decay": lr_component_decay,
            "drop_path": drop_path,
            "ema_decay": ema_decay,
            "ema_tau": ema_tau,
            "clip_max_norm": clip_max_norm,
            "patience": patience,
            "min_delta": min_delta,
            "smooth_alpha": smooth_alpha,
            "aug_preset": aug_preset,
            "erasing_p": erasing_p,
            "scale_jitter": scale_jitter,
            "multi_scale": multi_scale,
            "expanded_scales": expanded_scales,
            "seed": seed,
        },
        "best_epoch_metrics": best_info,
        "data_split_info": split_info,
    }

    summary_path = save_dir / "best_epoch_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("\n=== RF-DETR Training Complete ===")
    print(f"Run directory: {save_dir}")
    print(f"Best weights:  {best_pt.resolve()} (from {best_src.name})")
    print(f"Wall time:     {train_time_sec:.1f}s ({train_time_sec / 60.0:.2f} min)")
    if best_out is not None:
        print(f"Copied best:   {best_out.resolve()}")
    if best_info:
        map50_95 = best_info.get("mAP50-95")
        map50 = best_info.get("mAP50")
        map75 = best_info.get("mAP75")
        map50_95_str = f"{map50_95:.4f}" if isinstance(map50_95, (int, float)) else "N/A"
        map50_str = f"{map50:.4f}" if isinstance(map50, (int, float)) else "N/A"
        map75_str = f"{map75:.4f}" if isinstance(map75, (int, float)) else "N/A"
        print(
            f"Best epoch:    {best_info.get('best_epoch')} / {best_info.get('total_epochs_run')} "
            f"({best_info.get('selection_metric')} = {map50_95_str}, "
            f"mAP50 = {map50_str}, mAP75 = {map75_str})"
        )
    print(f"Summary JSON:  {summary_path.resolve()}")

    return best_pt


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train RF-DETR on data/train & data/val and save the best epoch by mAP50-95."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/data.yaml"),
        help="Path to YOLO data.yaml (default: data/data.yaml)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="nano",
        help="RF-DETR variant (nano|small|base|medium|large) or .pth checkpoint path (default: nano)",
    )
    parser.add_argument("--epochs", type=int, default=100, help="Max training epochs (default: 100)")
    parser.add_argument(
        "--imgsz",
        type=int,
        default=0,
        help="Optional square input resolution override; 0 = variant native resolution (384 nano, 512 small)",
    )
    parser.add_argument("--batch", type=int, default=8, help="Per-step batch size (default: 8)")
    parser.add_argument(
        "--grad-accum-steps",
        type=int,
        default=2,
        help="Gradient accumulation steps (default: 2 -> effective batch 16)",
    )
    parser.add_argument("--lr", type=float, default=1e-4, help="Decoder/head learning rate (default: 1e-4)")
    parser.add_argument(
        "--lr-encoder",
        type=float,
        default=1.5e-4,
        help="DINOv2 encoder learning rate (default: 1.5e-4)",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=1e-4,
        help="AdamW weight decay (default: 1e-4)",
    )
    parser.add_argument(
        "--lr-scheduler",
        type=str,
        default="step",
        choices=["step", "cosine"],
        help="LR schedule preset: step | cosine (default: step)",
    )
    parser.add_argument(
        "--lr-min-factor",
        type=float,
        default=0.01,
        help="Final LR multiplier for cosine schedule (default: 0.01)",
    )
    parser.add_argument(
        "--lr-drop",
        type=int,
        default=100,
        help="Epoch to drop LR by 10x for step schedule (default: 100)",
    )
    parser.add_argument(
        "--warmup-epochs",
        type=float,
        default=0.0,
        help="Linear warmup duration in epochs (default: 0.0)",
    )
    parser.add_argument(
        "--lr-vit-layer-decay",
        type=float,
        default=0.8,
        help="Layer-wise LR decay for ViT/DINOv2 encoder (default: 0.8)",
    )
    parser.add_argument(
        "--lr-component-decay",
        type=float,
        default=0.7,
        help="Component-wise LR decay across decoder/projector (default: 0.7)",
    )
    parser.add_argument(
        "--drop-path",
        type=float,
        default=0.0,
        help="Peak stochastic depth rate for ViT encoder (default: 0.0)",
    )
    parser.add_argument(
        "--ema-decay",
        type=float,
        default=0.993,
        help="EMA weight decay factor (default: 0.993)",
    )
    parser.add_argument(
        "--ema-tau",
        type=int,
        default=100,
        help="EMA warmup time constant in steps (default: 100)",
    )
    parser.add_argument(
        "--clip-max-norm",
        type=float,
        default=0.1,
        help="Gradient clipping max L2 norm (default: 0.1)",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=15,
        help="Early stopping patience in epochs without mAP improvement; 0 disables (default: 15)",
    )
    parser.add_argument(
        "--min-delta",
        type=float,
        default=0.001,
        help="Minimum mAP50-95 improvement to reset early stopping (default: 0.001)",
    )
    parser.add_argument(
        "--smooth-alpha",
        type=float,
        default=0.0,
        help="Optional EMA smoothing factor on val mAP for best-checkpoint tracking (default: 0.0)",
    )
    parser.add_argument(
        "--aug-preset",
        type=str,
        default="default",
        choices=list(VALID_AUG_PRESETS),
        help="Native Torchvision v2 data augmentation preset for train split (default: default)",
    )
    parser.add_argument(
        "--erasing-p",
        type=float,
        default=None,
        help="Optional override for post-normalization RandomErasing probability (0.0 disables)",
    )
    parser.add_argument(
        "--no-scale-jitter",
        action="store_true",
        help="Disable random crop/scale jitter in RF-DETR's train resize pipeline",
    )
    parser.add_argument(
        "--multi-scale",
        type=str,
        default="per-batch",
        choices=["per-batch", "per-sample", "off"],
        help="RF-DETR multi-scale training mode (default: per-batch)",
    )
    parser.add_argument(
        "--no-expanded-scales",
        action="store_true",
        help="Disable expanded multi-scale candidate resolutions",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="",
        help="Compute device, e.g. '0', 'cuda:0', 'cpu' (default: auto)",
    )
    parser.add_argument("--workers", type=int, default=4, help="Dataloader workers (default: 4)")
    parser.add_argument(
        "--persistent-workers",
        action="store_true",
        help="Keep dataloader workers alive across epochs for faster training",
    )
    parser.add_argument(
        "--pin-memory",
        action="store_true",
        help="Pin CPU memory for faster host-to-GPU transfers",
    )
    parser.add_argument("--seed", type=int, default=42, help="Training random seed (default: 42)")
    parser.add_argument(
        "--project",
        type=Path,
        default=Path("runs/rf_detr/training"),
        help="Output project directory (default: runs/rf_detr/training)",
    )
    parser.add_argument("--name", type=str, default="rf_detr", help="Run name (default: rf_detr)")
    parser.add_argument(
        "--exist-ok",
        action="store_true",
        help="Overwrite existing run directory if it already exists",
    )
    parser.add_argument(
        "--best-out",
        type=Path,
        default=None,
        help="Optional path to copy best checkpoint after training",
    )
    args = parser.parse_args()

    train_rf_detr(
        data_yaml=args.data,
        model_spec=args.model,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        grad_accum_steps=args.grad_accum_steps,
        lr=args.lr,
        lr_encoder=args.lr_encoder,
        weight_decay=args.weight_decay,
        lr_scheduler=args.lr_scheduler,
        lr_min_factor=args.lr_min_factor,
        lr_drop=args.lr_drop,
        warmup_epochs=args.warmup_epochs,
        lr_vit_layer_decay=args.lr_vit_layer_decay,
        lr_component_decay=args.lr_component_decay,
        drop_path=args.drop_path,
        ema_decay=args.ema_decay,
        ema_tau=args.ema_tau,
        clip_max_norm=args.clip_max_norm,
        patience=args.patience,
        min_delta=args.min_delta,
        smooth_alpha=args.smooth_alpha,
        aug_preset=args.aug_preset,
        erasing_p=args.erasing_p,
        scale_jitter=not args.no_scale_jitter,
        multi_scale=args.multi_scale,
        expanded_scales=not args.no_expanded_scales,
        device=args.device,
        workers=args.workers,
        persistent_workers=True if args.persistent_workers else None,
        pin_memory=True if args.pin_memory else None,
        seed=args.seed,
        project=args.project,
        name=args.name,
        exist_ok=args.exist_ok,
        best_out=args.best_out,
    )


if __name__ == "__main__":
    main()

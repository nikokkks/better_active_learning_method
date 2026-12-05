#!/usr/bin/env python3
"""Train RF-DETR on the train/val split in data/ and save the best epoch checkpoint.

RF-DETR natively reads the Ultralytics YOLO dataset layout (`data/data.yaml` +
`data/{train,val}/{images,labels}`), evaluates validation mAP50-95 after each epoch,
tracks both live and EMA weights, and saves `checkpoint_best_total.pth` corresponding
to the overall best validation mAP50-95 checkpoint.

Usage:
    python scripts/RF_DETR/training/train_rf_detr.py
    python scripts/RF_DETR/training/train_rf_detr.py --model nano --epochs 50 --batch 8 --grad-accum-steps 2 --seed 42
    python scripts/RF_DETR/training/train_rf_detr.py --model small --epochs 50 --batch 4 --grad-accum-steps 4
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path
from typing import Any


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

    # Prefer EMA mAP50-95 if logged, else standard val mAP50-95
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
    prec = best_row.get(f"{prefix}precision") or best_row.get("val/precision")
    rec = best_row.get(f"{prefix}recall") or best_row.get("val/recall")

    epochs_seen = [int(r["epoch"]) for r in valid_rows if "epoch" in r]
    return {
        "selection_metric": metric_key,
        "best_epoch": int(best_row["epoch"]) if "epoch" in best_row else None,
        "mAP50-95": best_row.get(metric_key),
        "mAP50": map50,
        "precision": prec,
        "recall": rec,
        "total_epochs_run": (max(epochs_seen) + 1) if epochs_seen else len(valid_rows),
    }


def _instantiate_rfdetr(model_spec: str, device: str, resolution: int) -> tuple[Any, str]:
    """Instantiate an RF-DETR model from a variant name or checkpoint path."""
    import rfdetr

    key = model_spec.strip().lower()
    # Allow aliases like "rf-detr-nano", "rf_detr_nano", "nano"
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
    patience: int = 15,
    device: str = "",
    workers: int = 4,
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

    norm_device = _normalize_device_arg(device)
    model, model_cls_name = _instantiate_rfdetr(model_spec, device=norm_device, resolution=imgsz)
    effective_res = int(getattr(model.model_config, "resolution", imgsz or 384))

    train_kwargs: dict[str, Any] = {
        "dataset_dir": str(dataset_dir),
        "dataset_file": "yolo",
        "output_dir": str(save_dir),
        "epochs": epochs,
        "batch_size": batch,
        "grad_accum_steps": grad_accum_steps,
        "lr": lr,
        "lr_encoder": lr_encoder,
        "num_workers": workers,
        "seed": seed,
        "use_ema": True,
        "best_model_metric": "map",
        "early_stopping": patience > 0,
        "early_stopping_patience": max(1, patience),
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

    print(
        f"[train_rf_detr] Variant={model_cls_name} | res={effective_res} | "
        f"epochs={epochs} | batch={batch}x{grad_accum_steps} | lr={lr} | "
        f"patience={patience} | data={dataset_dir} | out={save_dir}"
    )

    model.train(**train_kwargs)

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

    # Mirror YOLO's weights/best.* layout for consistent downstream paths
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
        "hyperparameters": {
            "epochs": epochs,
            "resolution": effective_res,
            "batch": batch,
            "grad_accum_steps": grad_accum_steps,
            "effective_batch": batch * grad_accum_steps,
            "lr": lr,
            "lr_encoder": lr_encoder,
            "patience": patience,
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
    if best_out is not None:
        print(f"Copied best:   {best_out.resolve()}")
    if best_info:
        map50_95 = best_info.get("mAP50-95")
        map50 = best_info.get("mAP50")
        map50_95_str = f"{map50_95:.4f}" if isinstance(map50_95, (int, float)) else "N/A"
        map50_str = f"{map50:.4f}" if isinstance(map50, (int, float)) else "N/A"
        print(
            f"Best epoch:    {best_info.get('best_epoch')} / {best_info.get('total_epochs_run')} "
            f"({best_info.get('selection_metric')} = {map50_95_str}, "
            f"mAP50 = {map50_str})"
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
        "--patience",
        type=int,
        default=15,
        help="Early stopping patience in epochs without mAP improvement; 0 disables (default: 15)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="",
        help="Compute device, e.g. '0', 'cuda:0', 'cpu' (default: auto)",
    )
    parser.add_argument("--workers", type=int, default=4, help="Dataloader workers (default: 4)")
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
        help="Optional path to copy best checkpoint after training (e.g. runs/rf_detr/training/best_rf_detr.pth)",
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
        patience=args.patience,
        device=args.device,
        workers=args.workers,
        seed=args.seed,
        project=args.project,
        name=args.name,
        exist_ok=args.exist_ok,
        best_out=args.best_out,
    )


if __name__ == "__main__":
    main()

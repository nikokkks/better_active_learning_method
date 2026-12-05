#!/usr/bin/env python3
"""Train YOLO12n on the train/val split in data/ and save the best epoch checkpoint.

Ultralytics evaluates the validation set after each epoch and automatically saves
`weights/best.pt` corresponding to the epoch achieving the highest object detection
fitness metric (`mAP50-95`, i.e. `metrics/mAP50-95(B)`).

Usage:
    python scripts/yolov12/training/train_yolo12n.py
    python scripts/yolov12/training/train_yolo12n.py --epochs 100 --batch 16 --imgsz 640 --seed 42
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path
from typing import Any


def parse_best_epoch(results_csv: Path) -> dict[str, Any]:
    """Read Ultralytics results.csv and identify the best epoch by mAP50-95."""
    if not results_csv.is_file():
        return {}

    rows: list[dict[str, float]] = []
    with results_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for raw_row in reader:
            cleaned: dict[str, float] = {}
            for key, val in raw_row.items():
                if key is None or val is None:
                    continue
                k = key.strip()
                v = val.strip()
                try:
                    cleaned[k] = float(v)
                except ValueError:
                    continue
            if cleaned:
                rows.append(cleaned)

    if not rows:
        return {}

    metric_key = "metrics/mAP50-95(B)"
    if metric_key not in rows[0]:
        # Fallback if Ultralytics column naming differs
        candidates = [k for k in rows[0] if "mAP50-95" in k]
        metric_key = candidates[0] if candidates else ""

    if not metric_key:
        return {}

    best_row = max(rows, key=lambda r: r.get(metric_key, float("-inf")))
    return {
        "selection_metric": metric_key,
        "best_epoch": int(best_row["epoch"]) if "epoch" in best_row else None,
        "mAP50-95": best_row.get(metric_key),
        "mAP50": best_row.get("metrics/mAP50(B)"),
        "precision": best_row.get("metrics/precision(B)"),
        "recall": best_row.get("metrics/recall(B)"),
        "total_epochs_run": len(rows),
    }


def train_yolo12n(
    data_yaml: Path,
    model_weights: str = "yolo12n.pt",
    epochs: int = 100,
    imgsz: int = 640,
    batch: int = 16,
    patience: int = 25,
    device: str = "",
    workers: int = 4,
    seed: int = 42,
    project: Path = Path("runs/training"),
    name: str = "yolo12n",
    exist_ok: bool = False,
    best_out: Path | None = None,
) -> Path:
    if not data_yaml.is_file():
        raise FileNotFoundError(
            f"Dataset YAML not found: {data_yaml}. "
            "Run `python3 scripts/yolov12/split_dataset.py` first to generate data/."
        )

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise ImportError(
            "Ultralytics is not installed in the active Python environment. "
            "Install it (with PyTorch CUDA) via e.g. `uv pip install ultralytics`."
        ) from exc

    model = YOLO(model_weights)

    train_kwargs: dict[str, Any] = {
        "data": str(data_yaml.resolve()),
        "epochs": epochs,
        "imgsz": imgsz,
        "batch": batch,
        "patience": patience,
        "workers": workers,
        "seed": seed,
        "deterministic": True,
        "project": str(project.resolve()),
        "name": name,
        "exist_ok": exist_ok,
        "save": True,
        "val": True,
        "plots": True,
    }
    if device:
        train_kwargs["device"] = device

    model.train(**train_kwargs)

    save_dir = Path(model.trainer.save_dir)
    best_pt = save_dir / "weights" / "best.pt"
    if not best_pt.is_file():
        raise FileNotFoundError(f"Expected best checkpoint at {best_pt}, but it was not created.")

    if best_out is not None:
        best_out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_pt, best_out)

    best_info = parse_best_epoch(save_dir / "results.csv")
    split_info_path = data_yaml.parent / "split_info.json"
    split_info = (
        json.loads(split_info_path.read_text(encoding="utf-8"))
        if split_info_path.is_file()
        else None
    )

    summary = {
        "model": model_weights,
        "data_yaml": str(data_yaml.resolve()),
        "save_dir": str(save_dir.resolve()),
        "best_weights": str(best_pt.resolve()),
        "copied_best_weights": str(best_out.resolve()) if best_out is not None else None,
        "hyperparameters": {
            "epochs": epochs,
            "imgsz": imgsz,
            "batch": batch,
            "patience": patience,
            "seed": seed,
        },
        "best_epoch_metrics": best_info,
        "data_split_info": split_info,
    }

    summary_path = save_dir / "best_epoch_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("\n=== Training Complete ===")
    print(f"Run directory: {save_dir.resolve()}")
    print(f"Best weights:  {best_pt.resolve()}")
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
        description="Train YOLO12n on data/train & data/val and save the best epoch by mAP50-95."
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
        default="yolo12n.pt",
        help="Model weights or config (default: yolo12n.pt)",
    )
    parser.add_argument("--epochs", type=int, default=100, help="Max training epochs (default: 100)")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size (default: 640)")
    parser.add_argument("--batch", type=int, default=16, help="Batch size (default: 16)")
    parser.add_argument(
        "--patience",
        type=int,
        default=25,
        help="Early stopping patience in epochs without mAP improvement (default: 25)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="",
        help="Compute device, e.g. '0', 'cpu' (default: auto)",
    )
    parser.add_argument("--workers", type=int, default=4, help="Dataloader workers (default: 4)")
    parser.add_argument("--seed", type=int, default=42, help="Training random seed (default: 42)")
    parser.add_argument(
        "--project",
        type=Path,
        default=Path("runs/training"),
        help="Output project directory (default: runs/training)",
    )
    parser.add_argument("--name", type=str, default="yolo12n", help="Run name (default: yolo12n)")
    parser.add_argument(
        "--exist-ok",
        action="store_true",
        help="Overwrite existing run directory if it already exists",
    )
    parser.add_argument(
        "--best-out",
        type=Path,
        default=None,
        help="Optional path to copy best.pt after training (e.g. runs/training/best_yolo12n.pt)",
    )
    args = parser.parse_args()

    train_yolo12n(
        data_yaml=args.data,
        model_weights=args.model,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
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

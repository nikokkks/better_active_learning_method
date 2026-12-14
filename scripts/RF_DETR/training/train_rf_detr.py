#!/usr/bin/env python3
"""Train RF-DETR on the train/val split in data/ and save the best epoch checkpoint.

RF-DETR natively reads the Ultralytics YOLO dataset layout (`data/data.yaml` +
`data/{train,val}/{images,labels}`), evaluates validation loss (`val/loss`) and
validation mAP50-95 after each epoch, tracks EMA weights, and saves
`checkpoint_best_total.pth` corresponding to the best epoch according to
`--best-model-metric` (default: `val_loss`, minimum total validation loss).

Supports full optimization tuning: cosine/step LR schedules, linear warmup, layer-wise
ViT LR decay, weight decay, stochastic depth (`drop_path`), EMA decay/tau, longer
early stopping with configurable `min_delta`, and native Torchvision v2 data
augmentation presets (`default`, `light`, `medium`, `medium_no_erase`, `strong`).

Usage:
    python scripts/RF_DETR/training/train_rf_detr.py
    python scripts/RF_DETR/training/train_rf_detr.py --model nano --epochs 100 --patience 35 \\
        --best-model-metric val_loss --lr 3.2e-4 --lr-encoder 4.0e-4 --weight-decay 5e-4 \\
        --lr-scheduler cosine --warmup-epochs 3 --drop-path 0.05 --aug-preset light --seed 42
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import csv
import json
import math
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Iterator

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

VALID_BEST_MODEL_METRICS = ("val_loss", "map", "mar")


@contextmanager
def patched_val_loss_selection(enabled: bool = True) -> Iterator[None]:
    """Patch RF-DETR's trainer builder so best checkpoint & early stopping minimize total `val/loss`.

    RF-DETR natively computes total weighted validation loss (`val/loss` = box + cls + giou + aux + enc)
    on the active evaluation model (EMA weights by default when `use_ema=True` and `eval_base_model=False`)
    whenever `compute_val_loss=True`, but its built-in `BestModelCallback` and `RFDETREarlyStopping` only
    support `mode='max'` on `map`/`mar`. This context manager swaps those two callbacks for exact `mode='min'`
    counterparts monitoring `val/loss` while preserving identical `.pth` checkpoint payloads.
    """
    if not enabled:
        yield
        return

    import torch
    from pytorch_lightning.callbacks import EarlyStopping
    from pytorch_lightning.trainer.states import TrainerFn
    import rfdetr.training as rf_training
    import rfdetr.training.trainer as rf_trainer_mod
    from rfdetr.training.callbacks.best_model import BestModelCallback, RFDETREarlyStopping
    from rfdetr.utilities.state_dict import strip_checkpoint

    class ValLossBestModelCallback(BestModelCallback):
        """Drop-in BestModelCallback selecting the checkpoint with minimum total `val/loss`."""

        def __init__(self, orig: BestModelCallback) -> None:
            super().__init__(
                output_dir=str(orig._output_dir),
                monitor_regular="val/loss",
                monitor_ema="val/loss" if orig._monitor_ema is not None else None,
                run_test=orig._run_test,
                skip_best_epochs=orig._skip_best_epochs,
                smooth_alpha=orig._smooth_alpha,
                evaluates_base_model=orig._evaluates_base_model,
                min_class_support=0,
            )
            self.mode = "min"
            self._best_ema_loss: float = float("inf")
            self._best_regular_loss: float = float("inf")
            self._best_raw_regular_loss: float = float("inf")
            self._best_ema_epoch: int | None = None
            self._best_regular_epoch: int | None = None
            self._smoothed_val_loss: float | None = None

        def state_dict(self) -> dict[str, Any]:
            state = super().state_dict()
            state["_best_ema_loss"] = self._best_ema_loss
            state["_best_regular_loss"] = self._best_regular_loss
            state["_best_raw_regular_loss"] = self._best_raw_regular_loss
            state["_smoothed_val_loss"] = self._smoothed_val_loss
            return state

        def load_state_dict(self, state_dict: dict[str, Any]) -> None:
            state = dict(state_dict)
            for attr, default in (
                ("_best_ema_loss", float("inf")),
                ("_best_regular_loss", float("inf")),
                ("_best_raw_regular_loss", float("inf")),
            ):
                val = state.pop(attr, default)
                setattr(self, attr, float(val) if isinstance(val, (int, float)) and math.isfinite(val) else default)
            sm = state.pop("_smoothed_val_loss", None)
            self._smoothed_val_loss = float(sm) if isinstance(sm, (int, float)) and math.isfinite(sm) else None
            super().load_state_dict(state)

        def on_validation_end(self, trainer: Any, pl_module: Any) -> None:
            if getattr(trainer, "fast_dev_run") or trainer.state.fn != TrainerFn.FITTING or trainer.sanity_checking:
                return
            self._current_pl_module = pl_module

            val_loss_t = trainer.callback_metrics.get("val/loss")
            if val_loss_t is None:
                return
            raw_loss = float(val_loss_t.item()) if torch.is_tensor(val_loss_t) else float(val_loss_t)
            if not math.isfinite(raw_loss):
                return

            if self._smooth_alpha > 0.0:
                self._smoothed_val_loss = (
                    raw_loss
                    if self._smoothed_val_loss is None
                    else self._smooth_alpha * self._smoothed_val_loss + (1.0 - self._smooth_alpha) * raw_loss
                )
                score_loss = self._smoothed_val_loss
            else:
                score_loss = raw_loss

            if trainer.current_epoch < self._skip_best_epochs:
                return
            if not trainer.is_global_zero:
                return

            # When EMA is active and eval_base_model=False (default), validation_step evaluates EMA weights.
            if self._monitor_ema is not None and not self._evaluates_base_model:
                if score_loss < self._best_ema_loss:
                    self._best_ema_loss = score_loss
                    self._best_ema_epoch = int(trainer.current_epoch)
                    self.best_model_score = torch.tensor(raw_loss)
                    self._output_dir.mkdir(parents=True, exist_ok=True)
                    ema_state_dict = self._get_ema_model_state_dict(trainer, pl_module)
                    self._write_ema_checkpoint(
                        trainer, pl_module, ema_state_dict, self._output_dir / "checkpoint_best_ema.pth"
                    )
                    print(
                        f"[val_loss ckpt] Best EMA val/loss improved to {raw_loss:.4f} "
                        f"(epoch {trainer.current_epoch}) -> checkpoint_best_ema.pth"
                    )
                return

            # Fallback when base/live weights are evaluated in validation_step (use_ema=False or eval_base_model=True)
            if score_loss < self._best_regular_loss:
                self._best_regular_loss = score_loss
                self._best_raw_regular_loss = raw_loss
                self._best_regular_epoch = int(trainer.current_epoch)
                self.best_model_score = torch.tensor(raw_loss)
                reg_path = self._output_dir / "checkpoint_best_regular.pth"
                self.best_model_path = str(reg_path)
                self._save_checkpoint(trainer, str(reg_path))
                print(
                    f"[val_loss ckpt] Best regular val/loss improved to {raw_loss:.4f} "
                    f"(epoch {trainer.current_epoch}) -> checkpoint_best_regular.pth"
                )

        def _promote_best_total(self, trainer: Any, pl_module: Any, total_path: Path) -> tuple[bool, bool]:
            ema_path = self._output_dir / "checkpoint_best_ema.pth"
            ema_state_dict: dict[str, Any] | None = None
            if self._monitor_ema is not None:
                self._output_dir.mkdir(parents=True, exist_ok=True)
                ema_state_dict = self._get_ema_model_state_dict(trainer, pl_module)
                if not math.isfinite(self._best_ema_loss) or not ema_path.exists():
                    self._write_ema_checkpoint(trainer, pl_module, ema_state_dict, ema_path)
                    print(f"[val_loss ckpt] Backfilled final EMA weights as {ema_path.name}")

            regular_path = Path(self.best_model_path) if self.best_model_path else None
            best_is_ema = self._monitor_ema is not None and (
                not self._evaluates_base_model or self._best_ema_loss < self._best_raw_regular_loss
            )
            chose_ema = best_is_ema and ema_path.exists()
            best_path = ema_path if chose_ema else regular_path
            best_loss_val = self._best_ema_loss if chose_ema else self._best_raw_regular_loss
            best_epoch_val = self._best_ema_epoch if chose_ema else self._best_regular_epoch

            promoted = False
            if best_path is not None and best_path.exists():
                shutil.copy2(best_path, total_path)
                extra_meta: dict[str, Any] = {
                    "best_total_source": "ema" if chose_ema else "regular",
                    "best_model_metric": "val/loss",
                }
                if math.isfinite(best_loss_val):
                    extra_meta["best_val_loss"] = float(best_loss_val)
                strip_checkpoint(total_path, extra_metadata=extra_meta)
                promoted = True
                loss_str = f"{best_loss_val:.4f}" if math.isfinite(best_loss_val) else "N/A"
                print(
                    f"[val_loss ckpt] Best total checkpoint saved from {'EMA' if chose_ema else 'regular'} "
                    f"(val/loss={loss_str}, epoch={best_epoch_val})"
                )

            if self._monitor_ema is not None and ema_state_dict is not None:
                self._write_ema_checkpoint(trainer, pl_module, ema_state_dict, self._output_dir / "last_ema.pth")
            return promoted, chose_ema

    class ValLossEarlyStopping(EarlyStopping):
        """Early stopping callback monitoring minimum total `val/loss` with optional skip_best_epochs."""

        def __init__(self, orig: RFDETREarlyStopping) -> None:
            super().__init__(
                monitor="val/loss",
                mode="min",
                patience=int(orig.patience),
                min_delta=abs(float(orig.min_delta)),
                check_on_train_epoch_end=False,
                verbose=bool(orig.verbose),
                check_finite=True,
                strict=False,
                log_rank_zero_only=True,
            )
            self._skip_best_epochs = int(getattr(orig, "_skip_best_epochs", 0))

        def on_validation_end(self, trainer: Any, pl_module: Any) -> None:
            if trainer.current_epoch < self._skip_best_epochs:
                return
            if "val/loss" not in trainer.callback_metrics:
                return
            super().on_validation_end(trainer, pl_module)

    orig_build_trainer = rf_trainer_mod.build_trainer

    def _wrapped_build_trainer(*args: Any, **kwargs: Any) -> Any:
        trainer = orig_build_trainer(*args, **kwargs)
        new_callbacks = []
        swapped_best = False
        swapped_es = False
        for cb in trainer.callbacks:
            if isinstance(cb, BestModelCallback) and not isinstance(cb, ValLossBestModelCallback):
                new_callbacks.append(ValLossBestModelCallback(cb))
                swapped_best = True
            elif isinstance(cb, RFDETREarlyStopping):
                new_callbacks.append(ValLossEarlyStopping(cb))
                swapped_es = True
            else:
                new_callbacks.append(cb)
        if swapped_best or swapped_es:
            trainer.callbacks = new_callbacks
            print(
                f"[val_loss ckpt] Enabled total val/loss (mode=min) monitoring "
                f"(best_ckpt={swapped_best}, early_stopping={swapped_es})"
            )
        return trainer

    rf_trainer_mod.build_trainer = _wrapped_build_trainer
    rf_training.build_trainer = _wrapped_build_trainer
    try:
        yield
    finally:
        rf_trainer_mod.build_trainer = orig_build_trainer
        rf_training.build_trainer = orig_build_trainer


def parse_best_epoch(metrics_csv: Path, best_model_metric: str = "val_loss") -> dict[str, Any]:
    """Read PyTorch Lightning / RF-DETR metrics.csv and identify the best epoch.

    When `best_model_metric == 'val_loss'`, picks the epoch with the minimum total
    validation loss (`val/loss`). Otherwise maximizes `val/ema_mAP_50_95` (or `val/ema_mAR`).
    Rows sharing the same epoch index (val row + train row in PTL CSVLogger) are merged first.
    """
    if not metrics_csv.is_file():
        return {}

    merged_by_epoch: dict[int, dict[str, float]] = {}
    fallback_rows: list[dict[str, float]] = []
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
            if not cleaned:
                continue
            if "epoch" in cleaned:
                ep = int(cleaned["epoch"])
                merged_by_epoch.setdefault(ep, {}).update(cleaned)
            else:
                fallback_rows.append(cleaned)

    rows = [merged_by_epoch[ep] for ep in sorted(merged_by_epoch)] if merged_by_epoch else fallback_rows
    if not rows:
        return {}

    mode_key = best_model_metric.strip().lower()
    use_min = False
    metric_key = ""

    if mode_key == "val_loss" and any("val/loss" in r for r in rows):
        metric_key = "val/loss"
        use_min = True
    elif mode_key == "mar":
        for cand in ("val/ema_mAR", "val/mAR"):
            if any(cand in r for r in rows):
                metric_key = cand
                break
    if not metric_key:
        for cand in ("val/ema_mAP_50_95", "val/mAP_50_95", "val/ema_map", "val/map"):
            if any(cand in r for r in rows):
                metric_key = cand
                break
    if not metric_key:
        all_keys = {k for r in rows for k in r}
        candidates = sorted(k for k in all_keys if "map" in k.lower() and "val" in k.lower())
        metric_key = candidates[0] if candidates else ""

    if not metric_key:
        return {}

    valid_rows = [r for r in rows if metric_key in r and math.isfinite(r[metric_key])]
    if not valid_rows:
        return {}

    best_row = (
        min(valid_rows, key=lambda r: r.get(metric_key, float("inf")))
        if use_min
        else max(valid_rows, key=lambda r: r.get(metric_key, float("-inf")))
    )

    has_ema_map = "val/ema_mAP_50_95" in best_row
    prefix = "val/ema_" if has_ema_map else "val/"
    map50_95 = best_row.get(f"{prefix}mAP_50_95") or best_row.get("val/mAP_50_95")
    map50 = best_row.get(f"{prefix}mAP_50") or best_row.get("val/mAP_50")
    map75 = best_row.get(f"{prefix}mAP_75") or best_row.get("val/mAP_75")
    mar = best_row.get(f"{prefix}mAR") or best_row.get("val/mAR")
    f1 = best_row.get("val/F1")
    prec = best_row.get(f"{prefix}precision") or best_row.get("val/precision")
    rec = best_row.get(f"{prefix}recall") or best_row.get("val/recall")

    epochs_seen = [int(r["epoch"]) for r in valid_rows if "epoch" in r]
    return {
        "selection_metric": metric_key,
        "selection_mode": "min" if use_min else "max",
        "best_epoch": int(best_row["epoch"]) if "epoch" in best_row else None,
        "val_loss": best_row.get("val/loss"),
        "val_loss_ce": best_row.get("val/loss_ce"),
        "val_loss_bbox": best_row.get("val/loss_bbox"),
        "val_loss_giou": best_row.get("val/loss_giou"),
        "mAP50-95": map50_95,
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
    best_model_metric: str = "val_loss",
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

    # Clear stale metrics.csv and previous best checkpoints when overwriting an existing run dir
    if exist_ok:
        for stale_name in (
            "metrics.csv",
            "checkpoint_best_total.pth",
            "checkpoint_best_ema.pth",
            "checkpoint_best_regular.pth",
        ):
            stale_p = save_dir / stale_name
            if stale_p.is_file():
                stale_p.unlink()

    norm_device = _normalize_device_arg(device)
    model, model_cls_name = _instantiate_rfdetr(model_spec, device=norm_device, resolution=imgsz)
    effective_res = int(getattr(model.model_config, "resolution", imgsz or 384))

    sched_kwargs: dict[str, Any] = {}
    if lr_scheduler.strip().lower() == "cosine":
        sched_kwargs["min_factor"] = float(lr_min_factor)
    elif lr_scheduler.strip().lower() == "step":
        sched_kwargs["lr_drop"] = int(lr_drop)

    metric_mode = best_model_metric.strip().lower()
    if metric_mode not in VALID_BEST_MODEL_METRICS:
        raise ValueError(
            f"Unsupported --best-model-metric '{best_model_metric}'. "
            f"Choose one of {list(VALID_BEST_MODEL_METRICS)}."
        )
    # RF-DETR's TrainConfig.best_model_metric accepts only 'map' | 'mar'; when 'val_loss' is requested,
    # patched_val_loss_selection swaps BestModelCallback & EarlyStopping to minimize total val/loss.
    rfdetr_native_metric = "mar" if metric_mode == "mar" else "map"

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
        "compute_val_loss": True,
        "best_model_metric": rfdetr_native_metric,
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
        f"aug={aug_preset} (erase={erasing_p}) | best_metric={metric_mode} | "
        f"patience={patience} (min_delta={min_delta}) | "
        f"seed={seed} | data={dataset_dir} | out={save_dir}"
    )

    t0 = time.perf_counter()
    with (
        patched_rfdetr_augmentations(preset=aug_preset, erasing_p=erasing_p),
        patched_val_loss_selection(enabled=(metric_mode == "val_loss")),
    ):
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

    best_info = parse_best_epoch(save_dir / "metrics.csv", best_model_metric=metric_mode)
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
            "best_model_metric": metric_mode,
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
        val_loss = best_info.get("val_loss")
        map50_95 = best_info.get("mAP50-95")
        map50 = best_info.get("mAP50")
        map75 = best_info.get("mAP75")
        val_loss_str = f"{val_loss:.4f}" if isinstance(val_loss, (int, float)) else "N/A"
        map50_95_str = f"{map50_95:.4f}" if isinstance(map50_95, (int, float)) else "N/A"
        map50_str = f"{map50:.4f}" if isinstance(map50, (int, float)) else "N/A"
        map75_str = f"{map75:.4f}" if isinstance(map75, (int, float)) else "N/A"
        if best_info.get("selection_metric") == "val/loss":
            print(
                f"Best epoch:    {best_info.get('best_epoch')} / {best_info.get('total_epochs_run')} "
                f"(val/loss = {val_loss_str} [min], mAP50-95 = {map50_95_str}, "
                f"mAP50 = {map50_str}, mAP75 = {map75_str})"
            )
        else:
            print(
                f"Best epoch:    {best_info.get('best_epoch')} / {best_info.get('total_epochs_run')} "
                f"({best_info.get('selection_metric')} = {map50_95_str}, val/loss = {val_loss_str}, "
                f"mAP50 = {map50_str}, mAP75 = {map75_str})"
            )
    print(f"Summary JSON:  {summary_path.resolve()}")

    return best_pt


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train RF-DETR on data/train & data/val and save the best epoch checkpoint."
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
        help="Early stopping patience in epochs without improvement on --best-model-metric; 0 disables (default: 15)",
    )
    parser.add_argument(
        "--min-delta",
        type=float,
        default=0.001,
        help="Minimum improvement on --best-model-metric to reset early stopping (default: 0.001)",
    )
    parser.add_argument(
        "--smooth-alpha",
        type=float,
        default=0.0,
        help="Optional EMA smoothing factor on monitored validation metric for best-checkpoint tracking (default: 0.0)",
    )
    parser.add_argument(
        "--best-model-metric",
        type=str,
        default="val_loss",
        choices=list(VALID_BEST_MODEL_METRICS),
        help="Validation criterion for best checkpoint & early stopping: val_loss (min total val/loss, default) | map | mar",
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
        best_model_metric=args.best_model_metric,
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

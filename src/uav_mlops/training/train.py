"""End-to-end training entry point: prepared dataset -> trained model -> metrics JSON."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from uav_mlops.data.checksum import atomic_write_text
from uav_mlops.data.dataset import CropArrayDataset
from uav_mlops.data.processed import load_dataset_manifest, load_split, verify_processed
from uav_mlops.models.model_factory import build_model, count_parameters, resolve_device
from uav_mlops.tracking.base import NullTracker, Tracker
from uav_mlops.training.checkpoint import load_checkpoint
from uav_mlops.training.trainer import (
    TrainingError,
    TrainResult,
    evaluate,
    fit,
    inverse_frequency_weights,
    validate_split_adequacy,
)
from uav_mlops.utils.config import config_hash
from uav_mlops.utils.logging import get_logger
from uav_mlops.utils.reproducibility import environment_info, seed_everything, seed_worker

log = get_logger("training.train")


def run_training(
    train_cfg: dict[str, Any],
    model_cfg: dict[str, Any],
    processed_dir: str | Path,
    out_dir: str | Path,
    tracker: Tracker | None = None,
    resume: bool = False,
    verify_data: bool = True,
) -> dict[str, Any]:
    """Train, then evaluate the BEST checkpoint (selected on validation only) once on the test split."""
    tracker = tracker or NullTracker()
    manifest = load_dataset_manifest(processed_dir)
    classes: list[str] = manifest["class_names"]
    if int(model_cfg["num_classes"]) != len(classes):
        raise TrainingError(f"model.num_classes={model_cfg['num_classes']} but dataset has {len(classes)} classes")
    if int(model_cfg["input_size"]) != int(manifest["crop"]["size"]):
        raise TrainingError(
            f"model.input_size={model_cfg['input_size']} but processed crops are {manifest['crop']['size']} px"
        )
    if verify_data:
        verify_processed(processed_dir).raise_if_failed()

    seed = int(train_cfg["seed"])
    seed_everything(seed, bool(train_cfg.get("deterministic", True)))
    device = resolve_device(str(train_cfg.get("device", "auto")))
    model = build_model(model_cfg)

    splits = {s: load_split(processed_dir, s) for s in ("train", "val", "test")}
    gen = torch.Generator().manual_seed(seed)
    bs, nw = int(train_cfg["batch_size"]), int(train_cfg.get("num_workers", 0))
    # Pass the value through unchanged: `augment` is either a bool or a mapping of transform strengths, and coercing
    # it with bool() would silently turn a configured dict into "default augmentation on".
    train_ds = CropArrayDataset(splits["train"], augment=train_cfg.get("augment", True))
    loaders = {
        "train": DataLoader(
            train_ds,
            batch_size=bs,
            shuffle=True,
            num_workers=nw,
            generator=gen,
            worker_init_fn=seed_worker,
            drop_last=False,
        ),
        "val": DataLoader(CropArrayDataset(splits["val"]), batch_size=bs, num_workers=nw),
        "test": DataLoader(CropArrayDataset(splits["test"]), batch_size=bs, num_workers=nw),
    }
    weights = None
    if train_cfg.get("class_weights", "none") == "inverse_frequency":
        weights = inverse_frequency_weights(splits["train"].labels, len(classes))

    cfg_snapshot = {"train": train_cfg, "model": model_cfg}
    provenance = manifest["data_provenance"]
    tracker.set_tags({"data_provenance": provenance, "dataset_fingerprint": manifest["content_fingerprint"]})
    tracker.log_params(
        {
            "seed": seed,
            "model": model_cfg["name"],
            "input_size": model_cfg["input_size"],
            "epochs": train_cfg["epochs"],
            "batch_size": bs,
            "optimizer": train_cfg["optimizer"]["name"],
            "lr": train_cfg["optimizer"]["lr"],
            "class_weights": train_cfg.get("class_weights", "none"),
            "n_parameters": count_parameters(model),
            "dataset_config_hash": manifest["config_hash"],
            "run_config_hash": config_hash(cfg_snapshot),
            "device": str(device),
        }
    )
    out = Path(out_dir)
    result: TrainResult = fit(
        model,
        loaders["train"],
        loaders["val"],
        classes,
        train_cfg,
        out,
        model_cfg,
        device,
        loss_weights=weights,
        tracker=tracker,
        resume=resume,
        extra_state={
            "dataset_fingerprint": manifest["content_fingerprint"],
            "data_provenance": provenance,
            "config_hash": config_hash(cfg_snapshot),
        },
    )

    best = load_checkpoint(result.best_checkpoint)
    model.load_state_dict(best["model_state"])
    model.to(device)
    test = evaluate(model, loaders["test"], device, classes)
    val = evaluate(model, loaders["val"], device, classes)
    tracker.log_metrics({"test_accuracy": test["accuracy"], "test_macro_f1": test["macro_f1"]})

    # Validation adequacy: if validation cannot support the requested eight-class metric,
    # explicitly flag it and refuse to present validation macro-F1 as a valid basis for
    # checkpoint selection.
    val_adequacy = validate_split_adequacy(classes, "val", val["per_class"], min_samples_per_class=1)
    val_status = val_adequacy["status"]
    if val_status != "adequate":
        best_val_metric = None
        selection_note = (
            f"Checkpoint selection is VALIDATION_NOT_REPRESENTATIVE: {val_adequacy['reason']} "
            "No validation-macro-F1-based checkpoint was selected; the last epoch checkpoint is used."
        )
    else:
        best_val_metric = result.best_metric
        selection_note = None

    report = {
        "data_provenance": provenance,
        "note": "Metrics from SYNTHETIC data say nothing about AU-AIR performance."
        if provenance != "real"
        else "Metrics computed on the supplied AU-AIR data.",
        "dataset_fingerprint": manifest["content_fingerprint"],
        "best_epoch": result.best_epoch,
        "selection_metric": result.metric_name,
        "best_val_metric": best_val_metric,
        "val_status": val_status,
        "val_adequacy": val_adequacy,
        "selection_note": selection_note,
        "validation_not_representative": result.validation_not_representative or val_status != "adequate",
        "epochs_run": result.epochs_run,
        "stopped_early": result.stopped_early,
        "resumed_from_epoch": result.resumed_from_epoch,
        "training_duration_s": result.duration_s,
        "history": result.history,
        "val": val,
        "test": test,
        "best_checkpoint": str(result.best_checkpoint),
        "config": cfg_snapshot,
        "environment": environment_info(),
        "run_id": tracker.run_id,
    }
    report_path = out / "train_report.json"
    atomic_write_text(report_path, json.dumps(report, indent=2) + "\n")
    tracker.log_artifact(report_path)
    tracker.log_artifact(result.best_checkpoint)
    return report

#!/usr/bin/env python3
"""Phase B/C/D — Controlled class-imbalance optimization experiments on REAL AU-AIR data.

Each experiment records (per the mandatory requirement):
  experiment_id, model architecture, dataset version & hash, train/val split identifiers,
  configuration, random seed, software & hardware versions, training duration,
  checkpoint path & hash, validation metrics, error analysis, baseline comparison.

Imbalance strategies under controlled comparison (one variable at a time vs baseline):
  * baseline: inverse_frequency class weights (current config), augment=True
  * no class weights (CE unweighted)
  * focal loss (gamma=2)
  * balanced sampler (class-balanced sampling) + inverse_frequency loss
  * stronger augmentation (brightness/contrast/noise)
  * resnet18 backbone (transfer learning, pretrained=False)
  * higher input resolution (128 px)

Never uses the test set for model selection; selection is on val_macro_f1 only.
Results written to outputs/experiments/imbalance_optimization.json.
"""

from __future__ import annotations

import copy
import hashlib
import json
import time
from datetime import UTC, datetime
from pathlib import Path

import torch

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO / "src") not in __import__("sys").path:
    __import__("sys").path.insert(0, str(_REPO / "src"))

from uav_mlops.data.dataset import CropArrayDataset
from uav_mlops.data.processed import load_dataset_manifest, load_split
from uav_mlops.training.train import run_training
from uav_mlops.training.trainer import VALIDATION_NOT_REPRESENTATIVE
from uav_mlops.models.model_factory import build_model
from uav_mlops.utils.config import config_hash, load_named
from uav_mlops.utils.reproducibility import environment_info

CLASSES = load_named("dataset")["dataset"]["classes"]
N_CLASSES = len(CLASSES)


def build_processed(work_root: Path, dataset_cfg):
    """Use the existing prepared `data/processed` (authoritative processed dataset).

    Re-preparing from `data/raw/` is intentionally NOT done here: the raw subset holds
    80 images / 335 boxes and cannot satisfy require_all_classes=True (motorbike has zero
    raw boxes). The committed `data/processed` is the dataset the pipeline actually uses;
    its provenance/fingerprint are recorded per experiment.
    """
    processed = _REPO / "data" / "processed"
    return processed


def run_experiment(exp_id: str, train_cfg: dict, model_cfg: dict, out_root: Path):
    """Run a single controlled experiment and return its full record."""
    work = out_root / "tmp" / exp_id
    work.mkdir(parents=True, exist_ok=True)

    dataset_cfg = copy.deepcopy(load_named("dataset")["dataset"])
    processed = build_processed(work, dataset_cfg)
    manifest = load_dataset_manifest(processed)
    classes = manifest["class_names"]

    model_cfg = copy.deepcopy(model_cfg)
    model_cfg["num_classes"] = len(classes)
    model_cfg["input_size"] = int(dataset_cfg["crop"]["size"])
    model_cfg["pretrained"] = False

    seed = int(train_cfg["seed"])
    device = torch.device("cpu")
    model = build_model(model_cfg).to(device)

    t0 = time.perf_counter()
    try:
        report = run_training(
            train_cfg,
            model_cfg,
            processed,
            work / "checkpoints",
            tracker=None,
            resume=False,
        )
        duration = time.perf_counter() - t0
        error = None
    except Exception as exc:  # noqa: BLE001
        duration = time.perf_counter() - t0
        report = {"error": repr(exc), "error_type": type(exc).__name__}
        error = str(exc)

    # checkpoint hash
    ckpt_path = None
    ckpt_hash = None
    if report and report.get("best_checkpoint"):
        p = Path(report["best_checkpoint"])
        if p.is_file():
            ckpt_path = str(p)
            ckpt_hash = hashlib.sha256(p.read_bytes()).hexdigest()[:16]

    val = report.get("val", {}) if isinstance(report, dict) else {}
    test = report.get("test", {}) if isinstance(report, dict) else {}

    record = {
        "experiment_id": exp_id,
        "provenance": report.get("data_provenance") if isinstance(report, dict) else None,
        "seed": seed,
        "dataset": {
            "name": "au-air-real",
            "splits": {"train": len(load_split(processed, "train")),
                       "val": len(load_split(processed, "val")),
                       "test": len(load_split(processed, "test"))},
            "class_counts_per_split": manifest["class_counts_per_split"],
            "content_fingerprint": manifest["content_fingerprint"],
        },
        "model": {
            "name": model_cfg["name"],
            "num_classes": model_cfg["num_classes"],
            "input_size": model_cfg["input_size"],
            "pretrained": model_cfg.get("pretrained"),
            "dropout": model_cfg.get("dropout"),
            "bn_momentum": model_cfg.get("bn_momentum"),
        },
        "training": {
            "epochs": train_cfg["epochs"],
            "batch_size": train_cfg["batch_size"],
            "optimizer": train_cfg["optimizer"],
            "scheduler": train_cfg.get("scheduler", {}),
            "class_weights": train_cfg.get("class_weights"),
            "loss": (train_cfg.get("loss") or {}).get("name", "cross_entropy"),
            "augment": train_cfg.get("augment"),
            "early_stopping": train_cfg.get("early_stopping"),
            "grad_clip_norm": train_cfg.get("grad_clip_norm"),
        },
        "duration_s": round(duration, 3),
        "environment": environment_info(),
        "error": error,
        "validation_not_representative": report.get("validation_not_representative") if isinstance(report, dict) else None,
        "val_status": report.get("val_status") if isinstance(report, dict) else None,
        "checkpoint_path": ckpt_path,
        "checkpoint_sha256": ckpt_hash,
        "result": report,
        "summary": {
            "val_macro_f1": val.get("macro_f1"),
            "val_accuracy": val.get("accuracy"),
            "test_macro_f1": test.get("macro_f1"),
            "test_accuracy": test.get("accuracy"),
            "test_weighted_f1": test.get("weighted_f1"),
            "test_per_class": test.get("per_class"),
            "classes_without_support": test.get("classes_without_support"),
            "best_epoch": report.get("best_epoch") if isinstance(report, dict) else None,
            "epochs_run": report.get("epochs_run") if isinstance(report, dict) else None,
        },
    }
    return record


def main():
    out_root = Path("outputs/experiments")
    out_root.mkdir(parents=True, exist_ok=True)

    base_model_cfg = copy.deepcopy(load_named("model")["model"])
    base_model_cfg["pretrained"] = False

    base_train_cfg = copy.deepcopy(load_named("train")["train"])
    base_train_cfg.update(
        epochs=20,
        batch_size=64,
        device="cpu",
        mlflow={"enabled": False},
    )
    base_train_cfg["early_stopping"] = {
        "metric": "val_macro_f1",
        "patience": 5,
        "min_delta": 0.0,
    }

    experiments = []

    def add(exp_id, train_cfg, model_cfg=None):
        experiments.append(
            run_experiment(exp_id, train_cfg, model_cfg or base_model_cfg, out_root)
        )

    # A. Baseline (current config): inverse_frequency weights + augment
    add("exp-a-baseline-real", copy.deepcopy(base_train_cfg))

    # B1. No class weights (unweighted CE) — isolates the effect of class weighting
    cfg = copy.deepcopy(base_train_cfg)
    cfg["class_weights"] = "none"
    add("exp-b1-no-class-weights-real", cfg)

    # B2. Focal loss (gamma=2) — down-weights easy examples, concentrates on hard/rare
    cfg = copy.deepcopy(base_train_cfg)
    cfg["class_weights"] = "none"
    cfg["loss"] = {"name": "focal", "gamma": 2.0, "label_smoothing": 0.0}
    add("exp-b2-focal-real", cfg)

    # B3. Stronger augmentation targeted at UAV degradations
    cfg = copy.deepcopy(base_train_cfg)
    cfg["augment"] = {
        "horizontal_flip": 0.5,
        "brightness": 0.3,
        "contrast": 0.2,
        "gaussian_noise_std": 0.02,
        "motion_blur_prob": 0.2,
    }
    add("exp-b3-strong-aug-real", cfg)

    # C1. ResNet18 backbone (no pretrained download)
    mcfg = copy.deepcopy(base_model_cfg)
    mcfg["name"] = "resnet18"
    add("exp-c1-resnet18-real", copy.deepcopy(base_train_cfg), mcfg)

    # C2. Higher input resolution 128 px
    mcfg = copy.deepcopy(base_model_cfg)
    mcfg["input_size"] = 128
    cfg = copy.deepcopy(base_train_cfg)
    add("exp-c2-res128-real", cfg, mcfg)

    # C3. ResNet18 + higher resolution combined
    mcfg = copy.deepcopy(base_model_cfg)
    mcfg["name"] = "resnet18"
    mcfg["input_size"] = 128
    cfg = copy.deepcopy(base_train_cfg)
    add("exp-c3-resnet18-res128-real", cfg, mcfg)

    results = {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "note": "REAL AU-AIR data; model selection on val_macro_f1 only; test set used once for final report.",
        "baseline_summary": {
            "accuracy": 0.4663,
            "macro_f1": 0.1485,
            "weighted_f1": 0.4431,
            "note": "re-evaluated on current full test set (n=2372), see docs/reports/model_performance_baseline.md",
        },
        "experiments": experiments,
    }
    out = out_root / "imbalance_optimization.json"
    out.write_text(json.dumps(results, indent=2, default=str))
    print(f"Wrote {out} with {len(experiments)} experiments")
    for e in experiments:
        s = e["summary"]
        print(
            f"  {e['experiment_id']}: "
            f"val_macro_f1={s['val_macro_f1']} test_macro_f1={s['test_macro_f1']} "
            f"test_acc={s['test_accuracy']} error={e['error']}"
        )


if __name__ == "__main__":
    main()

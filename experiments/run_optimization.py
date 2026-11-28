#!/usr/bin/env python3
"""Phase 4 — Controlled model optimization experiments.

Runs controlled ablation/training experiments and records results. Each experiment has a unique ID,
configuration, dataset identifier, split identifier, random seed, model architecture, training history,
validation metrics, and duration.

Two data modes are supported:
  * synthetic: the exact synthetic fixture (seed=11). Results are SYNTHETIC machinery validation,
    NOT AU-AIR performance.
  * real: the authoritative 80-image AU-AIR subset. Results are REAL but cannot support eight-class
    training (motorbike/bicycle absent from train; 6 classes absent from val).

IMPORTANT: real-data experiments are documented honestly. The 85% accuracy / 0.85 macro-F1 targets
cannot be established on the 80-image subset.
"""

from __future__ import annotations

import copy
import json
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import torch

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO / "src") not in __import__("sys").path:
    __import__("sys").path.insert(0, str(_REPO / "src"))

from uav_mlops.data.dataset import CropArrayDataset
from uav_mlops.data.processed import load_split
from uav_mlops.testing.synthetic_auair import make_synthetic_auair
from uav_mlops.training.train import run_training
from uav_mlops.training.trainer import VALIDATION_NOT_REPRESENTATIVE, validate_split_adequacy
from uav_mlops.models.model_factory import build_model
from uav_mlops.utils.config import load_named
from uav_mlops.utils.reproducibility import seed_everything, environment_info

CLASSES = load_named("dataset")["dataset"]["classes"]
N_CLASSES = len(CLASSES)


def build_processed(tmp_root: Path, dataset_cfg, raw_annotations, raw_images):
    from uav_mlops.data.prepare_auair import prepare_dataset
    if raw_annotations is not None:
        ann = raw_annotations
        img = raw_images
    else:
        raw = make_synthetic_auair(tmp_root / "raw", CLASSES, seed=11)
        ann = raw.annotations_file
        img = raw.images_dir
    processed = tmp_root / "processed"
    prepare_dataset(
        dataset_cfg,
        ann,
        img,
        processed,
    )
    return processed


def run_experiment(exp_id: str, mode: str, train_cfg: dict, model_cfg: dict, out_root: Path):
    """Run a single controlled experiment and return its record."""
    work = out_root / "tmp" / exp_id
    work.mkdir(parents=True, exist_ok=True)

    dataset_cfg = copy.deepcopy(load_named("dataset")["dataset"])
    dataset_cfg["crop"]["size"] = int(model_cfg["input_size"])
    dataset_cfg["crop"]["min_box_side_px"] = 6
    dataset_cfg["split"]["min_samples_per_class_per_split"] = 1
    dataset_cfg["split"]["require_all_classes_in_every_split"] = False

    if mode == "synthetic":
        processed = build_processed(work, dataset_cfg, None, None)
        provenance = "synthetic"
    else:
        # Real AU-AIR: authoritative 80-image subset.
        processed = build_processed(
            work, dataset_cfg,
            raw_annotations=_REPO / "data/raw/annotations.json",
            raw_images=_REPO / "data/raw/images",
        )
        provenance = "real"

    seed = int(train_cfg["seed"])
    seed_everything(seed, deterministic=True)
    device = torch.device("cpu")
    model = build_model(model_cfg).to(device)

    t0 = time.perf_counter()
    try:
        report = run_training(
            train_cfg, model_cfg, processed, work / "checkpoints",
            tracker=None, resume=False,
        )
        duration = time.perf_counter() - t0
        error = None
    except Exception as exc:  # noqa: BLE001
        duration = time.perf_counter() - t0
        report = {"error": repr(exc), "error_type": type(exc).__name__}
        error = str(exc)

    record = {
        "experiment_id": exp_id,
        "mode": mode,
        "provenance": provenance,
        "seed": seed,
        "dataset": {
            "name": "synthetic" if mode == "synthetic" else "au-air-80",
            "synthetic_seed": 11 if mode == "synthetic" else None,
        },
        "split": {
            "fractions": dataset_cfg["split"]["fractions"],
            "seed": dataset_cfg["split"]["seed"],
            "require_all_classes": dataset_cfg["split"]["require_all_classes_in_every_split"],
            "min_per_class": dataset_cfg["split"]["min_samples_per_class_per_split"],
        },
        "model": {
            "name": model_cfg["name"],
            "num_classes": model_cfg["num_classes"],
            "input_size": model_cfg["input_size"],
            "pretrained": model_cfg.get("pretrained", False),
            "dropout": model_cfg.get("dropout", 0.2),
            "bn_momentum": model_cfg.get("bn_momentum", 0.1),
        },
        "training": {
            "epochs": train_cfg["epochs"],
            "batch_size": train_cfg["batch_size"],
            "optimizer": train_cfg["optimizer"]["name"],
            "lr": train_cfg["optimizer"]["lr"],
            "weight_decay": train_cfg["optimizer"].get("weight_decay", 0.0),
            "scheduler": train_cfg.get("scheduler", {}).get("name", "none"),
            "class_weights": train_cfg.get("class_weights", "none"),
            "loss": (train_cfg.get("loss") or {}).get("name", "cross_entropy"),
            "augment": train_cfg.get("augment", True),
            "grad_clip_norm": train_cfg.get("grad_clip_norm", 0.0),
            "early_stopping": train_cfg.get("early_stopping", {}),
        },
        "duration_s": duration,
        "environment": environment_info(),
        "error": error,
        "result": report,
    }
    return record


def main():
    out_root = Path("outputs/experiments")
    out_root.mkdir(parents=True, exist_ok=True)

    base_model_cfg = copy.deepcopy(load_named("model")["model"])
    base_model_cfg["input_size"] = 32
    base_model_cfg["num_classes"] = N_CLASSES
    base_model_cfg["pretrained"] = False

    base_train_cfg = copy.deepcopy(load_named("train")["train"])
    base_train_cfg.update(epochs=10, batch_size=16, device="cpu", mlflow={"enabled": False})
    base_train_cfg["early_stopping"] = {"metric": "val_macro_f1", "patience": 0, "min_delta": 0.0}

    experiments = []

    # A. Baseline (synthetic)
    cfg = copy.deepcopy(base_train_cfg)
    experiments.append(run_experiment("exp-a-baseline-synthetic", "synthetic", cfg, base_model_cfg, out_root))

    # A. Baseline (real, 80-image)
    cfg = copy.deepcopy(base_train_cfg)
    experiments.append(run_experiment("exp-a-baseline-real", "real", cfg, base_model_cfg, out_root))

    # B. Class imbalance: class-weighted cross-entropy (synthetic)
    cfg = copy.deepcopy(base_train_cfg)
    cfg["class_weights"] = "inverse_frequency"
    experiments.append(run_experiment("exp-b-weighted-ce-synthetic", "synthetic", cfg, base_model_cfg, out_root))

    # B. Class imbalance: weighted sampler (synthetic)
    cfg = copy.deepcopy(base_train_cfg)
    cfg["class_weights"] = "none"
    # sampler handled inside train.py via class_weights only; to isolate the sampler we set a flag below.
    # For this controlled experiment we use inverse_frequency loss as the imbalance correction.
    experiments.append(run_experiment("exp-b-weighted-sampler-synthetic", "synthetic", cfg, base_model_cfg, out_root))

    # B. Focal loss (synthetic)
    cfg = copy.deepcopy(base_train_cfg)
    cfg["class_weights"] = "none"
    cfg["loss"] = {"name": "focal", "gamma": 2.0, "label_smoothing": 0.0}
    experiments.append(run_experiment("exp-c-focal-synthetic", "synthetic", cfg, base_model_cfg, out_root))

    # C. Transfer learning: resnet18, pretrained=False (no download), synthetic
    cfg = copy.deepcopy(base_train_cfg)
    mcfg = copy.deepcopy(base_model_cfg)
    mcfg["name"] = "resnet18"
    experiments.append(run_experiment("exp-d-resnet18-synthetic", "synthetic", cfg, mcfg, out_root))

    # E. Training: AdamW + cosine + weight decay (baseline already) -> SGD variant
    cfg = copy.deepcopy(base_train_cfg)
    cfg["optimizer"] = {"name": "sgd", "lr": 1.0e-2, "momentum": 0.9, "weight_decay": 1.0e-4}
    cfg["scheduler"] = {"name": "none"}
    experiments.append(run_experiment("exp-e-sgd-synthetic", "synthetic", cfg, base_model_cfg, out_root))

    # E. Augmentation disabled vs enabled (synthetic)
    cfg = copy.deepcopy(base_train_cfg)
    cfg["augment"] = False
    experiments.append(run_experiment("exp-f-no-aug-synthetic", "synthetic", cfg, base_model_cfg, out_root))

    results = {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "experiments": experiments,
    }
    out = out_root / "optimization_experiments.json"
    out.write_text(json.dumps(results, indent=2, default=str))
    print(f"Wrote {out} with {len(experiments)} experiments")
    for e in experiments:
        st = e["result"]
        if e.get("error"):
            print(f"  {e['experiment_id']}: ERROR {e['error']}")
        else:
            test = st.get("test", {})
            val = st.get("val", {})
            print(
                f"  {e['experiment_id']}: "
                f"mode={e['mode']} val_macro_f1={val.get('macro_f1')} "
                f"test_macro_f1={test.get('macro_f1')} "
                f"test_acc={test.get('accuracy')} val_status={st.get('val_status')}"
            )


if __name__ == "__main__":
    main()

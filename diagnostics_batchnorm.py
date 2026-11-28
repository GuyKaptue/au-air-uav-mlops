#!/usr/bin/env python3
"""Phase 1 — BatchNorm evaluation-mode diagnostic. SUPERSEDED: do not trust its verdict.

WARNING: this script produced the WRONG conclusion and is kept only as a record. It compares eval mode
against train mode on a `copy.deepcopy(model)` and reported bit-identical macro-F1 at all 15 epochs. A real
train-mode evaluation normalises with the current batch's statistics instead of the stored ones, so identical
numbers mean the comparison never exercised what it claimed, and "BatchNorm is not the cause" was false.

Use instead (they do reproduce the gap and its fix):
  outputs/diagnostics/bn_eval_mode_probe.py          eval vs batch statistics, per epoch
  outputs/diagnostics/bn_recalibration_probe.py      same weights, statistics rebuilt in one pass
  outputs/diagnostics/bn_momentum_comparison.py      exponential vs cumulative statistics
Findings: docs/reports/batchnorm_diagnostic_report.md

Reproduces the exact synthetic test fixture from tests/integration/test_cli_pipeline_synthetic.py
(seed=11, crop_size=32, split_floor=1, augment=False, epochs=15, batch_size=16) and evaluates the
model after every epoch under TWO conditions:

  Evaluation A — model.eval()   (standard, no BN stats update)
  Evaluation B — model.train()  (BN uses batch stats; updates running stats even under torch.no_grad)

Evaluation B is performed on a deep copy of the checkpoint so it cannot contaminate Evaluation A.

Outputs:
  outputs/diagnostics/batchnorm_epoch_metrics.csv   per-epoch metrics for both modes
  outputs/plots/batchnorm_mode_comparison.png        macro-F1 in eval vs train mode per epoch
  outputs/plots/batchnorm_running_statistics.png     BN running mean/var per epoch
"""

from __future__ import annotations

import copy
import csv
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

_REPO = Path(__file__).resolve().parent
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

from uav_mlops.data.dataset import CropArrayDataset
from uav_mlops.data.processed import load_split
from uav_mlops.testing.synthetic_auair import make_synthetic_auair
from uav_mlops.training.metrics import classification_metrics
from uav_mlops.training.trainer import evaluate, predict
from uav_mlops.models.model_factory import build_model
from uav_mlops.utils.config import load_named
from uav_mlops.utils.reproducibility import seed_everything

# ---------------------------------------------------------------------------
# Exact fixture parameters (match tests/integration/test_cli_pipeline_synthetic.py)
# ---------------------------------------------------------------------------
SEED = 11
CROP_SIZE = 32
SPLIT_FLOOR = 1
AUGMENT = False
EPOCHS = 15
BATCH_SIZE = 16
DEVICE = torch.device("cpu")

CLASSES = load_named("dataset")["dataset"]["classes"]
N_CLASSES = len(CLASSES)


def build_processed(tmp_root: Path):
    """Create the exact synthetic fixture + processed dataset."""
    raw = make_synthetic_auair(tmp_root / "raw", CLASSES, seed=SEED)
    dataset_cfg = copy.deepcopy(load_named("dataset")["dataset"])
    dataset_cfg["crop"]["size"] = CROP_SIZE
    dataset_cfg["crop"]["min_box_side_px"] = 6
    dataset_cfg["split"]["min_samples_per_class_per_split"] = SPLIT_FLOOR
    processed = tmp_root / "processed"
    from uav_mlops.data.prepare_auair import prepare_dataset

    prepare_dataset(
        dataset_cfg,
        raw.annotations_file,
        raw.images_dir,
        processed,
    )
    return processed, dataset_cfg


def make_loaders(processed, batch_size):
    gen = torch.Generator().manual_seed(SEED)
    loaders = {}
    for s in ("train", "val", "test"):
        ds = CropArrayDataset(load_split(processed, s), augment=AUGMENT)
        shuffle = s == "train"
        loaders[s] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=shuffle,
            generator=gen,
            drop_last=False,
        )
    return loaders


class BNProbe:
    """Snapshot BatchNorm running statistics and momentum from a model."""

    def __init__(self, model: torch.nn.Module):
        self.model = model

    def snapshot(self) -> list:
        layers = []
        for m in self.model.modules():
            if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
                layers.append(
                    {
                        "momentum": float(m.momentum),
                        "running_mean": m.running_mean.detach().cpu().numpy().copy(),
                        "running_var": m.running_var.detach().cpu().numpy().copy(),
                        "num_batches_tracked": int(m.num_batches_tracked.item())
                        if hasattr(m, "num_batches_tracked")
                        else None,
                    }
                )
        return layers


def eval_both(model, val_loader, classes, device, probe):
    """Evaluate under eval mode (A) and train mode (B) on a deep copy.

    Returns both metric dicts plus the BN snapshot before/after.

    Evaluation B runs on a deep copy so it cannot mutate the running statistics used by Evaluation A.
    """
    # BN snapshot before any evaluation
    bn_before = probe.snapshot()

    # ---- Evaluation A: model.eval() ----
    model.eval()
    with torch.no_grad():
        metrics_a = evaluate(model, val_loader, device, classes)

    bn_after_eval = probe.snapshot()

    # ---- Evaluation B: model.train() on a DEEP COPY ----
    model_copy = copy.deepcopy(model)
    model_copy.train()
    with torch.no_grad():
        metrics_b = evaluate(model_copy, val_loader, device, classes)
    bn_after_train_copy = BNProbe(model_copy).snapshot()

    return metrics_a, metrics_b, bn_before, bn_after_eval, bn_after_train_copy


def main():
    work_root = Path("outputs/diagnostics/tmp_batchnorm_work")
    work_root.mkdir(parents=True, exist_ok=True)

    out_csv = Path("outputs/diagnostics/batchnorm_epoch_metrics.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    plot_mode = Path("outputs/plots/batchnorm_mode_comparison.png")
    plot_bn = Path("outputs/plots/batchnorm_running_statistics.png")
    plot_mode.parent.mkdir(parents=True, exist_ok=True)

    print(f"[Phase 1] Building synthetic fixture (seed={SEED}) ...")
    processed, dataset_cfg = build_processed(work_root)
    model_cfg = copy.deepcopy(load_named("model")["model"])
    model_cfg["input_size"] = CROP_SIZE
    model_cfg["num_classes"] = N_CLASSES

    loaders = make_loaders(processed, BATCH_SIZE)
    n_train_batches = len(loaders["train"])
    n_val_batches = len(loaders["val"])

    # Fixture inventory
    for s in ("train", "val", "test"):
        labels = load_split(processed, s).labels
        print(f"[Phase 1] split {s}: {len(labels)} samples, class counts {Counter(labels.tolist())}")

    print(
        f"[Phase 1] train batches={n_train_batches} val batches={n_val_batches} "
        f"batch_size={BATCH_SIZE} epochs={EPOCHS}"
    )

    # Fresh model
    seed_everything(SEED, deterministic=True)
    device = DEVICE
    model = build_model(model_cfg).to(device)

    from uav_mlops.training.trainer import build_optimizer, build_scheduler, build_loss_fn

    train_cfg = copy.deepcopy(load_named("train")["train"])
    train_cfg.update(epochs=EPOCHS, batch_size=BATCH_SIZE, device="cpu")
    train_cfg["early_stopping"] = {"metric": "val_macro_f1", "patience": 0, "min_delta": 0.0}
    train_cfg["mlflow"] = {"enabled": False}

    loss_fn = build_loss_fn(train_cfg.get("loss"), None)
    opt = build_optimizer(model, train_cfg["optimizer"])
    sched = build_scheduler(opt, train_cfg.get("scheduler", {"name": "none"}), EPOCHS)

    rows = []
    bn_probe = BNProbe(model)

    prev_params = {n: p.detach().clone() for n, p in model.named_parameters()}
    prev_buffers = {n: b.detach().clone() for n, b in model.named_buffers()}

    print(f"[Phase 1] training for {EPOCHS} epochs, probing after each ...")
    for epoch in range(1, EPOCHS + 1):
        # ---- train one epoch ----
        model.train()
        running, seen = 0.0, 0
        train_true, train_pred = [], []
        for x, y in loaders["train"]:
            if x.shape[0] < 2:
                continue
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(x)
            loss = loss_fn(logits, y)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at epoch {epoch}")
            loss.backward()
            opt.step()
            running += float(loss.item()) * x.shape[0]
            seen += int(x.shape[0])
            train_true.append(y.detach().cpu().numpy())
            train_pred.append(logits.detach().argmax(1).cpu().numpy())
        if sched is not None:
            sched.step()
        train_loss = running / max(seen, 1)
        train_metrics = classification_metrics(
            np.concatenate(train_true), np.concatenate(train_pred), CLASSES
        )

        # ---- evaluate both modes on the validation set ----
        metrics_a, metrics_b, bn_before, bn_after_eval, bn_after_train_copy = eval_both(
            model, loaders["val"], CLASSES, device, bn_probe
        )

        # parameter / buffer drift
        param_drift = max(
            float((p - prev_params[n]).abs().max().item())
            for n, p in model.named_parameters()
        )
        buffer_drift = max(
            float((b - prev_buffers[n]).abs().max().item())
            for n, b in model.named_buffers()
        )
        prev_params = {n: p.detach().clone() for n, p in model.named_parameters()}
        prev_buffers = {n: b.detach().clone() for n, b in model.named_buffers()}

        # prediction distribution on val (eval mode)
        y_true, y_pred, logits = predict(model, loaders["val"], device)
        pred_dist = Counter(y_pred.tolist())
        probs = torch.softmax(torch.from_numpy(logits), dim=1).numpy()
        mean_conf = float(probs.max(axis=1).mean()) if probs.size else 0.0

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_metrics["accuracy"],
            "train_macro_f1": train_metrics["macro_f1"],
            "train_weighted_f1": train_metrics["weighted_f1"],
            "val_loss_eval": metrics_a.get("loss", float("nan")),
            "val_accuracy_eval": metrics_a["accuracy"],
            "val_macro_f1_eval": metrics_a["macro_f1"],
            "val_weighted_f1_eval": metrics_a["weighted_f1"],
            "val_accuracy_train": metrics_b["accuracy"],
            "val_macro_f1_train": metrics_b["macro_f1"],
            "val_weighted_f1_train": metrics_b["weighted_f1"],
            "val_pred_dist": dict(sorted((str(k), int(v)) for k, v in pred_dist.items())),
            "val_mean_confidence": mean_conf,
            "param_drift": param_drift,
            "buffer_drift": buffer_drift,
            "bn_momentum": bn_before[0]["momentum"] if bn_before else None,
            "bn_running_mean_abs_max": float(np.abs(bn_before[0]["running_mean"]).max())
            if bn_before
            else None,
            "bn_running_var_mean": float(bn_before[0]["running_var"].mean())
            if bn_before
            else None,
        }
        # per-class val support (eval mode) + per-class recall eval vs train
        for i, c in enumerate(CLASSES):
            row[f"val_support_{c}"] = int(metrics_a["per_class"][c]["support"])
            row[f"val_recall_eval_{c}"] = metrics_a["per_class"][c]["recall"]
            row[f"val_recall_train_{c}"] = metrics_b["per_class"][c]["recall"]
        rows.append(row)

        print(
            f"  epoch {epoch:2d}: train_loss={train_loss:.4f} "
            f"val macroF1 eval={metrics_a['macro_f1']:.4f} train={metrics_b['macro_f1']:.4f} "
            f"val_acc eval={metrics_a['accuracy']:.4f} train={metrics_b['accuracy']:.4f}"
        )

    # Write CSV
    fieldnames = list(rows[0].keys())
    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"[Phase 1] wrote {out_csv}")

    # ---- Plots ----
    epochs_l = [r["epoch"] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(epochs_l, [r["val_macro_f1_eval"] for r in rows], marker="o", label="eval mode (model.eval)")
    axes[0].plot(epochs_l, [r["val_macro_f1_train"] for r in rows], marker="o", label="train mode (model.train)")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("validation macro-F1")
    axes[0].set_title("Validation macro-F1: eval vs train mode")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs_l, [r["val_accuracy_eval"] for r in rows], marker="o", label="eval mode accuracy")
    axes[1].plot(epochs_l, [r["val_accuracy_train"] for r in rows], marker="o", label="train mode accuracy")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("validation accuracy")
    axes[1].set_title("Validation accuracy: eval vs train mode")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(plot_mode, dpi=130)
    plt.close(fig)
    print(f"[Phase 1] wrote {plot_mode}")

    # BN running statistics plot
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(epochs_l, [r["bn_running_mean_abs_max"] for r in rows], marker="o")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("max |running mean|")
    axes[0].set_title("BatchNorm running mean magnitude (eval mode)")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs_l, [r["bn_running_var_mean"] for r in rows], marker="o")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("mean running var")
    axes[1].set_title("BatchNorm running variance (eval mode)")
    axes[1].grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(plot_bn, dpi=130)
    plt.close(fig)
    print(f"[Phase 1] wrote {plot_bn}")

    print("[Phase 1] diagnostic complete.")


if __name__ == "__main__":
    main()

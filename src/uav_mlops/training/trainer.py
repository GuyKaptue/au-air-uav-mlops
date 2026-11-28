"""Restartable training loop with early stopping on a validation metric."""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from uav_mlops.tracking.base import NullTracker, Tracker
from uav_mlops.training.checkpoint import load_checkpoint, save_checkpoint
from uav_mlops.training.metrics import classification_metrics
from uav_mlops.utils.logging import get_logger

log = get_logger("training.trainer")


class TrainingError(RuntimeError):
    """Training cannot proceed or diverged."""


@dataclass
class TrainResult:
    best_epoch: int
    best_metric: float
    metric_name: str
    history: list[dict[str, float]]
    best_checkpoint: Path
    last_checkpoint: Path
    stopped_early: bool
    epochs_run: int
    duration_s: float
    resumed_from_epoch: int = 0
    validation_not_representative: bool = False
    extra: dict[str, Any] = field(default_factory=dict)


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (y_true, y_pred, logits) over a loader."""
    model.eval()
    ys, logits = [], []
    for x, y in loader:
        logits.append(model(x.to(device)).cpu())
        ys.append(y)
    lg = torch.cat(logits)
    return torch.cat(ys).numpy(), lg.argmax(1).numpy(), lg.numpy()


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    class_names: list[str],
    loss_fn: nn.Module | None = None,
) -> dict[str, Any]:
    y_true, y_pred, logits = predict(model, loader, device)
    out = classification_metrics(y_true, y_pred, class_names)
    if loss_fn is not None:
        out["loss"] = float(loss_fn(torch.from_numpy(logits), torch.from_numpy(y_true)).item())
    return out


VALIDATION_NOT_REPRESENTATIVE = "VALIDATION_NOT_REPRESENTATIVE"


def validate_split_adequacy(
    class_names: list[str],
    split_name: str,
    per_class: dict[str, dict[str, Any]],
    min_samples_per_class: int = 1,
) -> dict[str, Any]:
    """Assess whether a split can support an eight-class macro-averaged metric.

    Returns a dict with ``adequate`` (bool), ``missing_classes`` (classes with zero support),
    ``thin_classes`` (classes with support below ``min_samples_per_class``) and a ``status`` string
    that is either ``VALIDATION_NOT_REPRESENTATIVE`` or ``adequate``.
    """
    missing = [c for c in class_names if per_class[c]["support"] == 0]
    thin = [
        c
        for c in class_names
        if 0 < per_class[c]["support"] < min_samples_per_class
    ]
    adequate = not missing and not thin
    return {
        "split": split_name,
        "adequate": adequate,
        "missing_classes": missing,
        "thin_classes": thin,
        "status": "adequate" if adequate else VALIDATION_NOT_REPRESENTATIVE,
        "reason": (
            f"{split_name} lacks support for {len(missing)} of {len(class_names)} configured classes: {missing}"
            if missing
            else (
                f"{split_name} has {len(thin)} class(es) below {min_samples_per_class} sample(s): {thin}"
                if thin
                else f"{split_name} supports all {len(class_names)} configured classes."
            )
        ),
    }


def build_scheduler(opt: torch.optim.Optimizer, cfg: dict[str, Any], epochs: int):
    """Cosine annealing, optionally preceded by a linear warm-up over ``warmup_epochs`` epochs."""
    name = cfg.get("name", "cosine")
    if name == "none":
        return None
    if name != "cosine":
        raise TrainingError(f"Unknown scheduler {name!r}")
    warmup = int(cfg.get("warmup_epochs", 0))
    min_lr = float(cfg["min_lr"])
    if warmup <= 0:
        return torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=min_lr)
    if warmup >= epochs:
        raise TrainingError(f"warmup_epochs={warmup} must be < epochs={epochs}")
    warm = torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.1, end_factor=1.0, total_iters=warmup)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs - warmup, 1), eta_min=min_lr)
    return torch.optim.lr_scheduler.SequentialLR(opt, [warm, cosine], milestones=[warmup])


def build_optimizer(model: nn.Module, cfg: dict[str, Any]) -> torch.optim.Optimizer:
    name = cfg.get("name", "adamw")
    lr, wd = float(cfg["lr"]), float(cfg.get("weight_decay", 0.0))
    if name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    if name == "sgd":
        return torch.optim.SGD(model.parameters(), lr=lr, momentum=float(cfg.get("momentum", 0.9)), weight_decay=wd)
    raise TrainingError(f"Unknown optimizer {name!r}")


def inverse_frequency_weights(labels: np.ndarray, n_classes: int) -> torch.Tensor:
    """w_k = N / (K * n_k); classes absent from training get weight 0 (they cannot be learned)."""
    counts = np.bincount(labels, minlength=n_classes).astype(np.float64)
    w = np.zeros(n_classes)
    nz = counts > 0
    w[nz] = counts.sum() / (nz.sum() * counts[nz])
    return torch.tensor(w, dtype=torch.float32)


def class_balanced_sampler(labels: np.ndarray, n_classes: int, seed: int = 42) -> WeightedRandomSampler:
    """Sample training indices so each class contributes equally often per epoch.

    Weights are ``1/n_k`` (so every class is drawn with probability ``1/K``), which is the sampling counterpart of
    inverse-frequency loss weighting. It is deliberately *not* combined with that weighting by default: applying both
    corrects the same imbalance twice and over-predicts rare classes (see docs/reports/model_optimization_strategy.md).
    """
    counts = np.bincount(labels, minlength=n_classes).astype(np.float64)
    present = counts > 0
    if not present.any():
        raise TrainingError("cannot build a balanced sampler: no labelled samples")
    per_class = np.zeros_like(counts)
    per_class[present] = 1.0 / counts[present]
    weights = per_class[labels]
    return WeightedRandomSampler(
        weights=torch.as_tensor(weights, dtype=torch.double),
        num_samples=len(labels),
        replacement=True,
        generator=torch.Generator().manual_seed(seed),
    )


class FocalLoss(nn.Module):
    """Focal loss: FL = -alpha_k * (1 - p_k)^gamma * log(p_k).

    The modulating term ``(1 - p_k)^gamma`` down-weights examples the model already classifies confidently, which
    concentrates learning on the hard, rare-class examples that dominate a macro-averaged metric. ``gamma=0`` reduces
    exactly to weighted cross-entropy. Downside: it is uncalibrated by construction, so probabilities need temperature
    scaling before they are read as confidences.
    """

    def __init__(
        self, gamma: float = 2.0, weight: torch.Tensor | None = None, label_smoothing: float = 0.0
    ) -> None:
        super().__init__()
        if gamma < 0:
            raise TrainingError(f"focal gamma must be >= 0, got {gamma}")
        if not 0.0 <= label_smoothing < 1.0:
            raise TrainingError(f"label_smoothing must be in [0, 1), got {label_smoothing}")
        self.gamma = gamma
        self.label_smoothing = label_smoothing
        self.register_buffer("weight", weight if weight is not None else torch.zeros(0))

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        log_p = torch.log_softmax(logits, dim=1)
        p = log_p.exp()
        n_classes = logits.shape[1]
        one_hot = torch.zeros_like(logits).scatter_(1, target.unsqueeze(1), 1.0)
        if self.label_smoothing:
            one_hot = one_hot * (1 - self.label_smoothing) + self.label_smoothing / n_classes
        ce = -(one_hot * log_p).sum(dim=1)
        focal = (1.0 - p) ** self.gamma
        loss = focal.gather(1, target.unsqueeze(1)).squeeze(1) * ce
        if self.weight.numel():
            loss = loss * self.weight.to(loss.device)[target]
        return loss.mean()


def build_loss_fn(cfg: dict[str, Any] | None, weights: torch.Tensor | None = None) -> nn.Module:
    """Build the training loss from ``train.loss``: ``cross_entropy`` (default) or ``focal``."""
    cfg = cfg or {}
    name = str(cfg.get("name", "cross_entropy"))
    smoothing = float(cfg.get("label_smoothing", 0.0))
    if name == "cross_entropy":
        return nn.CrossEntropyLoss(weight=weights, label_smoothing=smoothing)
    if name == "focal":
        return FocalLoss(gamma=float(cfg.get("gamma", 2.0)), weight=weights, label_smoothing=smoothing)
    raise TrainingError(f"Unknown loss {name!r}; supported: cross_entropy | focal")



def fit(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    class_names: list[str],
    train_cfg: dict[str, Any],
    out_dir: str | Path,
    model_config: dict[str, Any],
    device: torch.device,
    loss_weights: torch.Tensor | None = None,
    tracker: Tracker | None = None,
    resume: bool = False,
    extra_state: dict[str, Any] | None = None,
) -> TrainResult:
    tracker = tracker or NullTracker()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    best_path, last_path = out / "best.pt", out / "last.pt"
    epochs = int(train_cfg["epochs"])
    es = train_cfg.get("early_stopping") or {}
    metric_key = str(es.get("metric", "val_macro_f1"))
    patience, min_delta = int(es.get("patience", 0)), float(es.get("min_delta", 0.0))

    model.to(device)
    loss_fn = build_loss_fn(train_cfg.get("loss"), loss_weights.to(device) if loss_weights is not None else None)
    clip = float(train_cfg.get("grad_clip_norm", 0.0))
    opt = build_optimizer(model, train_cfg["optimizer"])
    sched = build_scheduler(opt, train_cfg.get("scheduler", {"name": "none"}), epochs)

    history: list[dict[str, float]] = []
    best_metric, best_epoch, bad, start_epoch = -float("inf"), 0, 0, 0
    if resume and last_path.is_file():
        st = load_checkpoint(last_path)
        model.load_state_dict(st["model_state"])
        opt.load_state_dict(st["optimizer_state"])
        if sched is not None and st.get("scheduler_state"):
            sched.load_state_dict(st["scheduler_state"])
        history, best_metric, best_epoch = st["history"], st["best_metric"], st["best_epoch"]
        bad, start_epoch = st["bad_epochs"], st["epoch"]
        log.info("Resumed from %s at epoch %d", last_path, start_epoch)

    t0 = time.perf_counter()
    stopped_early = False
    for epoch in range(start_epoch + 1, epochs + 1):
        model.train()
        running, seen = 0.0, 0
        train_true: list[np.ndarray] = []
        train_pred: list[np.ndarray] = []
        for x, y in train_loader:
            if x.shape[0] < 2:  # BatchNorm cannot train on a single sample
                continue
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(x)
            loss = loss_fn(logits, y)
            if not torch.isfinite(loss):
                raise TrainingError(f"Non-finite training loss at epoch {epoch}: {loss.item()}")
            loss.backward()
            if clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step()
            running += loss.item() * x.shape[0]
            seen += x.shape[0]
            train_true.append(y.detach().cpu().numpy())
            train_pred.append(logits.detach().argmax(1).cpu().numpy())
        if seen == 0:
            raise TrainingError("No training batches were processed (dataset smaller than 2 samples?)")
        if sched is not None:
            sched.step()
        train_metrics = classification_metrics(
            np.concatenate(train_true), np.concatenate(train_pred), class_names
        )
        val = evaluate(model, val_loader, device, class_names, loss_fn)
        adequacy = validate_split_adequacy(
            class_names, "val", val["per_class"], min_samples_per_class=1
        )
        row = {
            "epoch": float(epoch),
            "train_loss": running / seen,
            "train_accuracy": train_metrics["accuracy"],
            "train_macro_f1": train_metrics["macro_f1"],
            "val_loss": val["loss"],
            "val_accuracy": val["accuracy"],
            "val_macro_f1": val["macro_f1"],
            "val_weighted_f1": val["weighted_f1"],
            "val_adequate": adequacy["adequate"],
            "val_missing_classes": adequacy["missing_classes"],
            "val_status": adequacy["status"],
            "lr": opt.param_groups[0]["lr"],
        }
        history.append(row)
        # The history row also carries non-scalar diagnostics (missing-class lists, status strings) for the JSON
        # report. Trackers accept metrics only, so filter to real numbers here instead of coercing a list to float.
        tracker.log_metrics(
            {k: float(v) for k, v in row.items() if isinstance(v, (int, float))},
            step=epoch,
        )
        # Checkpoint selection is only meaningful when validation can support the metric.
        # Never select a checkpoint on a validation split that lacks classes.
        current = row[metric_key]
        adequate = bool(adequacy["adequate"])
        improved = adequate and current > best_metric + min_delta
        if improved:
            best_metric, best_epoch, bad = current, epoch, 0
            save_checkpoint(
                best_path,
                {
                    "model_state": copy.deepcopy(model.state_dict()),
                    "model_config": model_config,
                    "class_names": class_names,
                    "epoch": epoch,
                    "metric_name": metric_key,
                    "metric": current,
                    **(extra_state or {}),
                },
            )
        else:
            bad += 1
        save_checkpoint(
            last_path,
            {
                "model_state": model.state_dict(),
                "optimizer_state": opt.state_dict(),
                "scheduler_state": sched.state_dict() if sched is not None else None,
                "model_config": model_config,
                "class_names": class_names,
                "epoch": epoch,
                "history": history,
                "best_metric": best_metric,
                "best_epoch": best_epoch,
                "bad_epochs": bad,
            },
        )
        log.info("epoch %d/%d train_loss=%.4f %s=%.4f", epoch, epochs, row["train_loss"], metric_key, current)
        if patience and bad >= patience:
            stopped_early = True
            log.info("Early stopping at epoch %d (best epoch %d)", epoch, best_epoch)
            break

    if not best_path.is_file():
        # Validation was never adequate, so no validation-macro-F1-based checkpoint was selected.
        # Fall back to the last checkpoint and mark the run VALIDATION_NOT_REPRESENTATIVE so
        # downstream stages do not treat it as a validated selection.
        log.warning(
            "Validation was never adequate (%s); no validation-based best checkpoint selected. "
            "Falling back to last checkpoint.",
            VALIDATION_NOT_REPRESENTATIVE,
        )
        save_checkpoint(
            best_path,
            {
                "model_state": model.state_dict(),
                "model_config": model_config,
                "class_names": class_names,
                "epoch": epochs,
                "metric_name": metric_key,
                "metric": float("nan"),
                "validation_not_representative": True,
                **(extra_state or {}),
            },
        )
        best_metric = float("nan")
        best_epoch = epochs
    return TrainResult(
        best_epoch=best_epoch,
        best_metric=best_metric,
        metric_name=metric_key,
        history=history,
        best_checkpoint=best_path,
        last_checkpoint=last_path,
        stopped_early=stopped_early,
        epochs_run=len(history),
        duration_s=time.perf_counter() - t0,
        resumed_from_epoch=start_epoch,
        validation_not_representative=bool(
            all(not r.get("val_adequate", False) for r in history)
        ),
    )

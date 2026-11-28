"""Build a :class:`Classifier` from the ``model`` section of ``configs/model.yaml``."""

from __future__ import annotations

from typing import Any

import torch

from uav_mlops.models.backbone import Classifier, ModelConfigError, build_backbone
from uav_mlops.utils.config import require_keys


def build_model(model_cfg: dict[str, Any]) -> Classifier:
    require_keys(model_cfg, ["name", "num_classes", "input_size", "normalization"], "model config")
    norm = model_cfg["normalization"]
    require_keys(norm, ["mean", "std"], "model.normalization")
    # `bn_momentum: null` in YAML means the cumulative moving average (see backbone.set_bn_momentum); float() would
    # turn that explicit "cumulative" into a crash, so the None case is passed through unchanged.
    bn_momentum = model_cfg.get("bn_momentum")
    backbone = build_backbone(
        model_cfg["name"],
        int(model_cfg["num_classes"]),
        bool(model_cfg.get("pretrained", False)),
        float(model_cfg.get("dropout", 0.2)),
        None if bn_momentum is None else float(bn_momentum),
    )
    return Classifier(backbone, list(norm["mean"]), list(norm["std"]))


def resolve_device(device: str = "auto") -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device not in ("cpu", "cuda"):
        raise ModelConfigError(f"device must be auto|cpu|cuda, got {device!r}")
    if device == "cuda" and not torch.cuda.is_available():
        raise ModelConfigError("device 'cuda' requested but CUDA is not available")
    return torch.device(device)


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())

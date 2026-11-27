"""Classifier = fixed normalisation + torchvision backbone.

Keeping normalisation inside the module means training, evaluation, ONNX export and the REST service all share one
input contract: float32 NCHW in [0, 1].
"""

from __future__ import annotations

import torch
from torch import nn

SUPPORTED = ("mobilenet_v3_small", "resnet18", "efficientnet_b0")


class ModelConfigError(ValueError):
    """Invalid model configuration."""


class Classifier(nn.Module):
    def __init__(self, backbone: nn.Module, mean: list[float], std: list[float]) -> None:
        super().__init__()
        if len(mean) != 3 or len(std) != 3 or any(s <= 0 for s in std):
            raise ModelConfigError("mean/std must have 3 entries and std must be > 0")
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1))
        self.backbone = backbone

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone((x - self.mean) / self.std)


def set_bn_momentum(module: nn.Module, momentum: float) -> int:
    """Set the momentum of every BatchNorm layer; return how many layers were changed.

    torchvision's MobileNetV3 builds its BatchNorm layers with momentum=0.01. Running statistics then barely move in
    a short run, so eval-mode (and therefore ONNX/serving) outputs are wrong even though train-mode accuracy is fine
    (observed: val accuracy 0.92 with batch statistics vs macro-F1 0.03 in eval mode after 30 epochs on a small set).
    """
    n = 0
    for m in module.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            m.momentum = momentum
            n += 1
    return n


def build_backbone(
    name: str, num_classes: int, pretrained: bool = False, dropout: float = 0.2, bn_momentum: float = 0.1
) -> nn.Module:
    net = _build_backbone(name, num_classes, pretrained, dropout)
    if not 0.0 < bn_momentum <= 1.0:
        raise ModelConfigError(f"bn_momentum must be in (0, 1], got {bn_momentum}")
    set_bn_momentum(net, bn_momentum)
    return net


def _build_backbone(name: str, num_classes: int, pretrained: bool, dropout: float) -> nn.Module:
    import torchvision.models as tvm

    if name not in SUPPORTED:
        raise ModelConfigError(f"Unknown backbone {name!r}; supported: {SUPPORTED}")
    if num_classes < 2:
        raise ModelConfigError(f"num_classes must be >= 2, got {num_classes}")
    if not 0.0 <= dropout < 1.0:
        raise ModelConfigError(f"dropout must be in [0, 1), got {dropout}")
    if name == "mobilenet_v3_small":
        weights = tvm.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        net = tvm.mobilenet_v3_small(weights=weights, dropout=dropout)
        in_f = net.classifier[-1].in_features
        net.classifier[-1] = nn.Linear(in_f, num_classes)
        return net
    if name == "efficientnet_b0":
        weights = tvm.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        net = tvm.efficientnet_b0(weights=weights)
        in_f = net.classifier[-1].in_features
        net.classifier[-1] = nn.Linear(in_f, num_classes)
        return net
    weights = tvm.ResNet18_Weights.DEFAULT if pretrained else None
    net = tvm.resnet18(weights=weights)
    net.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(net.fc.in_features, num_classes))
    return net

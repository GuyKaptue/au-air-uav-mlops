"""Train-time augmentation, kept separate from evaluation preprocessing.

Augmentation is a *training-only* contract: the same module is never used for validation, test or robustness
evaluation, so a metric can never be inflated by a random transform. The transforms operate on the float32 CHW tensor
in [0, 1] that :func:`uav_mlops.data.preprocess.to_model_input` produces, and they draw from the torch RNG, which
follows DataLoader worker seeding (so a run is reproducible from ``train.seed``).

Every transform here is justified by UAV imagery rather than by "more augmentation is better":

* horizontal flip -- vehicles seen from above have no canonical left/right; label-preserving.
* small rotation -- the UAV yaw drifts between frames; a few degrees models that.
* zoom jitter -- the crop margin is fixed at preparation time, so scale variation must come from training.
* brightness/contrast -- exposure changes with sun angle and auto-exposure.
* gaussian noise / motion blur -- sensor noise and platform motion, the two degradations the robustness suite
  also measures, so training on them is a targeted decision rather than a generic recipe.

Nothing here changes class identity: no vertical flip (a car from above flipped vertically is still a car, but the
road context is inverted), no colour inversion, no large-angle rotation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F


class AugmentError(ValueError):
    """Invalid augmentation configuration."""


@dataclass(frozen=True)
class AugmentSpec:
    """Probability/strength of each training transform. All strengths are 0 when disabled."""

    horizontal_flip: float = 0.5
    max_rotation_deg: float = 0.0
    zoom_range: float = 0.0
    brightness: float = 0.2
    contrast: float = 0.0
    gaussian_noise_std: float = 0.0
    motion_blur_prob: float = 0.0

    @classmethod
    def from_config(cls, cfg: Any) -> AugmentSpec:
        """Accept ``True``/``False``/``None`` (legacy) or a mapping of the fields above."""
        if cfg is None or cfg is False:
            return cls(horizontal_flip=0.0, brightness=0.0)
        if cfg is True:
            return cls()
        if not isinstance(cfg, dict):
            raise AugmentError(f"augment must be a bool or a mapping, got {type(cfg).__name__}")
        unknown = sorted(set(cfg) - set(cls.__dataclass_fields__))
        if unknown:
            raise AugmentError(f"unknown augmentation key(s): {unknown}")
        spec = cls(**{k: float(v) for k, v in cfg.items()})
        for name in ("horizontal_flip", "motion_blur_prob"):
            if not 0.0 <= getattr(spec, name) <= 1.0:
                raise AugmentError(f"{name} must be in [0, 1], got {getattr(spec, name)}")
        if not 0.0 <= spec.zoom_range < 1.0:
            raise AugmentError(f"zoom_range must be in [0, 1), got {spec.zoom_range}")
        if spec.max_rotation_deg < 0:
            raise AugmentError("max_rotation_deg must be >= 0")
        for name in ("brightness", "contrast", "gaussian_noise_std"):
            if getattr(spec, name) < 0:
                raise AugmentError(f"{name} must be >= 0")
        return spec

    @property
    def enabled(self) -> bool:
        return (
            self.horizontal_flip > 0
            or self.max_rotation_deg > 0
            or self.zoom_range > 0
            or self.brightness > 0
            or self.contrast > 0
            or self.gaussian_noise_std > 0
            or self.motion_blur_prob > 0
        )


def _rand() -> float:
    return float(torch.rand(1).item())


def _zoom(x: torch.Tensor, zoom: float) -> torch.Tensor:
    """Centre-crop by ``zoom`` then resize back: zoom < 1 magnifies, preserving the object in the centre."""
    _, h, w = x.shape
    new_h, new_w = max(int(round(h * zoom)), 2), max(int(round(w * zoom)), 2)
    top, left = (h - new_h) // 2, (w - new_w) // 2
    cropped = x[:, top : top + new_h, left : left + new_w]
    return F.interpolate(cropped.unsqueeze(0), size=(h, w), mode="bilinear", align_corners=False).squeeze(0)


def _rotate(x: torch.Tensor, degrees: float) -> torch.Tensor:
    theta = math.radians(degrees)
    cos, sin = math.cos(theta), math.sin(theta)
    matrix = torch.tensor([[cos, -sin, 0.0], [sin, cos, 0.0]], dtype=x.dtype)
    grid = F.affine_grid(matrix.unsqueeze(0), [1, *x.shape], align_corners=False)
    return F.grid_sample(x.unsqueeze(0), grid, align_corners=False, padding_mode="border").squeeze(0)


def _motion_blur(x: torch.Tensor, length: int = 5) -> torch.Tensor:
    kernel = torch.zeros(1, 1, 1, length, dtype=x.dtype)
    kernel[..., :] = 1.0 / length
    out = F.conv2d(x.unsqueeze(0), kernel.repeat(3, 1, 1, 1), padding=(0, length // 2), groups=3)
    return out.squeeze(0)


def augment_image(x: torch.Tensor, spec: AugmentSpec) -> torch.Tensor:
    """Apply the configured random transforms to one CHW tensor in [0, 1]."""
    if spec.horizontal_flip and _rand() < spec.horizontal_flip:
        x = torch.flip(x, dims=[2])
    if spec.zoom_range > 0:
        x = _zoom(x, 1.0 - spec.zoom_range * _rand())
    if spec.max_rotation_deg > 0:
        x = _rotate(x, (2.0 * _rand() - 1.0) * spec.max_rotation_deg)
    if spec.brightness > 0:
        x = x * (1.0 + spec.brightness * (2.0 * _rand() - 1.0))
    if spec.contrast > 0:
        mean = x.mean(dim=(1, 2), keepdim=True)
        x = (x - mean) * (1.0 + spec.contrast * (2.0 * _rand() - 1.0)) + mean
    if spec.motion_blur_prob and _rand() < spec.motion_blur_prob:
        x = _motion_blur(x)
    if spec.gaussian_noise_std > 0:
        x = x + torch.randn_like(x) * spec.gaussian_noise_std
    return x.clamp_(0.0, 1.0)

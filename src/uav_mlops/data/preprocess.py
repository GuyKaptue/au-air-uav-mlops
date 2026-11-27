"""Crop geometry and the model-input contract shared by training, evaluation and serving.

Contract (decision D-04): a crop is an RGB uint8 array (H, W, 3) of side ``size``. The model input is float32 NCHW in
[0, 1]; mean/std normalisation lives INSIDE the model, so every consumer feeds the same representation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image

_RESAMPLE = {
    "nearest": Image.Resampling.NEAREST,
    "bilinear": Image.Resampling.BILINEAR,
    "bicubic": Image.Resampling.BICUBIC,
    "lanczos": Image.Resampling.LANCZOS,
}

REASON_TOO_SMALL = "box_too_small"
REASON_OUTSIDE = "mostly_outside_image"


class PreprocessError(ValueError):
    """Invalid preprocessing parameters or inputs."""


@dataclass(frozen=True)
class CropSpec:
    size: int = 96
    context_margin: float = 0.15
    min_box_side_px: float = 8.0
    min_visible_fraction: float = 0.6
    resample: str = "bilinear"

    def __post_init__(self) -> None:
        if self.size < 8:
            raise PreprocessError(f"crop size must be >= 8, got {self.size}")
        if not 0.0 <= self.context_margin <= 2.0:
            raise PreprocessError(f"context_margin must be in [0, 2], got {self.context_margin}")
        if not 0.0 < self.min_visible_fraction <= 1.0:
            raise PreprocessError("min_visible_fraction must be in (0, 1]")
        if self.min_box_side_px < 0:
            raise PreprocessError("min_box_side_px must be >= 0")
        if self.resample not in _RESAMPLE:
            raise PreprocessError(f"resample must be one of {sorted(_RESAMPLE)}, got {self.resample!r}")

    @classmethod
    def from_config(cls, crop_cfg: dict) -> CropSpec:
        return cls(
            size=int(crop_cfg["size"]),
            context_margin=float(crop_cfg["context_margin"]),
            min_box_side_px=float(crop_cfg["min_box_side_px"]),
            min_visible_fraction=float(crop_cfg["min_visible_fraction"]),
            resample=str(crop_cfg.get("resample", "bilinear")),
        )

    def to_dict(self) -> dict:
        return {
            "size": self.size,
            "context_margin": self.context_margin,
            "min_box_side_px": self.min_box_side_px,
            "min_visible_fraction": self.min_visible_fraction,
            "resample": self.resample,
        }


def compute_crop_region(
    left: float, top: float, width: float, height: float, img_w: int, img_h: int, spec: CropSpec
) -> tuple[tuple[int, int, int, int] | None, str | None]:
    """Compute the square crop region ``(x0, y0, x1, y1)`` for a box, or ``(None, reason)``.

    Strategy: the visible part of the box must be at least ``min_visible_fraction`` of the box; the square side is
    the clipped box's longer side times ``1 + 2*context_margin`` (capped by the image's shorter side), centred on the
    clipped box and shifted (not stretched) back inside the image.
    """
    if img_w <= 0 or img_h <= 0:
        raise PreprocessError(f"image size must be positive, got {img_w}x{img_h}")
    if width <= 0 or height <= 0:
        raise PreprocessError("box width/height must be positive")
    if min(width, height) < spec.min_box_side_px:
        return None, REASON_TOO_SMALL

    cl, ct = max(left, 0.0), max(top, 0.0)
    cr, cb = min(left + width, float(img_w)), min(top + height, float(img_h))
    if cr <= cl or cb <= ct:
        return None, REASON_OUTSIDE
    visible = ((cr - cl) * (cb - ct)) / (width * height)
    if visible < spec.min_visible_fraction:
        return None, REASON_OUTSIDE

    cx, cy = (cl + cr) / 2.0, (ct + cb) / 2.0
    side = max(cr - cl, cb - ct) * (1.0 + 2.0 * spec.context_margin)
    side = min(side, float(min(img_w, img_h)))
    side_i = max(int(round(side)), 1)
    x0 = int(round(cx - side_i / 2.0))
    y0 = int(round(cy - side_i / 2.0))
    x0 = min(max(x0, 0), img_w - side_i)
    y0 = min(max(y0, 0), img_h - side_i)
    return (x0, y0, x0 + side_i, y0 + side_i), None


def resize_square(img: Image.Image, size: int, resample: str = "bilinear") -> np.ndarray:
    """Resize a PIL image to ``size`` x ``size`` and return an RGB uint8 HWC array.

    Used by dataset preparation AND the inference service, so both apply the identical operation.
    """
    if resample not in _RESAMPLE:
        raise PreprocessError(f"unknown resample {resample!r}")
    rgb = img.convert("RGB")
    out = rgb.resize((size, size), resample=_RESAMPLE[resample])
    return np.asarray(out, dtype=np.uint8)


def crop_and_resize(
    img: Image.Image, region: tuple[int, int, int, int], size: int, resample: str = "bilinear"
) -> np.ndarray:
    return resize_square(img.convert("RGB").crop(region), size, resample)


def to_model_input(batch_hwc_uint8: np.ndarray) -> np.ndarray:
    """uint8 (H,W,3) or (N,H,W,3) -> float32 (N,3,H,W) in [0, 1]. This is the model input contract."""
    arr = np.asarray(batch_hwc_uint8)
    if arr.dtype != np.uint8:
        raise PreprocessError(f"expected uint8 pixels, got {arr.dtype}")
    if arr.ndim == 3:
        arr = arr[None]
    if arr.ndim != 4 or arr.shape[-1] != 3:
        raise PreprocessError(f"expected (N,H,W,3) or (H,W,3), got shape {arr.shape}")
    return np.ascontiguousarray(arr.transpose(0, 3, 1, 2), dtype=np.float32) / np.float32(255.0)

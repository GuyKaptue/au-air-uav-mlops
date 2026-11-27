"""Deterministic image perturbations ("simulation-style" stress tests).

Every function maps ``(uint8 HWC array, seed) -> uint8 HWC array`` and is a pure function of its arguments. Physical
fidelity: fog uses the standard single-scattering form I' = t*I + (1-t)*A with uniform transmission (approximate);
low light is a linear gain (ignores sensor noise amplification); motion blur is a 1-D box kernel; noise is i.i.d.
Gaussian. None of these reproduce real weather, optics or sensor behaviour.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np


class ConditionError(ValueError):
    """Unknown condition or invalid parameters."""


def _clip(a: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(a), 0, 255).astype(np.uint8)


def _check(img: np.ndarray) -> np.ndarray:
    if img.dtype != np.uint8 or img.ndim != 3 or img.shape[-1] != 3:
        raise ConditionError(f"expected uint8 HWC RGB, got {img.dtype} {img.shape}")
    return img.astype(np.float32)


def clear(img: np.ndarray, seed: int, **_: Any) -> np.ndarray:
    _check(img)
    return img.copy()


def low_light(img: np.ndarray, seed: int, gain: float = 0.45) -> np.ndarray:
    if not 0.0 < gain <= 1.0:
        raise ConditionError(f"gain must be in (0, 1], got {gain}")
    return _clip(_check(img) * gain)


def low_contrast(img: np.ndarray, seed: int, factor: float = 0.5) -> np.ndarray:
    if not 0.0 <= factor <= 1.0:
        raise ConditionError(f"factor must be in [0, 1], got {factor}")
    a = _check(img)
    return _clip(a.mean() + factor * (a - a.mean()))


def fog_haze(img: np.ndarray, seed: int, transmission: float = 0.65, airlight: float = 210.0) -> np.ndarray:
    if not 0.0 < transmission <= 1.0 or not 0.0 <= airlight <= 255.0:
        raise ConditionError("transmission must be in (0, 1] and airlight in [0, 255]")
    return _clip(transmission * _check(img) + (1.0 - transmission) * airlight)


def motion_blur(img: np.ndarray, seed: int, length: int = 7, axis: str = "horizontal") -> np.ndarray:
    if length < 1 or axis not in ("horizontal", "vertical"):
        raise ConditionError("length must be >= 1 and axis 'horizontal' or 'vertical'")
    a = _check(img)
    ax = 1 if axis == "horizontal" else 0
    pad = [(0, 0)] * 3
    pad[ax] = (length // 2, length - 1 - length // 2)
    padded = np.pad(a, pad, mode="edge")
    n = a.shape[ax]
    acc = sum(np.take(padded, range(k, k + n), axis=ax) for k in range(length))
    return _clip(acc / length)


def sensor_noise(img: np.ndarray, seed: int, sigma: float = 18.0) -> np.ndarray:
    if sigma < 0:
        raise ConditionError("sigma must be >= 0")
    rng = np.random.default_rng(seed)
    return _clip(_check(img) + rng.normal(0.0, sigma, size=img.shape))


CONDITIONS: dict[str, Callable[..., np.ndarray]] = {
    "clear": clear,
    "low_light": low_light,
    "low_contrast": low_contrast,
    "fog_haze": fog_haze,
    "motion_blur": motion_blur,
    "sensor_noise": sensor_noise,
}


def build_condition(name: str, params: dict[str, Any] | None = None) -> Callable[[np.ndarray, int], np.ndarray]:
    """Return ``f(img, seed)`` with parameters bound. Unknown names or parameters raise :class:`ConditionError`."""
    if name not in CONDITIONS:
        raise ConditionError(f"Unknown condition {name!r}; available: {sorted(CONDITIONS)}")
    fn, bound = CONDITIONS[name], dict(params or {})
    try:  # fail at build time, not on the first sample
        fn(np.zeros((2, 2, 3), np.uint8), 0, **bound)
    except TypeError as exc:
        raise ConditionError(f"Invalid parameters for {name!r}: {exc}") from exc
    return lambda img, seed: fn(img, seed, **bound)

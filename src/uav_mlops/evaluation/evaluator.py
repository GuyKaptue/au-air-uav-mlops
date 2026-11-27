"""Evaluate an ONNX Runtime session on a prepared split, optionally under a deterministic perturbation."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import onnxruntime as ort

from uav_mlops.data.preprocess import to_model_input
from uav_mlops.training.metrics import classification_metrics

Perturbation = Callable[[np.ndarray, int], np.ndarray]


def predict_onnx(
    session: ort.InferenceSession,
    images_uint8: np.ndarray,
    batch_size: int = 64,
    perturb: Perturbation | None = None,
    seed: int = 0,
) -> np.ndarray:
    """Return logits (N, K). Per-sample perturbation seed = ``seed + index`` (independent of batching)."""
    name = session.get_inputs()[0].name
    out = []
    for start in range(0, len(images_uint8), batch_size):
        chunk = np.array(images_uint8[start : start + batch_size])
        if perturb is not None:
            chunk = np.stack([perturb(chunk[i], seed + start + i) for i in range(len(chunk))])
        out.append(session.run(None, {name: to_model_input(chunk)})[0])
    return np.concatenate(out)


def evaluate_session(
    session: ort.InferenceSession,
    images_uint8: np.ndarray,
    labels: np.ndarray,
    class_names: list[str],
    perturb: Perturbation | None = None,
    seed: int = 0,
    batch_size: int = 64,
) -> dict[str, Any]:
    logits = predict_onnx(session, images_uint8, batch_size, perturb, seed)
    return classification_metrics(labels, logits.argmax(1), class_names)

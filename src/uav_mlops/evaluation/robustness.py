"""Per-condition evaluation of an ONNX model on identical samples, compared with the clear baseline."""

from __future__ import annotations

from typing import Any

import numpy as np
import onnxruntime as ort

from uav_mlops.evaluation.evaluator import evaluate_session
from uav_mlops.evaluation.sim_conditions import build_condition


class RobustnessError(ValueError):
    """Invalid robustness configuration."""


def evaluate_conditions(
    session: ort.InferenceSession,
    images: np.ndarray,
    labels: np.ndarray,
    class_names: list[str],
    conditions: dict[str, dict[str, Any]],
    seed: int,
    batch_size: int = 64,
) -> dict[str, Any]:
    """Run every condition on the SAME samples with the same seed; report deltas relative to ``clear``."""
    if "clear" not in conditions:
        raise RobustnessError("the 'clear' baseline condition is required")
    per: dict[str, Any] = {}
    for name, params in conditions.items():
        m = evaluate_session(session, images, labels, class_names, build_condition(name, params), seed, batch_size)
        per[name] = {
            "params": dict(params),
            "accuracy": m["accuracy"],
            "macro_f1": m["macro_f1"],
            "weighted_f1": m["weighted_f1"],
            "per_class_f1": {c: v["f1"] for c, v in m["per_class"].items()},
        }
    base = per["clear"]
    for row in per.values():
        row["macro_f1_drop_vs_clear"] = base["macro_f1"] - row["macro_f1"]
        row["accuracy_drop_vs_clear"] = base["accuracy"] - row["accuracy"]
    degraded = {k: v for k, v in per.items() if k != "clear"}
    worst = min(degraded, key=lambda k: degraded[k]["macro_f1"]) if degraded else None
    return {
        "seed": seed,
        "n_samples": int(len(labels)),
        "conditions": per,
        "worst_condition": worst,
        "worst_macro_f1": degraded[worst]["macro_f1"] if worst else None,
        "scope_note": "Controlled image perturbations on crops; not a physical UAV simulation.",
    }

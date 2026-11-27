"""Numerical parity between a PyTorch model and an ONNX Runtime session.

Criterion (allclose semantics): every logit must satisfy |y_torch - y_onnx| <= atol + rtol * |y_torch|. A purely
absolute tolerance is wrong here: trained-network logits can reach O(100), where float32 rounding alone gives
absolute differences of 1e-4..1e-3 (observed relative error ~4e-5 on this repository's models). ``max_abs_error``
is still reported. Parity (small numeric drift) and decision agreement
(same argmax) are different criteria: tiny drift can still flip a near-tie, and larger drift may not change any
decision. Both are measured and gated separately.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch

from uav_mlops.utils.logging import get_logger

log = get_logger("export.parity")


class ParityError(RuntimeError):
    """Parity check failed; the next pipeline stage must not run."""


def make_session(path: str | Path, threads: int = 1, provider: str = "CPUExecutionProvider") -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.log_severity_level = 3
    if provider not in ort.get_available_providers():
        raise ParityError(f"Execution provider {provider} unavailable; have {ort.get_available_providers()}")
    return ort.InferenceSession(str(path), sess_options=opts, providers=[provider])


@torch.no_grad()
def torch_logits(model: torch.nn.Module, x: np.ndarray) -> np.ndarray:
    return model.eval()(torch.from_numpy(x)).numpy()


def ort_logits(session: ort.InferenceSession, x: np.ndarray) -> np.ndarray:
    return session.run(None, {session.get_inputs()[0].name: x})[0]


def compare_logits(
    ref: np.ndarray, test: np.ndarray, atol: float = 1e-4, rtol: float = 1e-3, rel_floor: float = 1e-3
) -> dict[str, Any]:
    if ref.shape != test.shape:
        raise ParityError(f"output shape mismatch: {ref.shape} vs {test.shape}")
    diff = np.abs(ref.astype(np.float64) - test.astype(np.float64))
    meaningful = np.abs(ref) > rel_floor  # relative error is meaningless near zero
    rel = diff[meaningful] / np.abs(ref[meaningful]) if meaningful.any() else np.array([0.0])
    excess = diff - (atol + rtol * np.abs(ref.astype(np.float64)))
    return {
        "max_abs_error": float(diff.max()),
        "max_tolerance_excess": float(excess.max()),  # <= 0 means every logit is within atol + rtol*|ref|
        "mean_abs_error": float(diff.mean()),
        "max_rel_error": float(rel.max()),
        "n_samples": int(ref.shape[0]),
        "prediction_agreement": float((ref.argmax(1) == test.argmax(1)).mean()),
    }


def parity_inputs(real_batch: np.ndarray | None, n_random: int, size: int, seed: int = 0) -> dict[str, np.ndarray]:
    """Representative inputs: real samples (if given), random noise, and the extremes (all 0, all 1)."""
    rng = np.random.default_rng(seed)
    out: dict[str, np.ndarray] = {
        "random": rng.random((n_random, 3, size, size), dtype=np.float32),
        "zeros": np.zeros((2, 3, size, size), dtype=np.float32),
        "ones": np.ones((2, 3, size, size), dtype=np.float32),
    }
    if real_batch is not None:
        out["real"] = np.ascontiguousarray(real_batch, dtype=np.float32)
    return out


def check_parity(
    model: torch.nn.Module,
    onnx_path: str | Path,
    inputs: dict[str, np.ndarray],
    atol: float,
    rtol: float,
    min_agreement: float,
) -> dict[str, Any]:
    """Compare on every input set and on single-sample batches (dynamic-batch check). Raises on any violation."""
    sess = make_session(onnx_path)
    per_set: dict[str, Any] = {}
    failures: list[str] = []
    for name, x in inputs.items():
        res = compare_logits(torch_logits(model, x), ort_logits(sess, x), atol, rtol)
        per_set[name] = res
        if res["max_tolerance_excess"] > 0:
            failures.append(
                f"{name}: max_abs_error {res['max_abs_error']:.3e} exceeds atol {atol:.1e} + rtol {rtol:.1e}*|ref|"
            )
        if res["prediction_agreement"] < min_agreement:
            failures.append(f"{name}: agreement {res['prediction_agreement']:.3f} < {min_agreement:.3f}")
    first = next(iter(inputs.values()))
    single = compare_logits(torch_logits(model, first[:1]), ort_logits(sess, first[:1]), atol, rtol)
    per_set["batch_size_1"] = single
    if single["max_tolerance_excess"] > 0:
        failures.append(f"batch_size_1: max_abs_error {single['max_abs_error']:.3e} exceeds atol/rtol tolerance")
    report = {
        "onnx_path": str(onnx_path),
        "tolerances": {"atol": atol, "rtol": rtol, "min_agreement": min_agreement},
        "per_input_set": per_set,
        "max_abs_error": max(r["max_abs_error"] for r in per_set.values()),
        "min_prediction_agreement": min(r["prediction_agreement"] for r in per_set.values()),
        "passed": not failures,
        "failures": failures,
    }
    if failures:
        raise ParityError("ONNX parity failed: " + "; ".join(failures))
    return report

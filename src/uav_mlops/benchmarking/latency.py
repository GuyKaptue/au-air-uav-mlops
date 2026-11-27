"""Latency / throughput benchmarking of an ONNX Runtime session on the host machine."""

from __future__ import annotations

import platform
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

from uav_mlops.export.parity import make_session


class BenchmarkError(ValueError):
    """Invalid benchmark parameters."""


def cpu_info() -> dict[str, Any]:
    model, flags = "unknown", []
    try:
        text = Path("/proc/cpuinfo").read_text()
        m = re.search(r"model name\s*:\s*(.+)", text)
        model = m.group(1).strip() if m else model
        f = re.search(r"flags\s*:\s*(.+)", text)
        wanted = ("avx2", "avx512f", "avx512_vnni", "avx_vnni", "avx512bw", "fma", "amx_int8", "asimddp")
        flags = sorted(w for w in wanted if f and w in f.group(1).split())
    except OSError:
        pass
    import os

    return {
        "cpu_model": model,
        "logical_cores": os.cpu_count(),
        "int8_relevant_flags": flags,
        "machine": platform.machine(),
    }


def host_context(provider: str, threads: int) -> dict[str, Any]:
    return {
        **cpu_info(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "onnxruntime": ort.__version__,
        "execution_provider": provider,
        "intra_op_threads": threads,
        "timer": "time.perf_counter_ns",
    }


def benchmark_session(
    session: ort.InferenceSession,
    batch_size: int,
    input_size: int,
    warmup: int,
    iterations: int,
    repeats: int,
    seed: int = 0,
) -> dict[str, Any]:
    """Warm up, then time ``iterations`` runs ``repeats`` times. Percentiles are over all measured runs."""
    if min(batch_size, input_size, iterations, repeats) < 1 or warmup < 0:
        raise BenchmarkError("batch_size, input_size, iterations, repeats must be >= 1 and warmup >= 0")
    name = session.get_inputs()[0].name
    x = np.random.default_rng(seed).random((batch_size, 3, input_size, input_size), dtype=np.float32)
    for _ in range(warmup):
        session.run(None, {name: x})
    samples_ms: list[float] = []
    repeat_medians: list[float] = []
    for _ in range(repeats):
        block = []
        for _ in range(iterations):
            t0 = time.perf_counter_ns()
            session.run(None, {name: x})
            block.append((time.perf_counter_ns() - t0) / 1e6)
        samples_ms.extend(block)
        repeat_medians.append(float(np.median(block)))
    a = np.array(samples_ms)
    return {
        "batch_size": batch_size,
        "warmup_iterations": warmup,
        "measured_iterations": len(a),
        "repeats": repeats,
        "mean_ms": float(a.mean()),
        "std_ms": float(a.std(ddof=1)) if len(a) > 1 else 0.0,
        "p50_ms": float(np.percentile(a, 50)),
        "p95_ms": float(np.percentile(a, 95)),
        "p99_ms": float(np.percentile(a, 99)),
        "min_ms": float(a.min()),
        "repeat_median_spread_ms": float(max(repeat_medians) - min(repeat_medians)),
        "throughput_samples_per_s": float(batch_size / (a.mean() / 1000.0)),
    }


def benchmark_model(
    onnx_path: str | Path,
    input_size: int,
    batch_sizes: list[int],
    warmup: int,
    iterations: int,
    repeats: int,
    provider: str = "CPUExecutionProvider",
    threads: int = 1,
) -> dict[str, Any]:
    sess = make_session(onnx_path, threads=threads, provider=provider)
    return {
        "onnx_path": str(onnx_path),
        "context": host_context(provider, threads),
        "results": {str(b): benchmark_session(sess, b, input_size, warmup, iterations, repeats) for b in batch_sizes},
    }

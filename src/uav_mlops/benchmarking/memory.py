"""Resident-memory measurement in a FRESH subprocess so model loading is isolated from the caller's heap.

Method: RSS (psutil) after interpreter + imports (baseline), after creating the session, and after N inference runs.
``session_rss_mb`` = after_runs - baseline. RSS includes shared libraries touched by ORT, so treat it as an
approximate host-level footprint, not an embedded memory budget.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

_CHILD = r"""
import json, sys, numpy as np, psutil, onnxruntime as ort
path, size, batch, runs = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
proc = psutil.Process()
base = proc.memory_info().rss
so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.log_severity_level = 3
sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
loaded = proc.memory_info().rss
x = np.random.default_rng(0).random((batch, 3, size, size), dtype=np.float32)
name = sess.get_inputs()[0].name
peak = loaded
for _ in range(runs):
    sess.run(None, {name: x}); peak = max(peak, proc.memory_info().rss)
print(json.dumps({"baseline": base, "after_load": loaded, "peak_after_runs": peak}))
"""


class MemoryMeasureError(RuntimeError):
    """The measurement subprocess failed."""


def measure_rss_mb(onnx_path: str | Path, input_size: int, batch_size: int = 1, runs: int = 20) -> dict[str, Any]:
    proc = subprocess.run(
        [sys.executable, "-I", "-c", _CHILD, str(onnx_path), str(input_size), str(batch_size), str(runs)],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    if proc.returncode != 0:
        raise MemoryMeasureError(f"memory probe failed: {proc.stderr[-500:]}")
    raw = json.loads(proc.stdout.strip().splitlines()[-1])
    mb = 1024 * 1024
    return {
        "method": "fresh-subprocess psutil RSS; session_rss_mb = peak_after_runs - baseline",
        "baseline_mb": raw["baseline"] / mb,
        "after_load_mb": raw["after_load"] / mb,
        "peak_after_runs_mb": raw["peak_after_runs"] / mb,
        "session_rss_mb": (raw["peak_after_runs"] - raw["baseline"]) / mb,
        "batch_size": batch_size,
        "runs": runs,
    }

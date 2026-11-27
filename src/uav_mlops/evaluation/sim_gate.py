"""Configurable promotion gates. A gate with a missing metric FAILS (never passes by omission)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from uav_mlops.data.checksum import sha256_file
from uav_mlops.utils.config import ConfigError

# name -> (metric key in the flat metrics dict, comparison)
GATE_SPECS: dict[str, tuple[str, str]] = {
    "min_clear_macro_f1": ("clear_macro_f1", ">="),
    "min_worst_condition_macro_f1": ("worst_condition_macro_f1", ">="),
    "max_degradation_drop": ("degradation_drop", "<="),
    "max_parity_excess": ("parity_max_tolerance_excess", "<="),
    "min_prediction_agreement": ("parity_min_agreement", ">="),
    "max_quant_macro_f1_drop": ("quant_macro_f1_drop", "<="),
    "max_p95_latency_ms": ("p95_latency_ms", "<="),
    "max_model_size_mb": ("model_size_mb", "<="),
}


@dataclass(frozen=True)
class GateResult:
    name: str
    metric: str
    value: float | bool | None
    threshold: float | bool
    comparison: str
    passed: bool
    reason: str
    justification: str


def _check_one(name: str, spec: dict[str, Any], metrics: dict[str, Any]) -> GateResult:
    key, cmp_ = GATE_SPECS[name]
    thr = spec["threshold"]
    just = str(spec.get("justification", ""))
    value = metrics.get(key)
    if value is None:
        return GateResult(name, key, None, thr, cmp_, False, f"metric {key!r} is missing", just)
    ok = value >= thr if cmp_ == ">=" else value <= thr
    reason = "ok" if ok else f"{key}={value:.4g} violates {cmp_} {thr}"
    return GateResult(name, key, float(value), thr, cmp_, bool(ok), reason, just)


def check_artifact_integrity(artifacts: dict[str, str]) -> tuple[bool, str]:
    """``artifacts`` maps file path -> expected SHA-256."""
    if not artifacts:
        return False, "no artifacts listed"
    for path, expected in artifacts.items():
        try:
            actual = sha256_file(path)
        except FileNotFoundError:
            return False, f"artifact missing: {path}"
        if actual != expected:
            return False, f"checksum mismatch: {path}"
    return True, "all artifacts match their recorded SHA-256"


def evaluate_gates(
    metrics: dict[str, Any], gates_cfg: dict[str, Any], artifacts: dict[str, str] | None = None
) -> dict[str, Any]:
    """Evaluate every configured gate. Does not modify ``metrics``. Returns a structured report."""
    unknown = [k for k in gates_cfg if k not in GATE_SPECS and k not in ("status", "require_artifact_integrity")]
    if unknown:
        raise ConfigError(f"Unknown gate(s) in configuration: {unknown}; known: {sorted(GATE_SPECS)}")
    results: list[GateResult] = []
    for name in GATE_SPECS:
        if name in gates_cfg:
            if "threshold" not in gates_cfg[name]:
                raise ConfigError(f"gate {name!r} has no threshold")
            results.append(_check_one(name, gates_cfg[name], metrics))
    integ = gates_cfg.get("require_artifact_integrity")
    if integ and integ.get("threshold"):
        ok, why = check_artifact_integrity(artifacts or {})
        results.append(
            GateResult(
                "require_artifact_integrity", "artifacts", ok, True, "==", ok, why, str(integ.get("justification", ""))
            )
        )
    if not results:
        raise ConfigError("no gates configured; refusing to approve by default")
    failed = [r for r in results if not r.passed]
    return {
        "passed": not failed,
        "threshold_status": gates_cfg.get("status", "UNSPECIFIED"),
        "n_gates": len(results),
        "n_failed": len(failed),
        "failures": [r.reason if r.name != "require_artifact_integrity" else f"integrity: {r.reason}" for r in failed],
        "results": [r.__dict__ for r in results],
    }


def flatten_metrics(
    clear_fp32: dict[str, Any] | None = None,
    robustness: dict[str, Any] | None = None,
    parity: dict[str, Any] | None = None,
    quant_int8_clear: dict[str, Any] | None = None,
    benchmark_p95_ms: float | None = None,
    model_size_mb: float | None = None,
) -> dict[str, Any]:
    """Build the flat metric dict consumed by :func:`evaluate_gates`; absent inputs stay absent (-> gate fails)."""
    m: dict[str, Any] = {}
    if clear_fp32 is not None:
        m["clear_macro_f1"] = clear_fp32["macro_f1"]
    if robustness and robustness.get("worst_macro_f1") is not None:
        m["worst_condition_macro_f1"] = robustness["worst_macro_f1"]
        m["degradation_drop"] = robustness["conditions"]["clear"]["macro_f1"] - robustness["worst_macro_f1"]
    if parity is not None:
        m["parity_max_tolerance_excess"] = max(r["max_tolerance_excess"] for r in parity["per_input_set"].values())
        m["parity_min_agreement"] = parity["min_prediction_agreement"]
    if quant_int8_clear is not None and clear_fp32 is not None:
        m["quant_macro_f1_drop"] = clear_fp32["macro_f1"] - quant_int8_clear["macro_f1"]
    if benchmark_p95_ms is not None:
        m["p95_latency_ms"] = benchmark_p95_ms
    if model_size_mb is not None:
        m["model_size_mb"] = model_size_mb
    return m

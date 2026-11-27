import copy

import pytest

from uav_mlops.evaluation.sim_gate import GATE_SPECS, check_artifact_integrity, evaluate_gates, flatten_metrics
from uav_mlops.utils.config import ConfigError, load_named

GATES = load_named("gates")["gates"]
GOOD = {
    "clear_macro_f1": 0.9,
    "worst_condition_macro_f1": 0.8,
    "degradation_drop": 0.1,
    "parity_max_tolerance_excess": -1e-3,
    "parity_min_agreement": 1.0,
    "quant_macro_f1_drop": 0.01,
    "p95_latency_ms": 5.0,
    "model_size_mb": 6.0,
}


@pytest.fixture()
def art(tmp_path):
    f = tmp_path / "m.onnx"
    f.write_bytes(b"model")
    from uav_mlops.data.checksum import sha256_file

    return {str(f): sha256_file(f)}


def test_all_gates_pass_for_good_metrics(art):
    rep = evaluate_gates(GOOD, GATES, art)
    assert rep["passed"] and rep["n_failed"] == 0 and rep["n_gates"] == len(GATE_SPECS) + 1
    assert rep["threshold_status"] == "PROPOSED_NOT_VALIDATED"


@pytest.mark.parametrize(
    ("key", "bad"),
    [
        ("clear_macro_f1", 0.1),
        ("worst_condition_macro_f1", 0.1),
        ("degradation_drop", 0.9),
        ("parity_max_tolerance_excess", 0.5),
        ("parity_min_agreement", 0.9),
        ("quant_macro_f1_drop", 0.3),
        ("p95_latency_ms", 500.0),
        ("model_size_mb", 99.0),
    ],
)
def test_each_gate_blocks_exactly_when_violated(key, bad, art):
    rep = evaluate_gates({**GOOD, key: bad}, GATES, art)
    assert not rep["passed"] and rep["n_failed"] == 1
    failed = next(r for r in rep["results"] if not r["passed"])
    assert failed["metric"] == key and failed["value"] == bad and key in failed["reason"]


@pytest.mark.parametrize("key", sorted(GOOD))
def test_missing_metric_fails_the_gate_never_passes_by_omission(key, art):
    metrics = {k: v for k, v in GOOD.items() if k != key}
    rep = evaluate_gates(metrics, GATES, art)
    assert not rep["passed"] and any("missing" in f for f in rep["failures"])


def test_threshold_boundaries_are_inclusive(art):
    assert evaluate_gates({**GOOD, "clear_macro_f1": GATES["min_clear_macro_f1"]["threshold"]}, GATES, art)["passed"]
    assert evaluate_gates({**GOOD, "p95_latency_ms": GATES["max_p95_latency_ms"]["threshold"]}, GATES, art)["passed"]


def test_metrics_are_not_modified_to_force_a_pass(art):
    m = {**GOOD, "clear_macro_f1": 0.1}
    snap = copy.deepcopy(m)
    assert not evaluate_gates(m, GATES, art)["passed"]
    assert m == snap


def test_integrity_gate(tmp_path, art):
    path = next(iter(art))
    assert check_artifact_integrity(art)[0]
    with open(path, "ab") as fh:
        fh.write(b"x")
    ok, why = check_artifact_integrity(art)
    assert not ok and "mismatch" in why
    assert not evaluate_gates(GOOD, GATES, art)["passed"]
    assert not check_artifact_integrity({})[0]
    assert "missing" in check_artifact_integrity({str(tmp_path / "gone"): "0" * 64})[1]


def test_configuration_errors():
    with pytest.raises(ConfigError, match="Unknown gate"):
        evaluate_gates(GOOD, {"max_vibes": {"threshold": 1}})
    with pytest.raises(ConfigError, match="no threshold"):
        evaluate_gates(GOOD, {"min_clear_macro_f1": {}})
    with pytest.raises(ConfigError, match="no gates configured"):
        evaluate_gates(GOOD, {"status": "x"})


def test_gate_subset_only_evaluates_configured_gates():
    rep = evaluate_gates({"clear_macro_f1": 0.5}, {"min_clear_macro_f1": {"threshold": 0.4}})
    assert rep["passed"] and rep["n_gates"] == 1


def test_every_repository_gate_documents_justification_and_proposed_status():
    assert GATES["status"] == "PROPOSED_NOT_VALIDATED"
    for name in list(GATE_SPECS) + ["require_artifact_integrity"]:
        assert GATES[name]["justification"].strip()


def test_flatten_metrics_handles_absent_inputs_and_computes_deltas():
    clear = {"macro_f1": 0.9}
    rob = {"worst_macro_f1": 0.6, "conditions": {"clear": {"macro_f1": 0.9}}}
    parity = {
        "per_input_set": {"a": {"max_tolerance_excess": -0.1}, "b": {"max_tolerance_excess": -0.01}},
        "min_prediction_agreement": 1.0,
    }
    m = flatten_metrics(clear, rob, parity, {"macro_f1": 0.85}, 3.0, 5.5)
    assert m["degradation_drop"] == pytest.approx(0.3) and m["quant_macro_f1_drop"] == pytest.approx(0.05)
    assert m["parity_max_tolerance_excess"] == -0.01
    assert flatten_metrics() == {}

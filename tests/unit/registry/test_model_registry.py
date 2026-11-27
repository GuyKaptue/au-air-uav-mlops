import json

import pytest

from uav_mlops.registry.model_registry import ModelRegistry, PromotionRejected, RegistryError

PASS = {"passed": True, "failures": [], "n_failed": 0, "threshold_status": "PROPOSED_NOT_VALIDATED"}
FAIL = {
    "passed": False,
    "failures": ["clear_macro_f1=0.1 violates >= 0.7"],
    "n_failed": 1,
    "threshold_status": "PROPOSED_NOT_VALIDATED",
}


@pytest.fixture()
def reg_and_model(tmp_path):
    model = tmp_path / "m.onnx"
    model.write_bytes(b"weights")
    reg = ModelRegistry(tmp_path / "reg")
    v = reg.register("uav", {"fp32": model}, {"f1": 0.9}, {"dataset": "abc"})
    return reg, model, v


def test_register_creates_candidate_with_hashes_and_history(reg_and_model):
    reg, model, v = reg_and_model
    e = reg.get("uav", v)
    assert v == 1 and e["stage"] == "candidate" and len(e["artifacts"]["fp32"]["sha256"]) == 64
    assert e["history"][0]["event"] == "registered" and e["lineage"] == {"dataset": "abc"}
    assert reg.register("uav", {"fp32": model}, {}, {}) == 2


def test_passing_gate_promotes_and_records_decision(reg_and_model):
    reg, _, v = reg_and_model
    e = reg.promote("uav", v, PASS)
    assert e["stage"] == "production" and reg.latest("uav", "production")["version"] == v
    assert e["history"][-1]["event"] == "promotion_decision" and e["history"][-1]["reasons"] == []


def test_failed_gate_genuinely_prevents_promotion(reg_and_model):
    reg, _, v = reg_and_model
    with pytest.raises(PromotionRejected, match="clear_macro_f1"):
        reg.promote("uav", v, FAIL)
    assert reg.latest("uav", "production") is None
    e = reg.get("uav", v)
    assert e["stage"] == "rejected" and e["history"][-1]["reasons"] == FAIL["failures"]


def test_tampered_artifact_blocks_even_a_passing_report(reg_and_model):
    reg, model, v = reg_and_model
    model.write_bytes(b"different weights")
    with pytest.raises(PromotionRejected, match="changed since registration"):
        reg.promote("uav", v, PASS)
    assert reg.latest("uav", "production") is None


def test_deleted_artifact_blocks(reg_and_model):
    reg, model, v = reg_and_model
    model.unlink()
    with pytest.raises(PromotionRejected, match="missing"):
        reg.promote("uav", v, PASS)


def test_report_without_passed_flag_is_treated_as_failure(reg_and_model):
    reg, _, v = reg_and_model
    with pytest.raises(PromotionRejected):
        reg.promote("uav", v, {})


def test_errors(tmp_path, reg_and_model):
    reg, _, _ = reg_and_model
    with pytest.raises(RegistryError, match="not found"):
        reg.get("uav", 9)
    with pytest.raises(RegistryError, match="not found"):
        reg.promote("nope", 1, PASS)
    with pytest.raises(RegistryError, match="at least one"):
        reg.register("x", {}, {}, {})
    with pytest.raises(RegistryError, match="artifact"):
        reg.register("x", {"a": tmp_path / "missing"}, {}, {})
    reg.path.write_text("{oops")
    with pytest.raises(RegistryError, match="not valid JSON"):
        reg.list_versions("uav")
    reg.path.write_text(json.dumps({"schema": "other"}))
    with pytest.raises(RegistryError, match="schema"):
        reg.list_versions("uav")


def test_registry_persists_across_instances(reg_and_model):
    reg, _, v = reg_and_model
    reg.promote("uav", v, PASS)
    assert ModelRegistry(reg.dir).latest("uav", "production")["version"] == v

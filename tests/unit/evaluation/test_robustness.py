import pytest

from uav_mlops.data.processed import load_split
from uav_mlops.evaluation.evaluator import evaluate_session
from uav_mlops.evaluation.robustness import RobustnessError, evaluate_conditions
from uav_mlops.export.parity import make_session
from uav_mlops.utils.config import load_named


@pytest.fixture(scope="module")
def conds():
    return load_named("evaluation")["evaluation"]["conditions"]


def test_all_configured_conditions_evaluated_with_deltas(onnx_fp32, prepared_dir, conds):
    val = load_split(prepared_dir, "test")
    rep = evaluate_conditions(make_session(onnx_fp32["path"]), val.images, val.labels, val.class_names, conds, 7)
    assert set(rep["conditions"]) == set(conds) and rep["n_samples"] == len(val)
    clear = rep["conditions"]["clear"]
    assert clear["macro_f1_drop_vs_clear"] == 0 and clear["accuracy_drop_vs_clear"] == 0
    for name, row in rep["conditions"].items():
        assert row["macro_f1_drop_vs_clear"] == pytest.approx(clear["macro_f1"] - row["macro_f1"])
        assert row["params"] == conds[name]
    worst = rep["worst_condition"]
    assert worst != "clear" and rep["worst_macro_f1"] == min(
        r["macro_f1"] for k, r in rep["conditions"].items() if k != "clear"
    )
    assert "not a physical UAV simulation" in rep["scope_note"]


def test_clear_condition_equals_plain_evaluation(onnx_fp32, prepared_dir, conds):
    d = load_split(prepared_dir, "test")
    sess = make_session(onnx_fp32["path"])
    rep = evaluate_conditions(sess, d.images, d.labels, d.class_names, {"clear": {}}, 0)
    plain = evaluate_session(sess, d.images, d.labels, d.class_names)
    assert rep["conditions"]["clear"]["macro_f1"] == plain["macro_f1"]
    assert rep["worst_condition"] is None


def test_evaluation_is_reproducible_for_same_seed(onnx_fp32, prepared_dir, conds):
    d = load_split(prepared_dir, "val")
    sess = make_session(onnx_fp32["path"])
    a = evaluate_conditions(sess, d.images, d.labels, d.class_names, conds, 11)
    b = evaluate_conditions(sess, d.images, d.labels, d.class_names, conds, 11)
    assert a == b


def test_extreme_degradation_actually_hurts_a_trained_model(onnx_fp32, prepared_dir):
    d = load_split(prepared_dir, "test")
    rep = evaluate_conditions(
        make_session(onnx_fp32["path"]),
        d.images,
        d.labels,
        d.class_names,
        {"clear": {}, "sensor_noise": {"sigma": 120.0}},
        0,
    )
    assert rep["conditions"]["sensor_noise"]["macro_f1"] < rep["conditions"]["clear"]["macro_f1"]


def test_requires_clear_baseline(onnx_fp32, prepared_dir):
    d = load_split(prepared_dir, "val")
    with pytest.raises(RobustnessError, match="clear"):
        evaluate_conditions(
            make_session(onnx_fp32["path"]), d.images, d.labels, d.class_names, {"low_light": {"gain": 0.5}}, 0
        )

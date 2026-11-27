"""End-to-end CLI run on SYNTHETIC data (NOT AU-AIR). Validates machinery only; says nothing about AU-AIR."""

import json

import pytest

from uav_mlops.cli import main
from uav_mlops.testing.synthetic_auair import make_synthetic_auair
from uav_mlops.utils.config import load_named

pytestmark = pytest.mark.integration

FAST = [
    "dataset.crop.size=32",
    "dataset.crop.min_box_side_px=6",
    # The synthetic generator writes 3 instances per class per group, so the production split floor (20, set for the
    # real enriched subset) is unsatisfiable here. This exercises CLI plumbing, not the split policy.
    "dataset.split.min_samples_per_class_per_split=1",
    # The synthetic generator separates classes by COLOUR, so photometric augmentation attacks its only discriminative
    # feature and the toy collapses in eval mode. Augmentation behaviour itself is covered by
    # tests/unit/data/test_dataset.py; this suite exists to prove the CLI pipeline plumbing end to end.
    "train.augment=false",
    "model.input_size=32",
    "train.epochs=15",
    "train.batch_size=16",
    "train.device=cpu",
    "benchmark.warmup_iterations=2",
    "benchmark.measure_iterations=10",
    "benchmark.repeats=1",
    "benchmark.memory_runs=2",
    "benchmark.batch_sizes=[1]",
]


def _args(out, processed, extra=()):
    a = ["--out-root", str(out), "--processed-dir", str(processed), "--log-level", "WARNING"]
    for s in [*FAST, *extra]:
        a += ["--set", s]
    return a


@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    classes = load_named("dataset")["dataset"]["classes"]
    return make_synthetic_auair(tmp_path_factory.mktemp("raw"), classes, seed=11)


# The synthetic classifier separates classes by colour, so the robustness gates correctly FAIL at their default
# thresholds. The passing run relaxes only those two thresholds, explicitly, to prove the success path.
RELAXED = ["gates.min_worst_condition_macro_f1.threshold=0.0", "gates.max_degradation_drop.threshold=1.0"]


def test_full_pipeline_passes_and_writes_reports(tmp_path, synth):
    out, processed = tmp_path / "out", tmp_path / "processed"
    a = _args(out, processed, RELAXED)
    assert (
        main(
            ["dataset", "prepare", *a, "--annotations", str(synth.annotations_file), "--images", str(synth.images_dir)]
        )
        == 0
    )
    assert main(["dataset", "verify", *a]) == 0
    rc = main(["pipeline", "run", *a])
    assert rc == 0
    for f in ("onnx/model_fp32.onnx", "onnx/model_int8_static.onnx", "onnx/model_int8_dynamic.onnx"):
        assert (out / "outputs" / f).is_file(), f
    assert main(["reports", *a]) == 0
    reports = out / "outputs" / "reports"
    assert len(list(reports.glob("*.md"))) >= 8
    text = "\n".join(p.read_text() for p in reports.glob("*.md"))
    assert "SYNTHETIC" in text
    gates = json.loads((out / "outputs" / "metrics" / "gate_report.json").read_text())
    assert gates["passed"] is True
    reg = json.loads((out / "outputs" / "registry" / "registry.json").read_text())
    assert reg["models"]["uav-perception"][0]["stage"] == "production"


def test_default_gates_fail_on_synthetic_robustness_and_block_promotion(tmp_path, synth):
    out, processed = tmp_path / "out", tmp_path / "processed"
    a = _args(out, processed)
    assert (
        main(
            ["dataset", "prepare", *a, "--annotations", str(synth.annotations_file), "--images", str(synth.images_dir)]
        )
        == 0
    )
    assert main(["pipeline", "run", *a]) == 1
    gates = json.loads((out / "outputs" / "metrics" / "gate_report.json").read_text())
    failed = {r["name"] for r in gates["results"] if not r["passed"]}
    assert failed == {"min_worst_condition_macro_f1", "max_degradation_drop"}
    reg = json.loads((out / "outputs" / "registry" / "registry.json").read_text())
    assert all(v["stage"] != "production" for v in reg["models"]["uav-perception"])


def test_threshold_override_failing_gate_returns_1(tmp_path, synth):
    out, processed = tmp_path / "out", tmp_path / "processed"
    a = _args(out, processed, [*RELAXED, "gates.min_clear_macro_f1.threshold=1.01"])
    assert (
        main(
            ["dataset", "prepare", *a, "--annotations", str(synth.annotations_file), "--images", str(synth.images_dir)]
        )
        == 0
    )
    assert main(["pipeline", "run", *a]) == 1
    reg = json.loads((out / "outputs" / "registry" / "registry.json").read_text())
    assert all(v["stage"] != "production" for v in reg["models"]["uav-perception"])


def test_missing_dataset_is_a_clean_error(tmp_path):
    rc = main(["train", "--out-root", str(tmp_path), "--processed-dir", str(tmp_path / "nope"), "--log-level", "ERROR"])
    assert rc == 2

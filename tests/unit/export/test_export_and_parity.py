import numpy as np
import onnx
import pytest
import torch
from onnx import numpy_helper

from uav_mlops.data.preprocess import to_model_input
from uav_mlops.data.processed import load_split
from uav_mlops.export.export_onnx import ExportError, export_to_onnx, load_model_from_checkpoint, validate_onnx
from uav_mlops.export.parity import (
    ParityError,
    check_parity,
    compare_logits,
    make_session,
    ort_logits,
    parity_inputs,
    torch_logits,
)


def test_export_record_and_graph_contract(onnx_fp32, model_cfg):
    rec = onnx_fp32["record"]
    assert rec["input"] == {"name": "images", "shape": ["batch", 3, 32, 32]}
    assert rec["output"]["name"] == "logits" and rec["output"]["shape"][1] == 8
    assert rec["opset_in_model"] == 18 and rec["exporter"] == "dynamo" and len(rec["sha256"]) == 64
    assert onnx_fp32["path"].stat().st_size == rec["bytes"]  # single file, weights embedded
    assert not list(onnx_fp32["path"].parent.glob("*.data"))


@pytest.mark.parametrize("batch", [1, 3, 17])
def test_dynamic_batch_matches_pytorch(onnx_fp32, batch):
    x = np.random.default_rng(batch).random((batch, 3, 32, 32), dtype=np.float32)
    ref = torch_logits(onnx_fp32["model"], x)
    out = ort_logits(make_session(onnx_fp32["path"]), x)
    assert out.shape == (batch, 8)
    np.testing.assert_allclose(out, ref, atol=1e-4, rtol=1e-3)


def test_parity_on_real_synthetic_crops_passes(onnx_fp32, prepared_dir):
    real = to_model_input(np.array(load_split(prepared_dir, "val").images[:16]))
    inputs = parity_inputs(real, 8, 32)
    rep = check_parity(onnx_fp32["model"], onnx_fp32["path"], inputs, atol=1e-4, rtol=1e-3, min_agreement=1.0)
    assert rep["passed"] and set(rep["per_input_set"]) >= {"random", "zeros", "ones", "real", "batch_size_1"}
    assert rep["min_prediction_agreement"] == 1.0 and rep["max_abs_error"] < 1e-2


def test_parity_failure_is_raised_when_onnx_weights_are_corrupted(onnx_fp32, tmp_path):
    model = onnx.load(str(onnx_fp32["path"]))
    big = max(model.graph.initializer, key=lambda t: t.raw_data.__len__() if t.raw_data else 0)
    arr = numpy_helper.to_array(big).copy()
    arr += 0.5  # deliberate corruption
    big.CopyFrom(numpy_helper.from_array(arr, big.name))
    bad = tmp_path / "bad.onnx"
    onnx.save(model, str(bad))
    inputs = parity_inputs(None, 8, 32)
    with pytest.raises(ParityError, match="exceeds"):
        check_parity(onnx_fp32["model"], bad, inputs, atol=1e-4, rtol=1e-3, min_agreement=1.0)


def test_compare_logits_metrics_and_shape_mismatch():
    ref = np.array([[1.0, 2.0], [3.0, 1.0]])
    test = ref + np.array([[0.0, 0.1], [0.0, 0.0]])
    r = compare_logits(ref, test, atol=1e-4, rtol=1e-3)
    assert r["max_tolerance_excess"] == pytest.approx(0.1 - (1e-4 + 2e-3))
    assert r["max_abs_error"] == pytest.approx(0.1) and r["mean_abs_error"] == pytest.approx(0.025)
    assert r["max_rel_error"] == pytest.approx(0.05) and r["prediction_agreement"] == 1.0
    flipped = compare_logits(ref, np.array([[2.0, 1.0], [3.0, 1.0]]))
    assert flipped["prediction_agreement"] == 0.5
    with pytest.raises(ParityError, match="shape"):
        compare_logits(ref, ref[:1])


def test_validate_onnx_rejects_contract_violations(onnx_fp32):
    p = onnx_fp32["path"]
    with pytest.raises(ExportError, match="I/O names"):
        validate_onnx(p, "input", "logits", 32, True)
    with pytest.raises(ExportError, match="does not match"):
        validate_onnx(p, "images", "logits", 64, True)
    with pytest.raises(ExportError, match="dynamic_batch"):
        validate_onnx(p, "images", "logits", 32, False)
    with pytest.raises(ExportError, match="not found"):
        validate_onnx(p.with_name("nope.onnx"), "images", "logits", 32, True)


def test_checker_rejects_garbage_file(tmp_path):
    f = tmp_path / "g.onnx"
    f.write_bytes(b"not onnx")
    with pytest.raises(ExportError, match="checker"):
        validate_onnx(f, "images", "logits", 32, True)


def test_static_batch_export_has_fixed_batch(trained_ckpt, tmp_path, model_cfg):
    model, _ = load_model_from_checkpoint(trained_ckpt["path"])
    rec = export_to_onnx(model, tmp_path / "s.onnx", 32, dynamic_batch=False)
    assert rec["input"]["shape"][0] == 2


def test_legacy_exporter_is_explicit_and_also_matches(trained_ckpt, tmp_path):
    model, _ = load_model_from_checkpoint(trained_ckpt["path"])
    rec = export_to_onnx(model, tmp_path / "l.onnx", 32, opset=17, exporter="legacy")
    assert rec["exporter"] == "legacy"
    x = np.random.default_rng(0).random((4, 3, 32, 32), dtype=np.float32)
    np.testing.assert_allclose(
        ort_logits(make_session(tmp_path / "l.onnx"), x), torch_logits(model, x), atol=1e-4, rtol=1e-3
    )


def test_invalid_exporter_name(trained_ckpt, tmp_path):
    model, _ = load_model_from_checkpoint(trained_ckpt["path"])
    with pytest.raises(ExportError, match="exporter"):
        export_to_onnx(model, tmp_path / "x.onnx", 32, exporter="magic")


def test_export_forces_eval_mode(trained_ckpt, tmp_path):
    model, _ = load_model_from_checkpoint(trained_ckpt["path"])
    model.train()  # caller mistake must not leak dropout/BN-train behaviour into the artifact
    export_to_onnx(model, tmp_path / "e.onnx", 32)
    x = np.random.default_rng(2).random((4, 3, 32, 32), dtype=np.float32)
    np.testing.assert_allclose(
        ort_logits(make_session(tmp_path / "e.onnx"), x), torch_logits(model.eval(), x), atol=1e-4, rtol=1e-3
    )


def test_checkpoint_loader_verifies_checksum(trained_ckpt, tmp_path):
    import shutil

    bad = tmp_path / "best.pt"
    shutil.copy(trained_ckpt["path"], bad)
    shutil.copy(str(trained_ckpt["path"]) + ".sha256", str(bad) + ".sha256")
    with bad.open("ab") as fh:
        fh.write(b"0")
    with pytest.raises(Exception, match="Checksum mismatch"):
        load_model_from_checkpoint(bad)
    assert isinstance(torch.zeros(1), torch.Tensor)


def test_unavailable_provider_rejected(onnx_fp32):
    with pytest.raises(ParityError, match="unavailable"):
        make_session(onnx_fp32["path"], provider="CUDAExecutionProvider")


def test_tolerance_is_scale_aware():
    big = np.array([[100.0, -50.0]])
    ok = compare_logits(big, big + 0.05)  # 5e-4 relative: within rtol 1e-3
    bad = compare_logits(big, big + 0.5)  # 5e-3 relative: outside
    small = compare_logits(np.array([[0.001, 0.0]]), np.array([[0.001, 0.01]]))  # near zero: atol governs
    assert ok["max_tolerance_excess"] <= 0 < bad["max_tolerance_excess"] and small["max_tolerance_excess"] > 0

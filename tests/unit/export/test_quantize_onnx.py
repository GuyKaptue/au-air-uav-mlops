import numpy as np
import pytest

from uav_mlops.data.processed import load_split
from uav_mlops.evaluation.evaluator import evaluate_session
from uav_mlops.export.parity import make_session
from uav_mlops.export.quantize_onnx import (
    ArrayCalibrationReader,
    QuantizationError,
    op_histogram,
    quantize_dynamic_uint8,
    quantize_static_qdq,
)


@pytest.fixture(scope="module")
def static_int8(tmp_path_factory, onnx_fp32, prepared_dir):
    out = tmp_path_factory.mktemp("q") / "int8.onnx"
    calib = np.array(load_split(prepared_dir, "train").images[:48])
    return quantize_static_qdq(onnx_fp32["path"], out, calib, "train"), out


def test_static_qdq_structure_and_size(static_int8, onnx_fp32):
    rep, out = static_int8
    assert out.is_file() and rep["method"] == "static_qdq"
    ops = rep["quantization_ops_present"]
    assert ops.get("QuantizeLinear", 0) > 0 and ops.get("DequantizeLinear", 0) > 0
    assert rep["int8_bytes"] < rep["fp32_bytes"] and rep["compression_ratio"] > 1.5
    assert rep["calibration"] == {"split": "train", "n_samples": 48, "method": "MinMax"}
    assert op_histogram(out) == rep["op_histogram"]


def test_quantized_model_loads_and_outputs_valid_logits(static_int8, onnx_fp32, prepared_dir):
    _, out = static_int8
    val = load_split(prepared_dir, "val")
    fp = evaluate_session(make_session(onnx_fp32["path"]), val.images, val.labels, val.class_names)
    q = evaluate_session(make_session(out), val.images, val.labels, val.class_names)
    assert q["n_samples"] == fp["n_samples"]
    assert q["accuracy"] > 1 / 8  # above chance; the actual FP32-vs-INT8 delta is measured, not assumed
    assert np.isfinite(q["macro_f1"])


def test_calibration_on_val_or_test_is_refused(onnx_fp32, prepared_dir, tmp_path):
    calib = np.array(load_split(prepared_dir, "test").images[:8])
    for split in ("test", "val"):
        with pytest.raises(QuantizationError, match="train split"):
            quantize_static_qdq(onnx_fp32["path"], tmp_path / "x.onnx", calib, split)
    assert not (tmp_path / "x.onnx").exists()


def test_empty_calibration_and_bad_options(onnx_fp32, tmp_path):
    with pytest.raises(QuantizationError, match="No calibration"):
        quantize_static_qdq(onnx_fp32["path"], tmp_path / "x.onnx", np.zeros((0, 32, 32, 3), np.uint8), "train")
    with pytest.raises(QuantizationError, match="weight_type"):
        quantize_static_qdq(
            onnx_fp32["path"], tmp_path / "x.onnx", np.zeros((1, 32, 32, 3), np.uint8), "train", weight_type="Int3"
        )


def test_dynamic_quantization_reports_actual_ops(onnx_fp32, tmp_path):
    """Observed with onnxruntime 1.29: dynamic quantization converts Conv -> ConvInteger and Gemm -> MatMulInteger
    (an earlier assumption that convs stay FP32 was wrong). The report must reflect the real graph either way."""
    rep = quantize_dynamic_uint8(onnx_fp32["path"], tmp_path / "d.onnx")
    ops = rep["op_histogram"]
    assert rep["method"] == "dynamic" and rep["conv_still_fp32"] == ("Conv" in ops)
    assert ops.get("ConvInteger", 0) > 0 and ops.get("DynamicQuantizeLinear", 0) > 0
    assert make_session(tmp_path / "d.onnx").run(None, {"images": np.zeros((1, 3, 32, 32), np.float32)})[0].shape == (
        1,
        8,
    )


def test_calibration_reader_batches_and_rewind():
    imgs = np.random.default_rng(0).integers(0, 255, (20, 32, 32, 3), dtype=np.uint8)
    r = ArrayCalibrationReader("images", imgs, batch_size=8)
    sizes = []
    while (b := r.get_next()) is not None:
        sizes.append(b["images"].shape[0])
        assert b["images"].dtype == np.float32 and b["images"].min() >= 0 and b["images"].max() <= 1
    assert sizes == [8, 8, 4]
    r.rewind()
    assert r.get_next() is not None


def test_missing_model_file_fails_clearly(tmp_path):
    with pytest.raises(QuantizationError):
        quantize_dynamic_uint8(tmp_path / "nope.onnx", tmp_path / "o.onnx")

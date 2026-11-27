"""ONNX Runtime INT8 quantization (static QDQ calibrated on the TRAIN split, and dynamic for comparison).

Affine scheme: x ~= scale * (q - zero_point). Static quantization fixes activation scales/zero-points from calibration
data; dynamic computes activation parameters at run time. Which operators get quantized depends on the ORT version
(observed with 1.29: Conv -> ConvInteger, Gemm -> MatMulInteger), so every report lists the resulting op histogram
instead of assuming it. INT8 speed is never assumed either; see the benchmark module.
"""

from __future__ import annotations

import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_dynamic,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process

from uav_mlops.data.checksum import sha256_file
from uav_mlops.data.preprocess import to_model_input
from uav_mlops.utils.logging import get_logger

log = get_logger("export.quantize_onnx")

_QTYPES = {"QInt8": QuantType.QInt8, "QUInt8": QuantType.QUInt8}
_CAL = {
    "MinMax": CalibrationMethod.MinMax,
    "Entropy": CalibrationMethod.Entropy,
    "Percentile": CalibrationMethod.Percentile,
}
QUANT_OPS = {
    "QuantizeLinear",
    "DequantizeLinear",
    "QLinearConv",
    "QLinearMatMul",
    "MatMulInteger",
    "ConvInteger",
    "DynamicQuantizeLinear",
    "QGemm",
    "QLinearAdd",
    "QLinearGlobalAveragePool",
}


class QuantizationError(RuntimeError):
    """Quantization refused or failed."""


class ArrayCalibrationReader(CalibrationDataReader):
    """Feeds calibration samples (uint8 HWC crops) one batch at a time in the model input format."""

    def __init__(self, input_name: str, images_uint8: np.ndarray, batch_size: int = 8) -> None:
        self.input_name = input_name
        self.batches = [
            to_model_input(np.array(images_uint8[i : i + batch_size])) for i in range(0, len(images_uint8), batch_size)
        ]
        self._it = iter(self.batches)

    def get_next(self) -> dict[str, np.ndarray] | None:
        batch = next(self._it, None)
        return None if batch is None else {self.input_name: batch}

    def rewind(self) -> None:
        self._it = iter(self.batches)


def op_histogram(path: str | Path) -> dict[str, int]:
    return dict(sorted(Counter(n.op_type for n in onnx.load(str(path)).graph.node).items()))


def _summary(fp32: Path, int8: Path, method: str, extra: dict[str, Any]) -> dict[str, Any]:
    ops = op_histogram(int8)
    quant_ops = {k: v for k, v in ops.items() if k in QUANT_OPS}
    fp = fp32.stat().st_size
    q = int8.stat().st_size
    return {
        "method": method,
        "fp32_path": str(fp32),
        "int8_path": str(int8),
        "int8_sha256": sha256_file(int8),
        "fp32_bytes": fp,
        "int8_bytes": q,
        "compression_ratio": fp / q,
        "op_histogram": ops,
        "quantization_ops_present": quant_ops,
        "conv_still_fp32": "Conv" in ops,
        **extra,
    }


def _preprocess(fp32: Path, tmp: Path) -> Path:
    """Run ORT's quantization pre-processing (shape inference + optimisation). Failure is logged, not hidden."""
    pre = tmp / "pre.onnx"
    try:
        quant_pre_process(str(fp32), str(pre))
        return pre
    except Exception as exc:
        log.warning("quant_pre_process failed (%s); quantizing the unprocessed graph", exc)
        return fp32


def quantize_static_qdq(
    fp32_path: str | Path,
    int8_path: str | Path,
    calibration_images: np.ndarray,
    calibration_split: str,
    input_name: str = "images",
    per_channel: bool = True,
    weight_type: str = "QInt8",
    activation_type: str = "QUInt8",
    calibrate_method: str = "MinMax",
) -> dict[str, Any]:
    """Static QDQ quantization. ``calibration_split`` must be 'train': using val/test would leak evaluation data."""
    if calibration_split != "train":
        raise QuantizationError(f"Calibration must use the train split, refusing {calibration_split!r}")
    if len(calibration_images) < 1:
        raise QuantizationError("No calibration samples")
    for label, table, key in (
        ("weight_type", _QTYPES, weight_type),
        ("activation_type", _QTYPES, activation_type),
        ("calibrate_method", _CAL, calibrate_method),
    ):
        if key not in table:
            raise QuantizationError(f"Unknown {label} {key!r}; choose from {sorted(table)}")
    fp32, int8 = Path(fp32_path), Path(int8_path)
    int8.parent.mkdir(parents=True, exist_ok=True)
    reader = ArrayCalibrationReader(input_name, calibration_images)
    with tempfile.TemporaryDirectory() as tmp:
        source = _preprocess(fp32, Path(tmp))
        try:
            quantize_static(
                str(source),
                str(int8),
                reader,
                quant_format=QuantFormat.QDQ,
                per_channel=per_channel,
                weight_type=_QTYPES[weight_type],
                activation_type=_QTYPES[activation_type],
                calibrate_method=_CAL[calibrate_method],
            )
        except Exception as exc:
            raise QuantizationError(f"Static quantization failed: {exc}") from exc
    return _summary(
        fp32,
        int8,
        "static_qdq",
        {
            "calibration": {
                "split": calibration_split,
                "n_samples": len(calibration_images),
                "method": calibrate_method,
            },
            "per_channel": per_channel,
            "weight_type": weight_type,
            "activation_type": activation_type,
            "pre_processed": source != fp32,
        },
    )


def quantize_dynamic_uint8(fp32_path: str | Path, int8_path: str | Path) -> dict[str, Any]:
    fp32, int8 = Path(fp32_path), Path(int8_path)
    int8.parent.mkdir(parents=True, exist_ok=True)
    if not fp32.is_file():
        raise QuantizationError(f"Model not found: {fp32}")
    with tempfile.TemporaryDirectory() as tmp:
        source = _preprocess(fp32, Path(tmp))
        try:
            quantize_dynamic(str(source), str(int8), weight_type=QuantType.QUInt8)
        except Exception as exc:
            raise QuantizationError(f"Dynamic quantization failed: {exc}") from exc
    return _summary(fp32, int8, "dynamic", {"weight_type": "QUInt8", "pre_processed": source != fp32})

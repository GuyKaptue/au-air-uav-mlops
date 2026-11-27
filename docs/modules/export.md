# Module: `export`

PyTorch to ONNX export (dynamo exporter, dynamic batch), ONNX validation, parity checks against PyTorch, and INT8 quantization.

## Public API

- `export_to_onnx`
- `load_model_from_checkpoint`
- `validate_onnx`
- `check_parity`
- `compare_logits`
- `ort_logits`
- `torch_logits`
- `quantize_static_qdq`
- `quantize_dynamic_uint8`
- `op_histogram`
- `ArrayCalibrationReader`

## Behaviour and failure modes

Parity passes when |diff| <= atol + rtol*|ref| (config `export`). A corrupted ONNX file fails parity (tested). Static
QDQ calibration uses the train split only; val/test are refused. Dynamic quantization runs `quant_pre_process` first
and produces ConvInteger/MatMulInteger on the tested ORT version.

## Tests

`tests/unit/export` (run `python -m pytest tests/unit/export -q`). `tests/unit/docs/test_module_docs.py` checks that every symbol listed above exists.

## Limits

INT8 speed-up is measured, not assumed; it depends on host CPU support. Tolerances are config values, not proofs of
equivalence.

# Technology Research Notes

What was established, how, and what it means for this repository. Local findings were obtained by executing code
in the build environment (Python 3.13, 2 CPU cores, 8 GB RAM, torch 2.15.0, onnx 1.23.2, onnxruntime 1.29.0,
mlflow 3.18.0).

## PyTorch -> ONNX

- **Observed:** `torch.onnx.export` in torch 2.15.0 has `dynamo=True` as default, takes `dynamic_shapes`, still
  accepts legacy `dynamic_axes`, and has `external_data=True` by default.
- **Implication:** the blueprint snippet (`opset_version=17`, `dynamic_axes`) targets the legacy TorchScript exporter.
  This project uses the dynamo exporter with `dynamic_shapes` (batch dimension) and sets `external_data=False`
  so a small model stays a single file. A legacy fallback is available behind an explicit config flag, never
  silently.
- **To validate by execution:** that MobileNetV3-Small exports and matches ORT within tolerance (`tests/export`).

## ONNX Runtime quantization (official docs, verified)

- Static quantization is recommended for CNNs; dynamic for RNNs/transformers.
- QDQ format with S8S8 is the documented first choice; S8S8 with QOperator is slow on x86-64.
- On AVX2/AVX512 machines without VNNI, U8S8 can saturate; `reduce_range` or U8U8 mitigates.
- Gains are expected mainly on hardware with VNNI / Arm dot-product; on older hardware quantize/dequantize overhead can
  outweigh benefits.
- **Implication:** the pipeline implements static QDQ (calibrated on the train split only) **and** dynamic
  quantization as a comparison, and measures latency; it does not assume INT8 is faster. The host CPU flags
  (avx2/avx512/vnni) are recorded with every benchmark.

## MLflow

- Local tracking against SQLite via `MLFLOW_TRACKING_URI=sqlite:///...` (docs verified). The UI needs
  `mlflow server --backend-store-uri ...`.
- Model registry backend requirements were **not** stated by the fetched page; tested empirically.
  The repository's own lifecycle registry (`registry/model_registry.py`) is a **local JSON store with checksums**, not
  a centralized registry, and is documented as such.

## Kubernetes probes (partially verified)

- Readiness gates traffic without restart; liveness restarts the container; startup protects slow starts.
- **Implication:** `/healthz` (liveness) never depends on model state; `/readyz` returns 200 only after the ONNX session is
  loaded; a startup probe covers model load.

## GitLab CI (partially verified)

- Stages run sequentially; a failed job blocks later stages; artifacts/reports/cache keywords as documented.
- **Implication:** only documented keywords are used. Real pipeline execution on GitLab is **NOT VALIDATED**; local
  checks are YAML parsing and structure tests.

## Docker

- Multi-stage builds: named stages, `COPY --from`. Docker CLI is installed in the build environment; whether a
  daemon is reachable is recorded in `IMPLEMENTATION_PROGRESS.md` after it is tested.

## Environment constraints discovered

- The shell can reach PyPI but not the PyTorch wheel index; CPU-only torch was not available, the default (CUDA-bundled)
  torch wheel was installed. Docker images in this repo therefore install torch only in the builder/training
  context; the inference image needs **only onnxruntime**, which is what a UAV-side runtime would carry.
- The official AU-AIR repository and data are not reachable from the build environment.
- No Kubernetes tooling (`kind`, `kubectl`) was found on PATH.

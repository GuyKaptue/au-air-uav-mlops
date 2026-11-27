# Module documentation

| Module | Purpose |
|---|---|
| [`utils`](utils.md) | Configuration loading with CLI overrides, repository-root resolution, logging, seeding and environment capture. |
| [`data`](data.md) | AU-AIR acquisition helpers, annotation parsing, crop generation, video-grouped splitting, checksum manifests and dataset loading. |
| [`models`](models.md) | Backbones (MobileNetV3-Small, ResNet18) wrapped in a `Classifier` that embeds mean/std normalisation, so the input contract is float32 NCHW in [0,1]. |
| [`training`](training.md) | Training loop (AdamW, cosine schedule, early stopping on validation macro-F1), metrics, checkpoints and the `run_training` entry point. |
| [`tracking`](tracking.md) | Experiment tracking behind a `Tracker` interface: `NullTracker` and a local MLflow (SQLite) implementation. |
| [`export`](export.md) | PyTorch to ONNX export (dynamo exporter, dynamic batch), ONNX validation, parity checks against PyTorch, and INT8 quantization. |
| [`benchmarking`](benchmarking.md) | Latency (warm-up, p50/p95/p99, fixed threads, repeats) and fresh-subprocess RSS memory measurement. |
| [`evaluation`](evaluation.md) | ONNX-based evaluation, deterministic perturbation conditions, robustness evaluation and promotion gates. |
| [`registry`](registry.md) | Local JSON model registry with checksum-verified candidate to production promotion. |
| [`serving`](serving.md) | FastAPI inference service (`/healthz`, `/readyz`, `/predict`, `/info`) over ONNX Runtime. It imports no PyTorch. |
| [`testing`](testing.md) | Deterministic SYNTHETIC AU-AIR-format fixtures for tests and labelled pipeline validation. |
| [`pipeline`](pipeline.md) | Stage orchestration: audit, prepare, train, export+parity, quantize, benchmark, evaluate, gates, and `run_all`. |
| [`cli`](cli.md) | Command-line entry point (`uav-mlops` / `python -m uav_mlops.cli`). |
| [`reporting`](reporting.md) | Generates eight Markdown reports and figures from stored JSON artifacts. |

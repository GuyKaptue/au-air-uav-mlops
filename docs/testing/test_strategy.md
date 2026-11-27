# Test strategy

| Layer | Location | What it proves |
|---|---|---|
| Unit | `tests/unit/<module>` | each module's behaviour, including negative paths (tamper, missing metric, leakage) |
| Deployment | `tests/deployment` | static artifact checks; live uvicorn process serving a real ONNX file |
| Integration | `tests/integration` | CLI end-to-end on SYNTHETIC data: prepare, train, export, parity, quantize, benchmark, evaluate, robustness, gates, reports, promotion/blocking |
| Docs | `tests/unit/docs` | module READMEs name symbols that exist |

Rules: tests must be able to fail (negative tests exist for parity, calibration leakage, gates, checksums);
SYNTHETIC data is used only where labelled; real-data tests carry `requires_real_data` and are skipped, not passed,
when files are absent. Commands: `make test` (all), `make lint`.

Not covered: real AU-AIR behaviour, Docker build, Kubernetes, GitLab runner execution, target-hardware performance.

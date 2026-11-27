# Module: `serving`

FastAPI inference service (`/healthz`, `/readyz`, `/predict`, `/info`) over ONNX Runtime. It imports no PyTorch.

## Public API

- `create_app`
- `app_from_env`
- `OnnxClassifier`
- `write_model_meta`
- `PredictionResponse`
- `HealthResponse`
- `InfoResponse`
- `ModelLoadError`
- `InvalidImageError`

## Behaviour and failure modes

The model SHA-256 is verified against the `.meta.json` sidecar at load; mismatch raises `ModelLoadError` and the
service is not ready. Invalid images return a 4xx, not a 500. Model path comes from `UAV_MODEL_PATH`.

## Tests

`tests/unit/serving and tests/deployment` (run `python -m pytest tests/unit/serving -q`). `tests/unit/docs/test_module_docs.py` checks that every symbol listed above exists.

## Limits

Live-process test runs locally; the Docker image build and Kubernetes deployment are NOT VALIDATED in the authoring
environment.

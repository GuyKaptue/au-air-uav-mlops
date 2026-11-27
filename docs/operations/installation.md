# Installation

Tested here with Python 3.13, torch 2.15.0, onnx 1.23.2, onnxruntime 1.29.0, mlflow 3.18.0 (2 CPU cores, Linux).
Other versions are untested.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[train,dev]"     # training, export, tests, lint
pip install -e .                  # serving-only dependencies
```

Serving image dependencies are pinned in `deploy/requirements-serve.txt` and contain no PyTorch.
Verify the install: `make lint test-unit`.

Windows/macOS are untested. A GPU is not required or used (`train.device: cpu` in tests; set in `configs/train.yaml`).

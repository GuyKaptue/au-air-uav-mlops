# Deployment architecture

![deployment](diagrams/deployment.png)

- Multi-stage Docker build, non-root user (10001), `HEALTHCHECK`, dependencies from `deploy/requirements-serve.txt`
  (onnxruntime, FastAPI, numpy, pillow; no PyTorch).
- The model is mounted, not baked in: `UAV_MODEL_PATH` points to the ONNX file, and `<file>.meta.json` supplies the
  expected SHA-256. A mismatch keeps `/readyz` at 503.
- Kubernetes: Deployment with startup, readiness and liveness probes, plus a Service (`deploy/k8s`).

Validation status: the service runs and is tested as a local process. **Docker build: BLOCKED** (base image registry
unreachable through the build proxy). **Kubernetes: NOT VALIDATED** (no cluster/kind/kubectl). **GitLab CI: NOT
VALIDATED** (no runner; only local YAML parsing).

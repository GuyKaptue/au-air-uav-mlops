# Kubernetes deployment

```bash
docker build -f deploy/Dockerfile -t au-air-uav-mlops-inference:0.1.0 .   # needs deploy/model/model.onnx + meta
kind create cluster --name uav
kind load docker-image au-air-uav-mlops-inference:0.1.0 --name uav
kubectl apply -f deploy/k8s/
kubectl rollout status deploy/uav-inference
kubectl port-forward svc/uav-inference 8080:80 &
curl -s localhost:8080/readyz
curl -s -F file=@crop.png localhost:8080/predict
```

Validation status is recorded in `docs/IMPLEMENTATION_PROGRESS.md` (the build environment has no cluster).

"""Static validation of deployment artifacts. These do NOT prove a container builds or a cluster accepts them."""

import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
DOCKERFILE = (ROOT / "deploy" / "Dockerfile").read_text()


def _load_all(p):
    return [d for d in yaml.safe_load_all((ROOT / p).read_text()) if d]


def test_dockerfile_is_multistage_nonroot_with_healthcheck():
    assert len(re.findall(r"^FROM ", DOCKERFILE, flags=re.M)) == 2
    assert "AS builder" in DOCKERFILE and "AS runtime" in DOCKERFILE and "COPY --from=builder" in DOCKERFILE
    user = re.findall(r"^USER (\S+)", DOCKERFILE, flags=re.M)
    assert user and user[-1] not in ("root", "0")
    assert "HEALTHCHECK" in DOCKERFILE and "/healthz" in DOCKERFILE
    assert "--factory" in DOCKERFILE and "app_from_env" in DOCKERFILE


def test_serving_requirements_are_pinned_and_exclude_training_stack():
    lines = [x for x in (ROOT / "deploy/requirements-serve.txt").read_text().splitlines() if x and x[0] != "#"]
    assert lines and all("==" in x for x in lines)
    names = {x.split("==")[0].lower() for x in lines}
    assert {"onnxruntime", "fastapi", "uvicorn", "numpy", "pillow"} <= names
    assert not names & {"torch", "torchvision", "mlflow", "onnx", "scikit-learn"}


def test_k8s_deployment_probes_resources_security():
    dep = _load_all("deploy/k8s/deployment.yaml")[0]
    assert dep["kind"] == "Deployment" and dep["spec"]["replicas"] >= 1
    pod = dep["spec"]["template"]["spec"]
    c = pod["containers"][0]
    assert c["readinessProbe"]["httpGet"]["path"] == "/readyz"
    assert c["livenessProbe"]["httpGet"]["path"] == "/healthz"  # must not depend on the model
    assert c["startupProbe"]["httpGet"]["path"] == "/readyz"
    assert set(c["resources"]) == {"requests", "limits"}
    assert pod["securityContext"]["runAsNonRoot"] is True
    assert (
        c["securityContext"]["readOnlyRootFilesystem"] is True
        and c["securityContext"]["allowPrivilegeEscalation"] is False
    )
    assert {"name": "UAV_MODEL_PATH", "value": "/models/model.onnx"} in c["env"]
    assert dep["spec"]["selector"]["matchLabels"] == dep["spec"]["template"]["metadata"]["labels"]


def test_k8s_service_selects_deployment_and_targets_named_port():
    dep = _load_all("deploy/k8s/deployment.yaml")[0]
    svc = _load_all("deploy/k8s/service.yaml")[0]
    assert svc["spec"]["selector"] == dep["spec"]["template"]["metadata"]["labels"]
    port_names = {p["name"] for p in dep["spec"]["template"]["spec"]["containers"][0]["ports"]}
    assert svc["spec"]["ports"][0]["targetPort"] in port_names


def test_compose_file_parses_and_matches_image_name():
    comp = _load_all("deploy/docker-compose.yml")[0]
    svc = comp["services"]["inference"]
    assert svc["image"].startswith("au-air-uav-mlops-inference:") and svc["read_only"] is True

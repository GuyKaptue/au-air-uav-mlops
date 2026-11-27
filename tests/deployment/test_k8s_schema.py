"""Offline schema validation of the Kubernetes manifests (NOT a cluster deployment test)."""

import pytest
import yaml

from uav_mlops.utils.paths import repo_root

kv = pytest.importorskip("kubernetes_validate")


@pytest.mark.parametrize("name", ["deployment.yaml", "service.yaml"])
def test_manifest_matches_kubernetes_1_30_schema(name):
    for doc in yaml.safe_load_all((repo_root() / "deploy" / "k8s" / name).read_text()):
        if doc:
            kv.validate(doc, "1.30", strict=True)

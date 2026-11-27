"""MLflow-backed tracker using a local SQLite backend and a local artifact root (no server needed).

This is local experiment tracking. It is NOT a centrally hosted tracking server or a production model registry.
View runs with: ``mlflow server --backend-store-uri <tracking_uri> --default-artifact-root <artifact_root>``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from mlflow.entities import RunStatus
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

from uav_mlops.tracking.base import TrackingError
from uav_mlops.utils.logging import get_logger
from uav_mlops.utils.reproducibility import environment_info

log = get_logger("tracking.mlflow")
__all__ = ["MlflowTracker", "TrackingError", "get_run_summary", "sqlite_uri"]
_MAX_PARAM_LEN = 500


def sqlite_uri(db_path: str | Path) -> str:
    return f"sqlite:///{Path(db_path).resolve().as_posix()}"


class MlflowTracker:
    """Context manager: ``with MlflowTracker(...) as tracker:`` starts a run and ends it FINISHED or FAILED."""

    def __init__(self, tracking_uri: str, experiment: str, artifact_root: str | Path, run_name: str | None = None):
        self.tracking_uri = tracking_uri
        self.experiment = experiment
        self.artifact_root = Path(artifact_root).resolve()
        self.run_name = run_name
        self.run_id: str | None = None
        self.experiment_id: str | None = None
        try:
            self.client = MlflowClient(tracking_uri=tracking_uri)
        except MlflowException as exc:
            raise TrackingError(f"Cannot open MLflow tracking store {tracking_uri}: {exc}") from exc

    def __enter__(self) -> MlflowTracker:
        try:
            exp = self.client.get_experiment_by_name(self.experiment)
            if exp is None:
                self.artifact_root.mkdir(parents=True, exist_ok=True)
                self.experiment_id = self.client.create_experiment(
                    self.experiment, artifact_location=self.artifact_root.as_uri()
                )
            else:
                self.experiment_id = exp.experiment_id
            run = self.client.create_run(self.experiment_id, run_name=self.run_name)
        except MlflowException as exc:
            raise TrackingError(f"Cannot start MLflow run: {exc}") from exc
        self.run_id = run.info.run_id
        env = environment_info()
        self.set_tags({"python": env["python"], "platform": env["platform"]})
        if env["git_commit"]:
            self.set_tags({"git_commit": env["git_commit"]})
        self.log_params({f"pkg.{k}": v or "not-installed" for k, v in env["packages"].items()})
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        status = RunStatus.to_string(RunStatus.FINISHED if exc_type is None else RunStatus.FAILED)
        if self.run_id:
            self.client.set_terminated(self.run_id, status)
        self.run_id_closed = self.run_id

    def _require_run(self) -> str:
        if not self.run_id:
            raise TrackingError("No active run; use the tracker as a context manager")
        return self.run_id

    def log_params(self, params: dict[str, Any]) -> None:
        rid = self._require_run()
        for key, value in params.items():
            self.client.log_param(rid, key, str(value)[:_MAX_PARAM_LEN])

    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        rid = self._require_run()
        for key, value in metrics.items():
            self.client.log_metric(rid, key, float(value), step=step or 0)

    def log_artifact(self, path: str | Path, artifact_dir: str | None = None) -> None:
        rid = self._require_run()
        p = Path(path)
        if not p.is_file():
            raise TrackingError(f"Cannot log missing artifact: {p}")
        self.client.log_artifact(rid, str(p), artifact_path=artifact_dir)

    def log_dict(self, data: dict[str, Any], artifact_file: str) -> None:
        rid = self._require_run()
        self.client.log_text(rid, json.dumps(data, indent=2, default=str), artifact_file)

    def set_tags(self, tags: dict[str, str]) -> None:
        rid = self._require_run()
        for key, value in tags.items():
            self.client.set_tag(rid, key, str(value))


def get_run_summary(tracking_uri: str, run_id: str) -> dict[str, Any]:
    """Read back params, latest metrics, tags, status and artifact list of a run (lineage retrieval)."""
    client = MlflowClient(tracking_uri=tracking_uri)
    try:
        run = client.get_run(run_id)
    except MlflowException as exc:
        raise TrackingError(f"Run {run_id} not found in {tracking_uri}: {exc}") from exc
    return {
        "run_id": run_id,
        "status": run.info.status,
        "params": dict(run.data.params),
        "metrics": dict(run.data.metrics),
        "tags": dict(run.data.tags),
        "artifacts": [a.path for a in client.list_artifacts(run_id)],
        "artifact_uri": run.info.artifact_uri,
    }

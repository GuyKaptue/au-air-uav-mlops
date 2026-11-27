"""Local, file-based model lifecycle registry with checksum-verified promotion.

This is NOT a production, centrally hosted registry: it is a JSON file with atomic writes that records versions,
artifact hashes, gate reports and promotion decisions so a lifecycle is auditable offline.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from uav_mlops.data.checksum import atomic_write_text, sha256_file

STAGES = ("candidate", "production", "rejected")


class RegistryError(RuntimeError):
    """Registry file or request is invalid."""


class PromotionRejected(RegistryError):
    """A gate or integrity check blocked promotion."""


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class ModelRegistry:
    def __init__(self, directory: str | Path) -> None:
        self.dir = Path(directory)
        self.path = self.dir / "registry.json"

    def _load(self) -> dict[str, Any]:
        if not self.path.is_file():
            return {"schema": "uav_mlops.registry.v1", "models": {}}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise RegistryError(f"{self.path} is not valid JSON: {exc}") from exc
        if data.get("schema") != "uav_mlops.registry.v1":
            raise RegistryError(f"{self.path} has an unsupported schema")
        return data

    def _save(self, data: dict[str, Any]) -> None:
        atomic_write_text(self.path, json.dumps(data, indent=2, sort_keys=True) + "\n")

    def register(
        self, name: str, artifacts: dict[str, str | Path], metrics: dict[str, Any], lineage: dict[str, Any]
    ) -> int:
        """Register a new candidate version (hashes computed now). Returns the version number."""
        if not artifacts:
            raise RegistryError("at least one artifact is required")
        hashed = {}
        for label, p in artifacts.items():
            if not Path(p).is_file():
                raise RegistryError(f"artifact {label!r} not found: {p}")
            hashed[label] = {"path": str(Path(p).resolve()), "sha256": sha256_file(p)}
        data = self._load()
        versions = data["models"].setdefault(name, [])
        version = len(versions) + 1
        versions.append(
            {
                "version": version,
                "stage": "candidate",
                "created_at": _now(),
                "artifacts": hashed,
                "metrics": metrics,
                "lineage": lineage,
                "history": [{"at": _now(), "event": "registered", "stage": "candidate"}],
            }
        )
        self._save(data)
        return version

    def get(self, name: str, version: int) -> dict[str, Any]:
        for v in self._load()["models"].get(name, []):
            if v["version"] == version:
                return v
        raise RegistryError(f"{name} v{version} not found")

    def list_versions(self, name: str) -> list[dict[str, Any]]:
        return list(self._load()["models"].get(name, []))

    def latest(self, name: str, stage: str) -> dict[str, Any] | None:
        hits = [v for v in self.list_versions(name) if v["stage"] == stage]
        return hits[-1] if hits else None

    def promote(self, name: str, version: int, gate_report: dict[str, Any]) -> dict[str, Any]:
        """Promote to production only if the gate report passed AND artifacts still match their registered hashes."""
        data = self._load()
        entry = next((v for v in data["models"].get(name, []) if v["version"] == version), None)
        if entry is None:
            raise RegistryError(f"{name} v{version} not found")
        reasons: list[str] = []
        if not gate_report.get("passed"):
            reasons += list(gate_report.get("failures") or ["gate report did not pass"])
        for label, art in entry["artifacts"].items():
            p = Path(art["path"])
            if not p.is_file():
                reasons.append(f"artifact {label} missing")
            elif sha256_file(p) != art["sha256"]:
                reasons.append(f"artifact {label} changed since registration")
        stage = "production" if not reasons else "rejected"
        entry["stage"] = stage
        entry["history"].append(
            {
                "at": _now(),
                "event": "promotion_decision",
                "stage": stage,
                "reasons": reasons,
                "gate_report_summary": {
                    "passed": gate_report.get("passed"),
                    "n_failed": gate_report.get("n_failed"),
                    "threshold_status": gate_report.get("threshold_status"),
                },
            }
        )
        self._save(data)
        if reasons:
            raise PromotionRejected(f"{name} v{version} rejected: " + "; ".join(reasons))
        return entry

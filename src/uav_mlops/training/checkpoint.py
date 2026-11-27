"""Checkpoint save/load with a SHA-256 sidecar so a verified artifact can be proven unmodified."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from uav_mlops.data.checksum import atomic_write_text, sha256_file

SCHEMA = "uav_mlops.checkpoint.v1"


class CheckpointError(RuntimeError):
    """Checkpoint missing, corrupt or inconsistent."""


def _sidecar(path: Path) -> Path:
    return path.with_name(path.name + ".sha256")


def save_checkpoint(path: str | Path, state: dict[str, Any]) -> str:
    """Save ``state`` (must contain ``model_state`` and ``model_config``) and write ``<path>.sha256``."""
    p = Path(path)
    for key in ("model_state", "model_config"):
        if key not in state:
            raise CheckpointError(f"checkpoint state is missing {key!r}")
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    torch.save({"schema": SCHEMA, **state}, tmp)
    tmp.replace(p)
    digest = sha256_file(p)
    atomic_write_text(_sidecar(p), json.dumps({"sha256": digest, "file": p.name}) + "\n")
    return digest


def load_checkpoint(path: str | Path, verify: bool = True, map_location: str = "cpu") -> dict[str, Any]:
    p = Path(path)
    if not p.is_file():
        raise CheckpointError(f"Checkpoint not found: {p}")
    if verify:
        side = _sidecar(p)
        if not side.is_file():
            raise CheckpointError(f"Missing checksum sidecar {side}; pass verify=False to skip (not recommended)")
        expected = json.loads(side.read_text())["sha256"]
        if sha256_file(p) != expected:
            raise CheckpointError(f"Checksum mismatch for {p}: file was modified or corrupted")
    try:
        state = torch.load(p, map_location=map_location, weights_only=False)
    except Exception as exc:  # torch raises several unrelated types for corrupt files
        raise CheckpointError(f"Cannot read checkpoint {p}: {exc}") from exc
    if not isinstance(state, dict) or state.get("schema") != SCHEMA:
        raise CheckpointError(f"{p} is not a {SCHEMA} checkpoint")
    return state

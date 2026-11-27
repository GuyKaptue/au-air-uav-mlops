"""SHA-256 checksums and manifests for reproducible data and artifact integrity."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_CHUNK = 1024 * 1024
MANIFEST_SCHEMA = "uav_mlops.checksum_manifest.v1"


class ChecksumError(RuntimeError):
    """Raised when a checksum manifest is malformed or verification is required to succeed but does not."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    """Stream-hash a file. Raises ``FileNotFoundError`` if it does not exist."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Cannot hash missing file: {p}")
    digest = hashlib.sha256()
    with p.open("rb") as fh:
        for block in iter(lambda: fh.read(_CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_write_text(path: str | Path, text: str) -> None:
    """Write text so readers never observe a partially written file."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(p.parent), prefix=f".{p.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, p)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def build_manifest(files: list[Path], root: Path) -> dict[str, Any]:
    """Return a manifest mapping root-relative POSIX paths to ``{sha256, bytes}``."""
    root = root.resolve()
    entries: dict[str, dict[str, Any]] = {}
    for f in sorted(files):
        rel = f.resolve().relative_to(root).as_posix()
        entries[rel] = {"sha256": sha256_file(f), "bytes": f.stat().st_size}
    return {"schema": MANIFEST_SCHEMA, "algorithm": "sha256", "files": entries}


def write_manifest(files: list[Path], root: Path, out_path: Path) -> dict[str, Any]:
    manifest = build_manifest(files, root)
    atomic_write_text(out_path, json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


@dataclass
class VerificationResult:
    ok: bool
    checked: int = 0
    missing: list[str] = field(default_factory=list)
    mismatched: list[str] = field(default_factory=list)

    def raise_if_failed(self) -> None:
        if not self.ok:
            raise ChecksumError(
                f"Checksum verification failed: {len(self.missing)} missing, "
                f"{len(self.mismatched)} mismatched (first: {(self.missing + self.mismatched)[:3]})"
            )


def load_manifest(manifest_path: str | Path) -> dict[str, Any]:
    p = Path(manifest_path)
    if not p.is_file():
        raise ChecksumError(f"Manifest not found: {p}")
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ChecksumError(f"Manifest is not valid JSON: {p}: {exc}") from exc
    if data.get("schema") != MANIFEST_SCHEMA or not isinstance(data.get("files"), dict):
        raise ChecksumError(f"Manifest {p} does not follow schema {MANIFEST_SCHEMA}")
    return data


def verify_manifest(manifest_path: str | Path, root: str | Path) -> VerificationResult:
    """Verify every file listed in the manifest under ``root``. Extra files on disk are ignored."""
    manifest = load_manifest(manifest_path)
    base = Path(root)
    result = VerificationResult(ok=True)
    for rel, meta in manifest["files"].items():
        target = base / rel
        result.checked += 1
        if not target.is_file():
            result.missing.append(rel)
            continue
        if sha256_file(target) != meta["sha256"]:
            result.mismatched.append(rel)
    result.ok = not result.missing and not result.mismatched
    return result

"""Read access to a prepared (processed) dataset: manifest, integrity verification, per-split arrays.

Torch-free on purpose so evaluation, benchmarking and serving code can use it without PyTorch installed.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from uav_mlops.data.checksum import VerificationResult, sha256_file

MANIFEST_NAME = "dataset_manifest.json"
MANIFEST_SCHEMA = "uav_mlops.dataset_manifest.v1"


class ProcessedDatasetError(RuntimeError):
    """The processed dataset is missing, malformed, or fails integrity verification."""


def load_dataset_manifest(processed_dir: str | Path) -> dict[str, Any]:
    p = Path(processed_dir) / MANIFEST_NAME
    if not p.is_file():
        raise ProcessedDatasetError(
            f"No {MANIFEST_NAME} in {processed_dir}. Run `python -m uav_mlops.cli dataset prepare` first."
        )
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ProcessedDatasetError(f"{p} is not valid JSON: {exc}") from exc
    if data.get("schema") != MANIFEST_SCHEMA:
        raise ProcessedDatasetError(f"{p} has schema {data.get('schema')!r}, expected {MANIFEST_SCHEMA!r}")
    return data


def verify_processed(processed_dir: str | Path) -> VerificationResult:
    """Re-hash every file listed in the dataset manifest."""
    root = Path(processed_dir)
    manifest = load_dataset_manifest(root)
    result = VerificationResult(ok=True)
    for rel, meta in manifest["files"].items():
        result.checked += 1
        target = root / rel
        if not target.is_file():
            result.missing.append(rel)
        elif sha256_file(target) != meta["sha256"]:
            result.mismatched.append(rel)
    result.ok = not result.missing and not result.mismatched
    return result


@dataclass
class SplitArrays:
    split: str
    images: np.ndarray  # (N, H, W, 3) uint8, memory-mapped read-only by default
    labels: np.ndarray  # (N,) int64
    class_names: list[str]
    meta_path: Path

    def __len__(self) -> int:
        return int(self.labels.shape[0])

    @property
    def image_size(self) -> int:
        return int(self.images.shape[1])

    def meta(self) -> list[dict[str, Any]]:
        rows = [json.loads(line) for line in self.meta_path.read_text(encoding="utf-8").splitlines() if line]
        if len(rows) != len(self):
            raise ProcessedDatasetError(f"{self.meta_path}: {len(rows)} meta rows but {len(self)} samples")
        return rows


def load_split(processed_dir: str | Path, split: str, mmap: bool = True, verify: bool = False) -> SplitArrays:
    """Open one split. With ``verify=True`` the whole dataset is checksum-verified first (slow for large data)."""
    root = Path(processed_dir)
    manifest = load_dataset_manifest(root)
    if verify:
        verify_processed(root).raise_if_failed()
    if split not in manifest["counts"]:
        raise ProcessedDatasetError(f"Unknown split {split!r}; available: {sorted(manifest['counts'])}")
    images_path = root / f"{split}_images.npy"
    labels_path = root / f"{split}_labels.npy"
    for p in (images_path, labels_path):
        if not p.is_file():
            raise ProcessedDatasetError(f"Missing processed file: {p}")
    images = np.load(images_path, mmap_mode="r" if mmap else None)
    labels = np.load(labels_path).astype(np.int64)
    if images.ndim != 4 or images.shape[-1] != 3 or images.dtype != np.uint8:
        raise ProcessedDatasetError(f"{images_path}: expected uint8 (N,H,W,3), got {images.dtype} {images.shape}")
    if images.shape[0] != labels.shape[0]:
        raise ProcessedDatasetError(f"{split}: {images.shape[0]} images vs {labels.shape[0]} labels")
    return SplitArrays(split, images, labels, list(manifest["class_names"]), root / f"{split}_meta.jsonl")

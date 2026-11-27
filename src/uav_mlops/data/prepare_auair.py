"""Deterministic AU-AIR -> classification-crop dataset preparation.

Pipeline: load annotations -> parse/validate -> compute crop regions (rejections counted by reason) -> split source
videos into train/val/test -> write uint8 crop arrays per split -> write a dataset manifest with checksums.

Nothing is invented: every crop corresponds to one annotated box, identified by ``sample_id`` =
``<image_name>#<box index in frame>``. No background class is generated (AU-AIR has no background annotations).
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from uav_mlops import __version__
from uav_mlops.data.annotation_parser import (
    FrameRecord,
    load_annotation_json,
    parse_annotations,
)
from uav_mlops.data.checksum import atomic_write_text, build_manifest, sha256_file
from uav_mlops.data.preprocess import CropSpec, compute_crop_region, crop_and_resize
from uav_mlops.data.processed import MANIFEST_NAME, MANIFEST_SCHEMA
from uav_mlops.data.splits import group_split
from uav_mlops.testing.synthetic_auair import SYNTHETIC_MARKER
from uav_mlops.utils.config import config_hash, require_keys
from uav_mlops.utils.logging import get_logger

log = get_logger("data.prepare_auair")


class PrepareError(RuntimeError):
    """Dataset preparation cannot proceed or produced an invalid result."""


@dataclass
class PrepareResult:
    processed_dir: Path
    manifest_path: Path
    counts: dict[str, int]
    rejected: dict[str, int]
    provenance: str


@dataclass
class _Candidate:
    frame: FrameRecord
    box_index: int  # position in frame.boxes
    region: tuple[int, int, int, int]
    img_w: int
    img_h: int


def _provenance(raw: Any) -> str:
    desc = ""
    if isinstance(raw, dict) and isinstance(raw.get("info"), dict):
        desc = str(raw["info"].get("description", ""))
    return SYNTHETIC_MARKER if desc.startswith(SYNTHETIC_MARKER) else "real"


def audit_annotations(dataset_cfg: dict[str, Any], annotations_file: Path) -> dict[str, Any]:
    """Parse the annotation file and return the machine-readable audit (no pixels read)."""
    raw = load_annotation_json(annotations_file)
    _, report = parse_annotations(
        raw,
        dataset_cfg["classes"],
        dataset_cfg.get("class_aliases"),
        dataset_cfg["grouping"]["regex"],
    )
    out = report.to_dict()
    out["data_provenance"] = _provenance(raw)
    out["annotations_file_sha256"] = sha256_file(annotations_file)
    expected = dataset_cfg.get("expected_counts", {})
    out["expected_counts"] = dict(expected)
    out["matches_documented_frame_count"] = report.n_frames == expected.get("frames")
    out["matches_documented_instance_count"] = report.n_boxes_in_file == expected.get("instances")
    out["license_block_in_file"] = raw.get("licenses") if isinstance(raw, dict) else None
    return out


def _collect_candidates(
    frames: list[FrameRecord], images_dir: Path, spec: CropSpec
) -> tuple[list[_Candidate], Counter[str]]:
    rejected: Counter[str] = Counter()
    seen: set[tuple] = set()
    out: list[_Candidate] = []
    for fr in sorted(frames, key=lambda f: f.image_name):
        path = images_dir / fr.image_name
        if not path.is_file():
            rejected["image_missing"] += len(fr.boxes)
            continue
        w, h = fr.width, fr.height
        if w is None or h is None:
            with Image.open(path) as im:
                w, h = im.size
        for bi, box in enumerate(fr.boxes):
            key = (fr.image_name, box.left, box.top, box.width, box.height, box.class_id)
            if key in seen:
                rejected["duplicate_box"] += 1
                continue
            seen.add(key)
            region, reason = compute_crop_region(box.left, box.top, box.width, box.height, w, h, spec)
            if region is None:
                rejected[str(reason)] += 1
                continue
            out.append(_Candidate(fr, bi, region, w, h))
    return out, rejected


def prepare_dataset(
    dataset_cfg: dict[str, Any],
    annotations_file: str | Path,
    images_dir: str | Path,
    processed_dir: str | Path,
    manifests_dir: str | Path | None = None,
    hash_images: bool = False,
    max_missing_image_fraction: float = 0.0,
) -> PrepareResult:
    """Prepare crops and manifest. Raises :class:`PrepareError` / ``SplitError`` instead of degrading silently."""
    require_keys(dataset_cfg, ["classes", "crop", "split", "grouping", "name", "version"], "dataset config")
    annotations_file, images_dir, out_dir = (
        Path(annotations_file),
        Path(images_dir),
        Path(processed_dir),
    )
    classes: list[str] = list(dataset_cfg["classes"])
    spec = CropSpec.from_config(dataset_cfg["crop"])
    split_cfg = dataset_cfg["split"]

    raw = load_annotation_json(annotations_file)
    provenance = _provenance(raw)
    frames, parse_report = parse_annotations(
        raw, classes, dataset_cfg.get("class_aliases"), dataset_cfg["grouping"]["regex"]
    )
    if dataset_cfg["grouping"].get("require_all_frames_grouped", True) and parse_report.frames_ungrouped:
        raise PrepareError(
            f"{parse_report.frames_ungrouped} frames do not match the grouping regex "
            f"{dataset_cfg['grouping']['regex']!r}; refusing a split that could leak correlated frames."
        )

    candidates, crop_rejected = _collect_candidates(frames, images_dir, spec)
    missing = crop_rejected.get("image_missing", 0)
    if parse_report.n_boxes_valid and missing / parse_report.n_boxes_valid > max_missing_image_fraction:
        raise PrepareError(
            f"{missing} of {parse_report.n_boxes_valid} boxes belong to images that are missing under "
            f"{images_dir} (allowed fraction {max_missing_image_fraction})."
        )
    if not candidates:
        raise PrepareError("No valid crops could be produced (all boxes rejected).")

    group_counts: dict[str, dict[str, int]] = defaultdict(lambda: dict.fromkeys(classes, 0))
    for c in candidates:
        group_counts[c.frame.group][c.frame.boxes[c.box_index].class_name] += 1
    split = group_split(
        dict(group_counts),
        split_cfg["fractions"],
        classes,
        seed=int(split_cfg.get("seed", 42)),
        require_all_classes=bool(split_cfg.get("require_all_classes_in_every_split", True)),
        min_per_class=int(split_cfg.get("min_samples_per_class_per_split", 1)),
    )

    by_split: dict[str, list[_Candidate]] = {s: [] for s in split.counts}
    for c in candidates:
        by_split[split.assignment[c.frame.group]].append(c)
    empty = [s for s, lst in by_split.items() if not lst]
    if empty:
        raise PrepareError(f"Splits with no samples: {empty}")

    out_dir.mkdir(parents=True, exist_ok=True)
    meta_rows: dict[str, list[dict]] = {s: [] for s in by_split}
    arrays: dict[str, np.ndarray] = {}
    labels: dict[str, np.ndarray] = {}
    for s, lst in by_split.items():
        arrays[s] = np.lib.format.open_memmap(
            out_dir / f"{s}_images.npy",
            mode="w+",
            dtype=np.uint8,
            shape=(len(lst), spec.size, spec.size, 3),
        )
        labels[s] = np.empty(len(lst), dtype=np.int16)

    cursor = dict.fromkeys(by_split, 0)
    current_name: str | None = None
    current_img: Image.Image | None = None
    try:
        for c in sorted(candidates, key=lambda x: (x.frame.image_name, x.box_index)):
            s = split.assignment[c.frame.group]
            if c.frame.image_name != current_name:
                if current_img is not None:
                    current_img.close()
                current_img = Image.open(images_dir / c.frame.image_name)
                current_img.load()
                current_name = c.frame.image_name
            assert current_img is not None
            if current_img.size != (c.img_w, c.img_h):
                raise PrepareError(
                    f"{c.frame.image_name}: annotation says {c.img_w}x{c.img_h} but the image is "
                    f"{current_img.size[0]}x{current_img.size[1]}"
                )
            box = c.frame.boxes[c.box_index]
            i = cursor[s]
            arrays[s][i] = crop_and_resize(current_img, c.region, spec.size, spec.resample)
            labels[s][i] = box.class_id
            meta_rows[s].append(
                {
                    "sample_id": f"{c.frame.image_name}#{box.index_in_frame}",
                    "image_name": c.frame.image_name,
                    "box_index": box.index_in_frame,
                    "class": box.class_name,
                    "class_id": box.class_id,
                    "group": c.frame.group,
                    "bbox_ltwh": [box.left, box.top, box.width, box.height],
                    "region_xyxy": list(c.region),
                    "split": s,
                }
            )
            cursor[s] = i + 1
    finally:
        if current_img is not None:
            current_img.close()

    for s in by_split:
        arrays[s].flush()
        del arrays[s]
        np.save(out_dir / f"{s}_labels.npy", labels[s])
        atomic_write_text(
            out_dir / f"{s}_meta.jsonl",
            "\n".join(json.dumps(r, sort_keys=True) for r in meta_rows[s]) + "\n",
        )

    files = [
        p
        for s in by_split
        for p in (
            out_dir / f"{s}_images.npy",
            out_dir / f"{s}_labels.npy",
            out_dir / f"{s}_meta.jsonl",
        )
    ]
    file_manifest = build_manifest(files, out_dir)["files"]

    sources: dict[str, Any] = {
        "annotations_file": {
            "name": annotations_file.name,
            "sha256": sha256_file(annotations_file),
            "bytes": annotations_file.stat().st_size,
        },
        "n_images_used": len({c.frame.image_name for c in candidates}),
    }
    if hash_images:
        hashes = {n: sha256_file(images_dir / n) for n in sorted({c.frame.image_name for c in candidates})}
        hashes_path = Path(manifests_dir or out_dir) / "source_images.sha256.json"
        atomic_write_text(hashes_path, json.dumps(hashes, indent=1, sort_keys=True) + "\n")
        sources["image_hashes_file"] = {
            "name": hashes_path.name,
            "sha256": sha256_file(hashes_path),
        }

    cfg_used = {
        k: dataset_cfg[k]
        for k in ("name", "version", "classes", "class_aliases", "crop", "split", "grouping")
        if k in dataset_cfg
    }
    cfg_hash = config_hash(cfg_used)
    class_counts = {s: dict(Counter(r["class"] for r in rows)) for s, rows in meta_rows.items()}
    manifest = {
        "schema": MANIFEST_SCHEMA,
        "dataset": {
            "name": dataset_cfg["name"],
            "version": dataset_cfg["version"],
            "source": dataset_cfg.get("source", {}),
        },
        "data_provenance": provenance,
        "prepared_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "software_version": __version__,
        "config_hash": cfg_hash,
        "config": cfg_used,
        "class_names": classes,
        "class_to_id": {c: i for i, c in enumerate(classes)},
        "category_mapping_from_file": parse_report.category_mapping,
        "sources": sources,
        "crop": spec.to_dict(),
        "split": split.to_dict(),
        "counts": {s: len(rows) for s, rows in meta_rows.items()},
        "class_counts_per_split": class_counts,
        "rejected": {**parse_report.rejected_boxes, **dict(crop_rejected)},
        "files": file_manifest,
    }
    from uav_mlops.data.checksum import sha256_bytes

    manifest["content_fingerprint"] = sha256_bytes(
        json.dumps({"files": file_manifest, "config_hash": cfg_hash}, sort_keys=True).encode()
    )
    manifest_path = out_dir / MANIFEST_NAME
    atomic_write_text(manifest_path, json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    log.info("Prepared %s dataset: %s", provenance, manifest["counts"])
    return PrepareResult(out_dir, manifest_path, manifest["counts"], manifest["rejected"], provenance)

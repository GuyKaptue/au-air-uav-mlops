"""Deterministic, rare-class-enriched frame subset taken from a local AU-AIR image archive.

Why this module exists
----------------------
The AU-AIR annotation file describes 32,823 frames, but a single workstation cannot hold every frame as a working set
for repeated experiments, and the raw dataset must never be committed. This module selects a documented subset of
frames -- deliberately enriched for the rare classes so that each class keeps enough instances to be *learnable and
measurable* -- and extracts exactly those frames into a project-managed directory (``data/interim`` by default).

Two properties matter for scientific validity:

* ``data/raw`` is only read. The archive is opened, never rewritten, renamed or deleted.
* The selection is deterministic (seeded) and fully recorded: every selected frame name, the per-class and
  per-source-video instance counts, the archive checksum and the requested targets go into a JSON manifest, so the
  processed dataset can be regenerated and traced back to the exact frames it came from.

The enrichment is an explicit engineering decision, not a property of AU-AIR: the natural corpus is ~78% car, so a
uniform subset would contain only a handful of motorbike/bicycle instances and no metric computed on them would be
stable. The manifest records both the natural totals and the selected totals so the distortion is visible.
"""

from __future__ import annotations

import json
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, UnidentifiedImageError

from uav_mlops import __version__
from uav_mlops.data.annotation_parser import FrameRecord, load_annotation_json, parse_annotations
from uav_mlops.data.checksum import atomic_write_text, sha256_file
from uav_mlops.data.download import safe_extract_zip
from uav_mlops.utils.logging import get_logger

log = get_logger("data.extract_subset")

SUBSET_SCHEMA = "uav_mlops.frame_subset.v1"


class SubsetError(RuntimeError):
    """The frame subset cannot be selected or extracted as requested."""


@dataclass
class SelectionPlan:
    """Which frames were chosen and what they contain."""

    frame_names: list[str]
    per_class: dict[str, int]
    per_group: dict[str, dict[str, int]]
    natural_per_class: dict[str, int]
    targets: dict[str, int]
    frame_budget: int
    seed: int
    unmet_targets: dict[str, dict[str, int]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame_names": list(self.frame_names),
            "n_frames": len(self.frame_names),
            "per_class": dict(self.per_class),
            "per_group": {g: dict(c) for g, c in self.per_group.items()},
            "natural_per_class": dict(self.natural_per_class),
            "targets": dict(self.targets),
            "frame_budget": self.frame_budget,
            "seed": self.seed,
            "unmet_targets": {k: dict(v) for k, v in self.unmet_targets.items()},
        }


@dataclass
class SubsetReport:
    images_dir: Path
    plan: SelectionPlan
    n_extracted: int
    n_verified: int
    size_mismatches: list[dict[str, Any]]
    unreadable: list[str]
    manifest_path: Path | None = None

    @property
    def ok(self) -> bool:
        return not self.size_mismatches and not self.unreadable and self.n_extracted == len(self.plan.frame_names)

    def to_dict(self) -> dict[str, Any]:
        return {
            "images_dir": str(self.images_dir),
            "n_requested": len(self.plan.frame_names),
            "n_extracted": self.n_extracted,
            "n_verified": self.n_verified,
            "size_mismatches": self.size_mismatches,
            "unreadable": self.unreadable,
            "ok": self.ok,
            "manifest": str(self.manifest_path) if self.manifest_path else None,
            "selection": self.plan.to_dict(),
        }


def select_frames(
    frames: list[FrameRecord],
    classes: list[str],
    targets: dict[str, int],
    frame_budget: int,
    seed: int = 42,
) -> SelectionPlan:
    """Choose frames so that every class reaches ``targets[class]`` instances where the corpus allows it.

    Rarest classes are served first, because they are the ones a uniform sample loses. Remaining budget is filled
    from a seeded shuffle of the untouched frames, which keeps each source video's background mix intact. Ties are
    broken by frame name, so the plan depends only on the inputs and the seed.
    """
    if frame_budget <= 0:
        raise SubsetError(f"frame_budget must be > 0, got {frame_budget}")
    if not frames:
        raise SubsetError("no frames to select from")
    unknown = sorted(set(targets) - set(classes))
    if unknown:
        raise SubsetError(f"targets reference unknown classes: {unknown}; configured classes: {classes}")

    by_name = {fr.image_name: fr for fr in frames}
    if len(by_name) != len(frames):
        raise SubsetError("duplicate image names in the annotation file; cannot build a stable selection")

    natural = Counter()
    frames_by_class: dict[str, list[str]] = defaultdict(list)
    for fr in frames:
        present = {b.class_name for b in fr.boxes}
        for name in present:
            frames_by_class[name].append(fr.image_name)
        for box in fr.boxes:
            natural[box.class_name] += 1

    rng = np.random.default_rng(seed)
    selected: list[str] = []
    chosen: set[str] = set()
    current = Counter()
    unmet: dict[str, dict[str, int]] = {}

    order = sorted(classes, key=lambda c: (natural.get(c, 0), classes.index(c)))
    for cls in order:
        target = int(targets.get(cls, 0))
        if target <= 0:
            continue
        candidates = sorted(frames_by_class.get(cls, []))
        if not candidates:
            unmet[cls] = {"target": target, "achieved": 0, "reason": "class absent from the annotation file"}
            continue
        perm = rng.permutation(len(candidates))
        for i in perm:
            if current[cls] >= target:
                break
            name = candidates[int(i)]
            if name in chosen:
                continue
            if len(selected) >= frame_budget:
                break
            chosen.add(name)
            selected.append(name)
            for box in by_name[name].boxes:
                current[box.class_name] += 1
        if current[cls] < target:
            unmet[cls] = {
                "target": target,
                "achieved": current[cls],
                "reason": "exhausted the frames that contain this class (or hit the frame budget)",
            }

    if len(selected) < frame_budget:
        remaining = sorted(n for n in by_name if n not in chosen)
        perm = rng.permutation(len(remaining))
        for i in perm:
            if len(selected) >= frame_budget:
                break
            name = remaining[int(i)]
            chosen.add(name)
            selected.append(name)
            for box in by_name[name].boxes:
                current[box.class_name] += 1

    selected.sort()
    per_group: dict[str, dict[str, int]] = defaultdict(lambda: dict.fromkeys(classes, 0))
    for name in selected:
        fr = by_name[name]
        for box in fr.boxes:
            per_group[fr.group][box.class_name] += 1

    plan = SelectionPlan(
        frame_names=selected,
        per_class={c: current.get(c, 0) for c in classes},
        per_group={g: dict(c) for g, c in sorted(per_group.items())},
        natural_per_class={c: natural.get(c, 0) for c in classes},
        targets={c: int(targets.get(c, 0)) for c in classes},
        frame_budget=frame_budget,
        seed=seed,
        unmet_targets=unmet,
    )
    log.info("Selected %d/%d frames: %s", len(selected), len(frames), plan.per_class)
    return plan


def _member_index(archive: Path) -> dict[str, str]:
    """Map basename -> archive member name for every non-directory entry."""
    with zipfile.ZipFile(archive) as zf:
        return {Path(m.filename).name: m.filename for m in zf.infolist() if not m.is_dir()}


def build_subset(
    annotations_file: str | Path,
    image_archive: str | Path,
    out_dir: str | Path,
    classes: list[str],
    targets: dict[str, int],
    frame_budget: int,
    group_regex: str = r"^(?:frame_)?(\d{14})",
    seed: int = 42,
    manifest_path: str | Path | None = None,
) -> SubsetReport:
    """Select the subset, extract it under ``out_dir`` and verify every extracted image against its annotation."""
    ann, arc = Path(annotations_file), Path(image_archive)
    out = Path(out_dir)
    if not ann.is_file():
        raise SubsetError(f"annotation file not found: {ann}")
    if not arc.is_file():
        raise SubsetError(f"image archive not found: {arc}")

    raw = load_annotation_json(ann)
    frames, parse_report = parse_annotations(raw, classes, None, group_regex)
    plan = select_frames(frames, classes, targets, frame_budget, seed)

    index = _member_index(arc)
    missing = [n for n in plan.frame_names if n not in index]
    if missing:
        raise SubsetError(
            f"{len(missing)} selected frame(s) are not in {arc.name}: {missing[:5]}. "
            "The annotation file and the image archive are not the same release."
        )

    out.mkdir(parents=True, exist_ok=True)
    extracted = safe_extract_zip(arc, out, members=[index[n] for n in plan.frame_names])
    images_dir = Path(extracted[0]).parent if extracted else out / "images"

    by_name = {fr.image_name: fr for fr in frames}
    size_mismatches: list[dict[str, Any]] = []
    unreadable: list[str] = []
    verified = 0
    for path in sorted(extracted):
        name = path.name
        try:
            with Image.open(path) as im:
                size = im.size
                im.verify()
        except (UnidentifiedImageError, OSError) as exc:
            unreadable.append(f"{name}: {exc}")
            continue
        fr = by_name[name]
        if fr.width is not None and fr.height is not None and size != (fr.width, fr.height):
            size_mismatches.append(
                {"image": name, "annotated": [fr.width, fr.height], "actual": [size[0], size[1]]}
            )
            continue
        verified += 1

    report = SubsetReport(
        images_dir=images_dir,
        plan=plan,
        n_extracted=len(extracted),
        n_verified=verified,
        size_mismatches=size_mismatches,
        unreadable=unreadable,
    )

    if manifest_path is not None:
        payload = {
            "schema": SUBSET_SCHEMA,
            "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "software_version": __version__,
            "sources": {
                "annotations_file": {"name": ann.name, "sha256": sha256_file(ann), "bytes": ann.stat().st_size},
                "image_archive": {"name": arc.name, "sha256": sha256_file(arc), "bytes": arc.stat().st_size},
            },
            "annotation_totals": {
                "n_frames": parse_report.n_frames,
                "n_boxes": parse_report.n_boxes_valid,
                "per_class": dict(parse_report.class_counts),
            },
            "selection": plan.to_dict(),
            "verification": {
                "n_extracted": report.n_extracted,
                "n_verified": report.n_verified,
                "size_mismatches": report.size_mismatches,
                "unreadable": report.unreadable,
                "ok": report.ok,
            },
            "note": (
                "Rare-class-enriched frame subset chosen for compute-bounded experimentation. "
                "It is NOT a uniform sample of AU-AIR; use natural_per_class for the corpus distribution."
            ),
        }
        path = Path(manifest_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_text(path, json.dumps(payload, indent=2, sort_keys=True) + "\n")
        report.manifest_path = path

    if not report.ok:
        raise SubsetError(
            f"subset extraction failed verification: {len(size_mismatches)} size mismatch(es), "
            f"{len(unreadable)} unreadable file(s), {report.n_extracted} extracted of {len(plan.frame_names)}"
        )
    return report

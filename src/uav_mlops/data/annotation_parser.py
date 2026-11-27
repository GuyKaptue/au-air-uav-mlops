"""AU-AIR annotation parsing, validation and audit.

IMPORTANT: the field names below come from DOCUMENT-LEVEL sources only (a third-party description of the released
JSON, see docs/research/dataset_audit.md section 4). They have NOT been checked against the real file. The parser is
therefore deliberately explicit and tolerant in two controlled ways:

* known key spelling variants are listed in ``*_ALIASES`` and the audit reports which variant was found;
* every other per-frame key is preserved verbatim as telemetry.

Anything structurally unexpected raises :class:`AnnotationSchemaError`; invalid *boxes* are counted by reason in the
:class:`ParseReport` and never silently discarded.
"""

from __future__ import annotations

import json
import math
import re
import zipfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from uav_mlops.utils.logging import get_logger

log = get_logger("data.annotation_parser")

FRAME_LIST_KEYS = ("annotations",)
IMAGE_NAME_ALIASES = ("image_name",)
IMAGE_WIDTH_ALIASES = ("image_width:", "image_width")
IMAGE_HEIGHT_ALIASES = ("image_height:", "image_height")
BBOX_LIST_ALIASES = ("bbox",)
BOX_FIELDS = ("left", "top", "width", "height", "class")
_STRUCTURAL_KEYS = set(IMAGE_NAME_ALIASES + IMAGE_WIDTH_ALIASES + IMAGE_HEIGHT_ALIASES + BBOX_LIST_ALIASES)
UNGROUPED = "UNGROUPED"


class AnnotationSchemaError(ValueError):
    """The annotation file does not have the structure this parser supports."""


@dataclass(frozen=True)
class BBox:
    left: float
    top: float
    width: float
    height: float
    class_name: str
    class_id: int  # index in the project's canonical class list
    index_in_frame: int


@dataclass
class FrameRecord:
    image_name: str
    width: int | None
    height: int | None
    group: str
    boxes: list[BBox]
    telemetry: dict[str, Any]


@dataclass
class ParseReport:
    """Machine-readable audit of a parse. Every number is computed from the parsed file."""

    n_frames: int = 0
    n_boxes_in_file: int = 0
    n_boxes_valid: int = 0
    rejected_boxes: dict[str, int] = field(default_factory=dict)
    frames_without_valid_boxes: int = 0
    frames_without_size: int = 0
    frames_ungrouped: int = 0
    n_groups: int = 0
    frames_per_group: dict[str, int] = field(default_factory=dict)
    class_counts: dict[str, int] = field(default_factory=dict)
    file_categories: list[str] = field(default_factory=list)
    category_mapping: dict[str, str] = field(default_factory=dict)
    key_variants_used: dict[str, str] = field(default_factory=dict)
    telemetry_keys: list[str] = field(default_factory=list)
    top_level_keys: list[str] = field(default_factory=list)
    duplicate_image_names: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_frames": self.n_frames,
            "n_boxes_in_file": self.n_boxes_in_file,
            "n_boxes_valid": self.n_boxes_valid,
            "rejected_boxes": dict(self.rejected_boxes),
            "frames_without_valid_boxes": self.frames_without_valid_boxes,
            "frames_without_size": self.frames_without_size,
            "frames_ungrouped": self.frames_ungrouped,
            "n_groups": self.n_groups,
            "frames_per_group": dict(self.frames_per_group),
            "class_counts": dict(self.class_counts),
            "file_categories": list(self.file_categories),
            "category_mapping": dict(self.category_mapping),
            "key_variants_used": dict(self.key_variants_used),
            "telemetry_keys": list(self.telemetry_keys),
            "top_level_keys": list(self.top_level_keys),
            "duplicate_image_names": self.duplicate_image_names,
        }


def load_annotation_json(path: str | Path) -> Any:
    """Load the annotation JSON from a ``.json`` file or from a ZIP archive containing exactly one ``.json``."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Annotation file not found: {p}")
    try:
        if zipfile.is_zipfile(p):
            with zipfile.ZipFile(p) as zf:
                members = [m for m in zf.namelist() if m.lower().endswith(".json") and not m.endswith("/")]
                if len(members) != 1:
                    raise AnnotationSchemaError(
                        f"ZIP {p} must contain exactly one .json file, found {len(members)}: {members[:5]}"
                    )
                with zf.open(members[0]) as fh:
                    return json.loads(fh.read().decode("utf-8"))
        return json.loads(p.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise AnnotationSchemaError(f"Annotation file {p} is not valid UTF-8 JSON: {exc}") from exc


def _normalise_name(name: str, aliases: dict[str, str]) -> str:
    n = name.strip().lower()
    return aliases.get(n, n)


def _category_names(categories: Any) -> list[str]:
    if not isinstance(categories, list) or not categories:
        raise AnnotationSchemaError("'categories' must be a non-empty list")
    names: list[str] = []
    for item in categories:
        if isinstance(item, str):
            names.append(item)
        elif isinstance(item, dict) and isinstance(item.get("name"), str):
            names.append(item["name"])
        else:
            raise AnnotationSchemaError(f"Unsupported category entry: {item!r}")
    return names


def build_category_mapping(
    file_categories: list[str], canonical: list[str], aliases: dict[str, str] | None = None
) -> dict[int, int]:
    """Map file category indices to canonical class ids BY NAME.

    Unknown names stop the run: silently mapping by position could permute classes if the file's order differs
    from documentation (a risk reported for AU-AIR, see dataset audit).
    """
    alias_map = {k.strip().lower(): v.strip().lower() for k, v in (aliases or {}).items()}
    canon_index = {c.strip().lower(): i for i, c in enumerate(canonical)}
    mapping: dict[int, int] = {}
    unknown: list[str] = []
    for file_idx, raw in enumerate(file_categories):
        name = _normalise_name(raw, alias_map)
        if name in canon_index:
            mapping[file_idx] = canon_index[name]
        else:
            unknown.append(raw)
    if unknown:
        raise AnnotationSchemaError(
            f"Category names not in the configured class list: {unknown}. "
            f"Configured: {canonical}. Add an alias in configs/dataset.yaml if they are synonyms."
        )
    if len(set(mapping.values())) != len(mapping):
        raise AnnotationSchemaError(f"Two file categories map to the same canonical class: {file_categories}")
    return mapping


def _first_present(frame: dict[str, Any], aliases: tuple[str, ...]) -> tuple[str, Any] | None:
    for key in aliases:
        if key in frame:
            return key, frame[key]
    return None


def _is_finite_number(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _validate_box(raw: Any, n_categories: int) -> str | None:
    """Return a rejection reason, or ``None`` if the box is valid."""
    if not isinstance(raw, dict):
        return "box_not_object"
    for key in BOX_FIELDS:
        if key not in raw:
            return "missing_field"
    for key in ("left", "top", "width", "height"):
        if not _is_finite_number(raw[key]):
            return "non_finite_or_non_numeric"
    if raw["width"] <= 0 or raw["height"] <= 0:
        return "non_positive_size"
    cls = raw["class"]
    if not isinstance(cls, int) or isinstance(cls, bool) or not 0 <= cls < n_categories:
        return "class_index_out_of_range"
    return None


def parse_annotations(
    raw: Any,
    canonical_classes: list[str],
    class_aliases: dict[str, str] | None = None,
    group_regex: str | None = r"^(\d{14})",
) -> tuple[list[FrameRecord], ParseReport]:
    """Parse the decoded JSON into frames plus an audit report."""
    if isinstance(raw, dict):
        report_top = sorted(raw.keys())
        frames_raw = None
        for key in FRAME_LIST_KEYS:
            if key in raw:
                frames_raw = raw[key]
                break
        if "categories" not in raw:
            raise AnnotationSchemaError(f"Top-level 'categories' missing; keys present: {report_top}")
        categories = _category_names(raw["categories"])
    else:
        raise AnnotationSchemaError(f"Top level must be a JSON object, got {type(raw).__name__}")
    if not isinstance(frames_raw, list):
        raise AnnotationSchemaError(f"No frame list found under {FRAME_LIST_KEYS}; keys present: {report_top}")

    mapping = build_category_mapping(categories, canonical_classes, class_aliases)
    pattern = re.compile(group_regex) if group_regex else None

    report = ParseReport(top_level_keys=report_top, file_categories=categories)
    report.category_mapping = {categories[i]: canonical_classes[c] for i, c in mapping.items()}
    rejected: Counter[str] = Counter()
    class_counts: Counter[str] = Counter()
    variants: dict[str, str] = {}
    telemetry_keys: set[str] = set()
    seen_names: set[str] = set()
    frames: list[FrameRecord] = []
    groups: Counter[str] = Counter()

    for frame_idx, frame in enumerate(frames_raw):
        if not isinstance(frame, dict):
            raise AnnotationSchemaError(f"Frame #{frame_idx} is not an object")
        name_hit = _first_present(frame, IMAGE_NAME_ALIASES)
        if name_hit is None or not isinstance(name_hit[1], str) or not name_hit[1]:
            raise AnnotationSchemaError(f"Frame #{frame_idx} has no usable image name (tried {IMAGE_NAME_ALIASES})")
        variants.setdefault("image_name", name_hit[0])
        image_name = name_hit[1]
        if image_name in seen_names:
            report.duplicate_image_names += 1
        seen_names.add(image_name)

        width = height = None
        w_hit = _first_present(frame, IMAGE_WIDTH_ALIASES)
        h_hit = _first_present(frame, IMAGE_HEIGHT_ALIASES)
        if w_hit and _is_finite_number(w_hit[1]):
            variants.setdefault("image_width", w_hit[0])
            width = int(w_hit[1])
        if h_hit and _is_finite_number(h_hit[1]):
            variants.setdefault("image_height", h_hit[0])
            height = int(h_hit[1])
        if width is None or height is None:
            report.frames_without_size += 1

        bbox_hit = _first_present(frame, BBOX_LIST_ALIASES)
        if bbox_hit is None or not isinstance(bbox_hit[1], list):
            raise AnnotationSchemaError(f"Frame {image_name!r} has no bbox list (tried {BBOX_LIST_ALIASES})")
        variants.setdefault("bbox", bbox_hit[0])

        boxes: list[BBox] = []
        for box_idx, rb in enumerate(bbox_hit[1]):
            report.n_boxes_in_file += 1
            reason = _validate_box(rb, len(categories))
            if reason is not None:
                rejected[reason] += 1
                continue
            canon_id = mapping[rb["class"]]
            name = canonical_classes[canon_id]
            boxes.append(
                BBox(
                    left=float(rb["left"]),
                    top=float(rb["top"]),
                    width=float(rb["width"]),
                    height=float(rb["height"]),
                    class_name=name,
                    class_id=canon_id,
                    index_in_frame=box_idx,
                )
            )
            class_counts[name] += 1
        if not boxes:
            report.frames_without_valid_boxes += 1

        group = UNGROUPED
        if pattern is not None:
            m = pattern.match(image_name)
            if m:
                group = m.group(1)
        if group == UNGROUPED:
            report.frames_ungrouped += 1
        groups[group] += 1

        telemetry = {k: v for k, v in frame.items() if k not in _STRUCTURAL_KEYS}
        telemetry_keys.update(telemetry)
        frames.append(FrameRecord(image_name, width, height, group, boxes, telemetry))

    report.n_frames = len(frames)
    report.n_boxes_valid = sum(class_counts.values())
    report.rejected_boxes = dict(rejected)
    report.class_counts = {c: class_counts.get(c, 0) for c in canonical_classes}
    report.frames_per_group = dict(sorted(groups.items()))
    report.n_groups = len([g for g in groups if g != UNGROUPED])
    report.key_variants_used = variants
    report.telemetry_keys = sorted(telemetry_keys)
    log.info(
        "Parsed %d frames, %d/%d valid boxes, %d groups",
        report.n_frames,
        report.n_boxes_valid,
        report.n_boxes_in_file,
        report.n_groups,
    )
    return frames, report

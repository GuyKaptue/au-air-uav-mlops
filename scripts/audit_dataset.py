#!/usr/bin/env python3
"""Phase 2 — audit the local AU-AIR data as it actually exists on disk.

Every number this script prints is computed from the files, never copied from a document or a prior run. It covers
the four things a training result depends on and that a report must be able to defend:

1. ``data/raw`` as found -- the 80-frame COCO subset, the full 32,823-frame annotation archive, the image archive,
   their checksums, and the schema (top-level keys, category names, telemetry fields).
2. Annotation integrity -- boxes rejected by the parser and why, frames with no valid box, duplicate image names,
   and whether every annotated image name has a matching image file.
3. The rare-class-enriched interim subset -- whether the 1,400 selected frames are really on disk and really in the
   corpus, and how far the selection moved each class away from the natural distribution.
4. The processed dataset -- per-split class support and, critically, whether any source video (group) appears in more
   than one split. Group leakage would make every reported generalisation number invalid.

``data/raw`` is opened read-only. Nothing here writes into it.

Usage:
    python scripts/audit_dataset.py [--out outputs/audit/dataset_audit.json] [--no-checksums]
"""

from __future__ import annotations

import argparse
import json
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from uav_mlops.data.annotation_parser import load_annotation_json, parse_annotations  # noqa: E402
from uav_mlops.data.checksum import sha256_file  # noqa: E402
from uav_mlops.utils.config import load_named  # noqa: E402

RAW = REPO / "data" / "raw"
INTERIM = REPO / "data" / "interim"
PROCESSED = REPO / "data" / "processed"
SUBSET_MANIFEST = REPO / "data" / "manifests" / "frame_subset.json"

GROUP_REGEX = r"^(?:frame_)?(\d{14})"
SPLITS = ("train", "val", "test")


def _pct(n: int, total: int) -> float:
    return round(100.0 * n / total, 2) if total else 0.0


def audit_raw(classes: list[str], with_checksums: bool) -> dict[str, Any]:
    """Inventory ``data/raw``: files, checksums, schemas, and the two annotation sources."""
    out: dict[str, Any] = {"files": {}, "image_subset": {}, "coco_subset": {}, "corpus": {}}

    for name in ("annotations.json", "auair2019annotations.zip", "auair_images.zip"):
        p = RAW / name
        entry: dict[str, Any] = {"exists": p.is_file()}
        if p.is_file():
            entry["bytes"] = p.stat().st_size
            entry["mib"] = round(p.stat().st_size / 1024**2, 1)
            if with_checksums:
                entry["sha256"] = sha256_file(p)
        out["files"][name] = entry

    images_dir = RAW / "images"
    image_files = sorted(p.name for p in images_dir.glob("*") if p.is_file()) if images_dir.is_dir() else []
    out["image_subset"] = {
        "dir": str(images_dir.relative_to(REPO)),
        "n_images": len(image_files),
        "suffixes": dict(Counter(Path(n).suffix.lower() for n in image_files)),
        "total_bytes": sum((images_dir / n).stat().st_size for n in image_files),
    }

    # The 80-frame COCO file that ships beside the images.
    coco_path = RAW / "annotations.json"
    if coco_path.is_file():
        raw_json = load_annotation_json(coco_path)
        frames, report = parse_annotations(raw_json, classes, None, GROUP_REGEX)
        names = {fr.image_name for fr in frames}
        out["coco_subset"] = {
            "top_level_keys": report.top_level_keys,
            "file_categories": report.file_categories,
            "category_mapping": report.category_mapping,
            "telemetry_keys": report.telemetry_keys,
            "parse": report.to_dict(),
            "annotated_names_present_on_disk": len(names & set(image_files)),
            "annotated_names_missing_image": sorted(names - set(image_files))[:10],
            "images_without_annotation": sorted(set(image_files) - names)[:10],
            "n_images_without_annotation": len(set(image_files) - names),
        }

    # The full annotation corpus inside the zip.
    corpus_zip = RAW / "auair2019annotations.zip"
    if corpus_zip.is_file():
        raw_json = load_annotation_json(corpus_zip)
        frames, report = parse_annotations(raw_json, classes, None, GROUP_REGEX)
        out["corpus"] = {
            "top_level_keys": report.top_level_keys,
            "file_categories": report.file_categories,
            "category_mapping": report.category_mapping,
            "telemetry_keys": report.telemetry_keys,
            "parse": report.to_dict(),
            "class_share_pct": {
                c: _pct(report.class_counts.get(c, 0), report.n_boxes_valid) for c in classes
            },
            "_frames": frames,
        }
        # Image/annotation agreement between the two raw sources.
        if out["coco_subset"]:
            coco_names = {fr.image_name for fr in frames}  # corpus frames
            subset_names = set()
            coco_json = load_annotation_json(coco_path)
            for rec in coco_json.get("annotations", []):
                subset_names.add(str(rec.get("image_name") or rec.get("file_name")))
            out["corpus"]["coco_names_found_in_corpus"] = len(subset_names & coco_names)
            out["corpus"]["coco_names_absent_from_corpus"] = sorted(subset_names - coco_names)[:10]

    # Image archive inventory (no extraction, no writes).
    img_zip = RAW / "auair_images.zip"
    if img_zip.is_file():
        with zipfile.ZipFile(img_zip) as zf:
            members = [m for m in zf.infolist() if not m.is_dir()]
        out["image_archive"] = {
            "n_members": len(members),
            "suffixes": dict(Counter(Path(m.filename).suffix.lower() for m in members)),
            "uncompressed_bytes": sum(m.file_size for m in members),
            "uncompressed_gib": round(sum(m.file_size for m in members) / 1024**3, 2),
        }

    out.pop("_corpus_frames", None)
    return out


def audit_interim(classes: list[str], corpus_frames: list | None) -> dict[str, Any]:
    """Verify the extracted interim subset against the manifest and the corpus."""
    images_dir = INTERIM / "images"
    files = sorted(p.name for p in images_dir.glob("*") if p.is_file()) if images_dir.is_dir() else []
    out: dict[str, Any] = {
        "dir": str(images_dir.relative_to(REPO)),
        "n_files_on_disk": len(files),
        "total_mib": round(sum((images_dir / n).stat().st_size for n in files) / 1024**2, 1),
    }
    if not SUBSET_MANIFEST.is_file():
        out["manifest"] = {"exists": False}
        return out

    man = json.loads(SUBSET_MANIFEST.read_text())
    sel = man["selection"]
    selected = list(sel["frame_names"])
    out["manifest"] = {
        "exists": True,
        "schema": man.get("schema"),
        "seed": sel.get("seed"),
        "frame_budget": sel.get("frame_budget"),
        "n_selected": len(selected),
        "targets": sel.get("targets"),
        "achieved_per_class": sel.get("per_class"),
        "unmet_targets": sel.get("unmet_targets"),
        "n_groups": len(sel.get("per_group", {})),
        "verification": man.get("verification"),
        "sources": man.get("sources"),
    }
    out["manifest"]["all_selected_on_disk"] = sorted(set(selected) - set(files))[:10]
    out["manifest"]["n_selected_missing_on_disk"] = len(set(selected) - set(files))
    out["manifest"]["n_on_disk_not_selected"] = len(set(files) - set(selected))

    if corpus_frames:
        corpus_names = {fr.image_name for fr in corpus_frames}
        out["manifest"]["n_selected_absent_from_corpus"] = len(set(selected) - corpus_names)
        out["manifest"]["all_selected_in_corpus"] = len(set(selected) & corpus_names) == len(set(selected))

    # How far the enrichment moved each class away from the natural corpus distribution.
    natural = man["annotation_totals"]["per_class"]
    achieved = sel["per_class"]
    n_nat, n_sel = sum(natural.values()), sum(achieved.values())
    out["enrichment"] = {
        c: {
            "natural_count": natural.get(c, 0),
            "natural_share_pct": _pct(natural.get(c, 0), n_nat),
            "selected_count": achieved.get(c, 0),
            "selected_share_pct": _pct(achieved.get(c, 0), n_sel),
            "enrichment_factor": round(
                (achieved.get(c, 0) / n_sel) / (natural.get(c, 0) / n_nat), 3
            )
            if n_nat and natural.get(c, 0)
            else None,
        }
        for c in classes
    }
    return out


def audit_processed(classes: list[str]) -> dict[str, Any]:
    """Verify the processed crops and prove no source video spans two splits."""
    out: dict[str, Any] = {"splits": {}}
    man_path = PROCESSED / "dataset_manifest.json"
    man = json.loads(man_path.read_text()) if man_path.is_file() else {}
    out["manifest_counts"] = man.get("counts", {})
    out["crop"] = man.get("crop", {})
    out["data_provenance"] = man.get("data_provenance")
    out["content_fingerprint"] = man.get("content_fingerprint")
    out["rejected"] = man.get("rejected", {})

    group_to_splits: dict[str, set[str]] = defaultdict(set)
    total = 0
    for split in SPLITS:
        meta = PROCESSED / f"{split}_meta.jsonl"
        if not meta.is_file():
            out["splits"][split] = {"exists": False}
            continue
        per_class = Counter()
        per_group = Counter()
        sample_ids: set[str] = set()
        dup = 0
        bad_geometry = 0
        n = 0
        for line in meta.read_text().splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            n += 1
            per_class[rec["class"]] += 1
            per_group[rec["group"]] += 1
            group_to_splits[rec["group"]].add(split)
            if rec["sample_id"] in sample_ids:
                dup += 1
            sample_ids.add(rec["sample_id"])
            left, top, width, height = rec["bbox_ltwh"]
            if width <= 0 or height <= 0 or left < 0 or top < 0:
                bad_geometry += 1
        total += n
        out["splits"][split] = {
            "exists": True,
            "n_crops": n,
            "class_counts": {c: per_class.get(c, 0) for c in classes},
            "n_classes_present": sum(1 for c in classes if per_class.get(c, 0) > 0),
            "classes_absent": [c for c in classes if per_class.get(c, 0) == 0],
            "n_groups": len(per_group),
            "groups": dict(sorted(per_group.items())),
            "duplicate_sample_ids": dup,
            "non_positive_or_negative_boxes": bad_geometry,
            "share_pct": {
                c: _pct(per_class.get(c, 0), n) for c in classes
            },
        }

    out["n_crops_total"] = total
    leaked = {g: sorted(s) for g, s in group_to_splits.items() if len(s) > 1}
    out["group_leakage"] = {
        "n_groups_total": len(group_to_splits),
        "leaking_groups": leaked,
        "n_leaking": len(leaked),
        "clean": not leaked,
    }
    # Cross-check the manifest against a recount from the files.
    present = [s for s in SPLITS if out["splits"].get(s, {}).get("exists")]
    out["manifest_matches_recount"] = all(
        out["manifest_counts"].get(s) == out["splits"][s]["n_crops"] for s in present
    )
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="outputs/audit/dataset_audit.json")
    ap.add_argument("--no-checksums", action="store_true", help="skip sha256 of the 2.2 GiB image archive")
    args = ap.parse_args(argv)

    classes = list(load_named("dataset")["dataset"]["classes"])
    report: dict[str, Any] = {"classes": classes}

    print("== data/raw ==")
    report["raw"] = audit_raw(classes, with_checksums=not args.no_checksums)
    coco = report["raw"].get("coco_subset", {})
    if coco:
        print(
            f"  COCO subset: {coco['parse']['n_frames']} frames, {coco['parse']['n_boxes_valid']} boxes, "
            f"categories={coco['file_categories']}"
        )
        print(
            f"  image/annotation agreement: {coco['annotated_names_present_on_disk']} matched, "
            f"{len(coco['annotated_names_missing_image'])} missing, "
            f"{coco['n_images_without_annotation']} images without annotation"
        )
        print(f"  telemetry keys: {coco['telemetry_keys']}")
    corpus = report["raw"].get("corpus", {})
    if corpus:
        p = corpus["parse"]
        print(f"  corpus: {p['n_frames']} frames, {p['n_boxes_valid']} valid boxes, {p['n_groups']} groups")
        print(f"  corpus class share %: {corpus['class_share_pct']}")
        print(f"  rejected boxes: {p['rejected_boxes']}")
        print(f"  frames with no valid box: {p['frames_without_valid_boxes']}, no size: {p['frames_without_size']}")
    if "image_archive" in report["raw"]:
        a = report["raw"]["image_archive"]
        print(f"  image archive: {a['n_members']} members, {a['uncompressed_gib']} GiB uncompressed")

    print("== data/interim ==")
    corpus_frames = report["raw"].get("corpus", {}).pop("_frames", None)
    report["interim"] = audit_interim(classes, corpus_frames)
    im = report["interim"]
    print(f"  files on disk: {im['n_files_on_disk']} ({im['total_mib']} MiB)")
    if im.get("manifest", {}).get("exists"):
        m = im["manifest"]
        print(
            f"  manifest: {m['n_selected']} selected, missing on disk {m['n_selected_missing_on_disk']}, "
            f"unexpected {m['n_on_disk_not_selected']}, unmet targets {m['unmet_targets']}"
        )
        print("  enrichment (natural% -> selected%):")
        for c in classes:
            e = im["enrichment"][c]
            print(
                f"    {c:10s} {e['natural_count']:7d} ({e['natural_share_pct']:5.2f}%) -> "
                f"{e['selected_count']:5d} ({e['selected_share_pct']:5.2f}%)"
            )

    print("== data/processed ==")
    report["processed"] = audit_processed(classes)
    pr = report["processed"]
    print(f"  total crops: {pr['n_crops_total']}  (manifest says {pr['manifest_counts']})")
    for s in SPLITS:
        d = pr["splits"].get(s, {})
        if not d.get("exists"):
            continue
        print(f"  {s:5s} n={d['n_crops']:5d} groups={d['n_groups']} classes={d['n_classes_present']}/8 "
              f"absent={d['classes_absent']} dup={d['duplicate_sample_ids']} "
              f"badbox={d['non_positive_or_negative_boxes']}")
        print(f"        {d['class_counts']}")
    gl = pr["group_leakage"]
    print(f"  GROUP LEAKAGE: clean={gl['clean']} leaking={gl['leaking_groups']}")
    print(f"  manifest matches recount: {pr['manifest_matches_recount']}")

    out = Path(args.out)
    if not out.is_absolute():
        out = REPO / out
    out.parent.mkdir(parents=True, exist_ok=True)
    # Drop non-serialisable internals before writing.
    report["raw"].get("corpus", {}).pop("_frames", None)
    out.write_text(json.dumps(report, indent=2, sort_keys=True, default=str) + "\n")
    print(f"\nwrote {out.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

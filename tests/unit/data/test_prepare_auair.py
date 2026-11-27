import copy
import json
import shutil

import numpy as np
import pytest
from PIL import Image

from uav_mlops.data.checksum import sha256_file
from uav_mlops.data.prepare_auair import PrepareError, audit_annotations, prepare_dataset
from uav_mlops.data.processed import load_dataset_manifest, load_split, verify_processed
from uav_mlops.data.splits import SplitError
from uav_mlops.testing.synthetic_auair import CLASS_APPEARANCE, make_synthetic_auair


def _meta(prepared_dir, split):
    return load_split(prepared_dir, split).meta()


def test_counts_are_consistent_with_source(prepared_dir, synthetic_raw):
    m = load_dataset_manifest(prepared_dir)
    assert sum(m["counts"].values()) + sum(m["rejected"].values()) == synthetic_raw.n_boxes
    for split, n in m["counts"].items():
        data = load_split(prepared_dir, split)
        assert len(data) == n and data.images.shape[1:] == (32, 32, 3)
        assert sum(m["class_counts_per_split"][split].values()) == n


def test_no_group_appears_in_two_splits_no_leakage(prepared_dir):
    groups_by_split = {s: {r["group"] for r in _meta(prepared_dir, s)} for s in ("train", "val", "test")}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        assert not groups_by_split[a] & groups_by_split[b]
    names_by_split = {s: {r["image_name"] for r in _meta(prepared_dir, s)} for s in ("train", "val", "test")}
    assert not names_by_split["train"] & names_by_split["test"]


def test_every_class_present_in_every_split(prepared_dir, dataset_cfg):
    m = load_dataset_manifest(prepared_dir)
    for split in ("train", "val", "test"):
        assert set(m["class_counts_per_split"][split]) == set(dataset_cfg["classes"])


def test_sample_ids_unique_and_labels_match_meta(prepared_dir, dataset_cfg):
    seen = set()
    for split in ("train", "val", "test"):
        data = load_split(prepared_dir, split)
        for row, label in zip(data.meta(), data.labels, strict=True):
            assert row["sample_id"] not in seen
            seen.add(row["sample_id"])
            assert row["class_id"] == label
            assert dataset_cfg["classes"][label] == row["class"]
            assert row["split"] == split


def _occluded_ids(synthetic_raw):
    """sample_ids whose box centre was later painted over by another synthetic box (generator draws in order)."""
    raw = json.loads(synthetic_raw.annotations_file.read_text())
    occluded = set()
    for fr in raw["annotations"]:
        boxes = fr["bbox"]
        for i, b in enumerate(boxes):
            cx, cy = b["left"] + b["width"] / 2, b["top"] + b["height"] / 2
            for later in boxes[i + 1 :]:
                if (
                    later["left"] <= cx <= later["left"] + later["width"]
                    and later["top"] <= cy <= later["top"] + later["height"]
                ):
                    occluded.add(f"{fr['image_name']}#{i}")
    return occluded


def test_crop_pixels_and_labels_are_aligned_end_to_end(prepared_dir, synthetic_raw):
    """Map each box centre into crop coordinates (using the recorded region) and check the pixel there has the
    synthetic colour of the labelled class. Proves crop geometry (incl. border shifting) and that the file's
    shuffled category order was mapped by name, for all 8 classes. Occluded boxes are skipped, not tolerated."""
    occluded = _occluded_ids(synthetic_raw)
    checked_per_class: dict[str, int] = {}
    for split in ("train", "val", "test"):
        data = load_split(prepared_dir, split)
        for i, row in enumerate(data.meta()):
            if row["sample_id"] in occluded:
                continue
            left, t, w, h = row["bbox_ltwh"]
            x0, y0, x1, y1 = row["region_xyxy"]
            u = int(((left + w / 2) - x0) / (x1 - x0) * 32)
            v = int(((t + h / 2) - y0) / (y1 - y0) * 32)
            pixel = data.images[i][min(max(v, 0), 31), min(max(u, 0), 31)].astype(int)
            expected = np.array(CLASS_APPEARANCE[row["class"]][0])
            assert np.abs(pixel - expected).max() < 45, (row["sample_id"], row["class"], pixel)
            checked_per_class[row["class"]] = checked_per_class.get(row["class"], 0) + 1
    assert len(checked_per_class) == 8 and min(checked_per_class.values()) >= 3


def test_border_boxes_are_shifted_so_region_stays_inside_image(prepared_dir):
    for split in ("train", "val", "test"):
        for row in load_split(prepared_dir, split).meta():
            x0, y0, x1, y1 = row["region_xyxy"]
            assert 0 <= x0 < x1 <= 320 and 0 <= y0 < y1 <= 180 and (x1 - x0) == (y1 - y0)


def test_manifest_contains_required_provenance(prepared_dir):
    m = load_dataset_manifest(prepared_dir)
    for key in (
        "dataset",
        "data_provenance",
        "prepared_at",
        "software_version",
        "config_hash",
        "sources",
        "class_to_id",
        "crop",
        "split",
        "files",
        "content_fingerprint",
        "category_mapping_from_file",
    ):
        assert key in m
    assert m["data_provenance"] == "SYNTHETIC"
    assert len(m["sources"]["annotations_file"]["sha256"]) == 64
    assert verify_processed(prepared_dir).ok


def test_preparation_is_deterministic(tmp_path, synthetic_raw, dataset_cfg, prepared_dir):
    out2 = tmp_path / "again"
    prepare_dataset(dataset_cfg, synthetic_raw.annotations_file, synthetic_raw.images_dir, out2)
    m1, m2 = load_dataset_manifest(prepared_dir), load_dataset_manifest(out2)
    assert m1["content_fingerprint"] == m2["content_fingerprint"]
    assert m1["files"] == m2["files"]
    assert m1["split"] == m2["split"]


def test_config_change_changes_fingerprint(tmp_path, synthetic_raw, dataset_cfg, prepared_dir):
    cfg = copy.deepcopy(dataset_cfg)
    cfg["crop"]["size"] = 48
    out = tmp_path / "other"
    prepare_dataset(cfg, synthetic_raw.annotations_file, synthetic_raw.images_dir, out)
    assert (
        load_dataset_manifest(out)["content_fingerprint"] != load_dataset_manifest(prepared_dir)["content_fingerprint"]
    )


def test_invalid_annotation_boxes_are_rejected_and_counted(tmp_path, dataset_cfg):
    info = make_synthetic_auair(tmp_path / "raw", dataset_cfg["classes"], seed=2, inject_invalid=True)
    out = tmp_path / "p"
    res = prepare_dataset(dataset_cfg, info.annotations_file, info.images_dir, out)
    assert res.rejected["non_positive_size"] == 8
    assert res.rejected["class_index_out_of_range"] == 8
    assert sum(res.counts.values()) + sum(res.rejected.values()) == info.n_boxes


def test_zip_annotations_supported(tmp_path, dataset_cfg):
    info = make_synthetic_auair(tmp_path / "raw", dataset_cfg["classes"], seed=3, as_zip=True)
    res = prepare_dataset(dataset_cfg, info.annotations_file, info.images_dir, tmp_path / "p")
    assert sum(res.counts.values()) == info.n_boxes


def test_missing_images_fail_unless_explicitly_tolerated(tmp_path, dataset_cfg):
    info = make_synthetic_auair(tmp_path / "raw", dataset_cfg["classes"], seed=4)
    victims = sorted(info.images_dir.glob("*.jpg"))[:3]
    for v in victims:
        v.unlink()
    with pytest.raises(PrepareError, match="missing"):
        prepare_dataset(dataset_cfg, info.annotations_file, info.images_dir, tmp_path / "p")
    res = prepare_dataset(
        dataset_cfg,
        info.annotations_file,
        info.images_dir,
        tmp_path / "p2",
        max_missing_image_fraction=0.5,
    )
    assert res.rejected["image_missing"] == 12  # 3 frames x 4 boxes, reported not hidden


def test_image_size_disagreeing_with_annotation_is_an_error(tmp_path, dataset_cfg):
    info = make_synthetic_auair(tmp_path / "raw", dataset_cfg["classes"], seed=5)
    victim = sorted(info.images_dir.glob("*.jpg"))[0]
    Image.new("RGB", (100, 100)).save(victim)
    with pytest.raises(PrepareError, match="annotation says"):
        prepare_dataset(dataset_cfg, info.annotations_file, info.images_dir, tmp_path / "p")


def test_ungrouped_frames_refuse_to_split(tmp_path, dataset_cfg):
    info = make_synthetic_auair(tmp_path / "raw", dataset_cfg["classes"], seed=6)
    cfg = copy.deepcopy(dataset_cfg)
    cfg["grouping"]["regex"] = r"^NOPE(\d+)"
    with pytest.raises(PrepareError, match="do not match the grouping regex"):
        prepare_dataset(cfg, info.annotations_file, info.images_dir, tmp_path / "p")


def test_infeasible_class_coverage_propagates_split_error(tmp_path, dataset_cfg):
    info = make_synthetic_auair(
        tmp_path / "raw",
        dataset_cfg["classes"],
        seed=7,
        n_videos=3,
        frames_per_video=1,
        boxes_per_frame=2,
    )
    with pytest.raises(SplitError):
        prepare_dataset(dataset_cfg, info.annotations_file, info.images_dir, tmp_path / "p")


def test_hash_images_writes_source_hashes(tmp_path, synthetic_raw, dataset_cfg):
    out, man = tmp_path / "p", tmp_path / "m"
    prepare_dataset(
        dataset_cfg,
        synthetic_raw.annotations_file,
        synthetic_raw.images_dir,
        out,
        manifests_dir=man,
        hash_images=True,
    )
    hashes = json.loads((man / "source_images.sha256.json").read_text())
    assert len(hashes) == synthetic_raw.n_frames
    sample = next(iter(hashes))
    assert hashes[sample] == sha256_file(synthetic_raw.images_dir / sample)
    assert "image_hashes_file" in load_dataset_manifest(out)["sources"]


def test_tampering_is_detected_after_preparation(tmp_path, prepared_dir):
    copy_dir = tmp_path / "copy"
    shutil.copytree(prepared_dir, copy_dir)
    assert verify_processed(copy_dir).ok
    labels = np.load(copy_dir / "train_labels.npy")
    labels[0] = (labels[0] + 1) % 8
    np.save(copy_dir / "train_labels.npy", labels)
    res = verify_processed(copy_dir)
    assert not res.ok and res.mismatched == ["train_labels.npy"]


def test_audit_annotations_reports_measured_values(synthetic_raw, dataset_cfg):
    audit = audit_annotations(dataset_cfg, synthetic_raw.annotations_file)
    assert audit["n_frames"] == synthetic_raw.n_frames
    assert audit["data_provenance"] == "SYNTHETIC"
    assert audit["matches_documented_frame_count"] is False  # synthetic != documented 32,823
    assert audit["n_groups"] == 8
    assert audit["license_block_in_file"][0]["name"].startswith("synthetic")
    assert len(audit["annotations_file_sha256"]) == 64


def test_missing_config_keys_fail_clearly(tmp_path, synthetic_raw):
    with pytest.raises(Exception, match="missing required keys"):
        prepare_dataset({"name": "x"}, synthetic_raw.annotations_file, synthetic_raw.images_dir, tmp_path)

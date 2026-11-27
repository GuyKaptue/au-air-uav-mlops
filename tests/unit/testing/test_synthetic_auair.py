import json
import zipfile

import pytest

from uav_mlops.data.annotation_parser import load_annotation_json
from uav_mlops.testing.synthetic_auair import SYNTHETIC_MARKER, make_synthetic_auair

CLASSES = ["human", "car", "truck", "van", "motorbike", "bicycle", "bus", "trailer"]


def test_output_is_labelled_synthetic_and_complete(tmp_path):
    info = make_synthetic_auair(tmp_path, CLASSES, seed=0)
    raw = json.loads(info.annotations_file.read_text())
    assert raw["info"]["description"].startswith(SYNTHETIC_MARKER)
    assert len(raw["annotations"]) == info.n_frames == 8 * 6
    assert len(list(info.images_dir.glob("*.jpg"))) == info.n_frames
    assert len(info.group_ids) == len(set(info.group_ids)) == 8


def test_generation_is_deterministic(tmp_path):
    a = make_synthetic_auair(tmp_path / "a", CLASSES, seed=9)
    b = make_synthetic_auair(tmp_path / "b", CLASSES, seed=9)
    assert a.annotations_file.read_text() == b.annotations_file.read_text()
    name = sorted(p.name for p in a.images_dir.glob("*.jpg"))[0]
    assert (a.images_dir / name).read_bytes() == (b.images_dir / name).read_bytes()


def test_category_order_is_shuffled_only_when_asked(tmp_path):
    assert make_synthetic_auair(tmp_path / "a", CLASSES, seed=0).categories_in_file != CLASSES
    assert make_synthetic_auair(tmp_path / "b", CLASSES, seed=0, shuffle_categories=False).categories_in_file == CLASSES


def test_every_video_covers_every_class(tmp_path):
    info = make_synthetic_auair(tmp_path, CLASSES, seed=0)
    raw = json.loads(info.annotations_file.read_text())
    per_video: dict[str, set[str]] = {}
    for fr in raw["annotations"]:
        per_video.setdefault(fr["image_name"][:14], set()).update(raw["categories"][b["class"]] for b in fr["bbox"])
    assert all(v == set(CLASSES) for v in per_video.values())


def test_zip_and_width_key_options(tmp_path):
    info = make_synthetic_auair(tmp_path, CLASSES, seed=0, as_zip=True, width_key="image_width")
    assert zipfile.is_zipfile(info.annotations_file)
    assert "image_width" in load_annotation_json(info.annotations_file)["annotations"][0]


def test_invalid_injection_counts(tmp_path):
    info = make_synthetic_auair(tmp_path, CLASSES, seed=0, inject_invalid=True)
    assert info.n_invalid_boxes == 16  # 2 per video


def test_unknown_class_rejected(tmp_path):
    with pytest.raises(ValueError, match="no appearance"):
        make_synthetic_auair(tmp_path, ["human", "dragon"])

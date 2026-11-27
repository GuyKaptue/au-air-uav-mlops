import json
import zipfile

import pytest

from uav_mlops.data.annotation_parser import (
    UNGROUPED,
    AnnotationSchemaError,
    build_category_mapping,
    load_annotation_json,
    parse_annotations,
)

CLASSES = ["human", "car", "truck", "van", "motorbike", "bicycle", "bus", "trailer"]
ALIASES = {"person": "human", "bike": "bicycle"}


def _raw(frames, categories=None):
    return {"categories": categories or list(CLASSES), "annotations": frames}


def _frame(name="20190101120000_000001.jpg", boxes=None, **extra):
    base = {"image_name": name, "image_width:": 1920, "image_height": 1080, "bbox": boxes or []}
    base.update(extra)
    return base


def _box(cls=0, left=10, top=10, width=20, height=30):
    return {"left": left, "top": top, "width": width, "height": height, "class": cls}


def test_basic_parse_and_report():
    raw = _raw([_frame(boxes=[_box(1), _box(0)]), _frame("20190101120000_000002.jpg", boxes=[_box(6)])])
    frames, rep = parse_annotations(raw, CLASSES, ALIASES)
    assert rep.n_frames == 2 and rep.n_boxes_in_file == 3 and rep.n_boxes_valid == 3
    assert rep.class_counts["car"] == 1 and rep.class_counts["human"] == 1 and rep.class_counts["bus"] == 1
    assert frames[0].width == 1920 and frames[0].height == 1080
    assert frames[0].group == "20190101120000"
    assert rep.n_groups == 1 and rep.frames_per_group == {"20190101120000": 2}


def test_class_mapping_is_by_name_not_position():
    shuffled = ["car", "human", "bus", "van", "truck", "bicycle", "motorbike", "trailer"]
    raw = _raw([_frame(boxes=[_box(0), _box(1), _box(2)])], categories=shuffled)
    frames, _ = parse_annotations(raw, CLASSES, ALIASES)
    assert [b.class_name for b in frames[0].boxes] == ["car", "human", "bus"]
    assert [b.class_id for b in frames[0].boxes] == [CLASSES.index(n) for n in ("car", "human", "bus")]


def test_aliases_person_and_bike():
    cats = ["Person", "car", "truck", "van", "motorbike", "Bike", "bus", "trailer"]
    mapping = build_category_mapping(cats, CLASSES, ALIASES)
    assert mapping[0] == CLASSES.index("human") and mapping[5] == CLASSES.index("bicycle")


def test_unknown_category_stops_the_run():
    with pytest.raises(AnnotationSchemaError, match="not in the configured class list"):
        build_category_mapping(["human", "spaceship"], CLASSES)


def test_two_categories_same_class_rejected():
    with pytest.raises(AnnotationSchemaError, match="same canonical class"):
        build_category_mapping(["human", "person"], CLASSES, ALIASES)


def test_category_entries_may_be_dicts():
    cats = [{"name": c} for c in CLASSES]
    frames, _ = parse_annotations(_raw([_frame(boxes=[_box(2)])], categories=cats), CLASSES)
    assert frames[0].boxes[0].class_name == "truck"


def test_width_key_variants_are_reported():
    raw = _raw([_frame()])
    _, rep = parse_annotations(raw, CLASSES)
    assert rep.key_variants_used["image_width"] == "image_width:"
    plain = _frame()
    plain["image_width"] = plain.pop("image_width:")
    _, rep2 = parse_annotations(_raw([plain]), CLASSES)
    assert rep2.key_variants_used["image_width"] == "image_width"


def test_missing_size_counted_and_none():
    f = _frame()
    del f["image_width:"]
    frames, rep = parse_annotations(_raw([f]), CLASSES)
    assert frames[0].width is None and rep.frames_without_size == 1


def test_invalid_boxes_counted_by_reason_never_dropped_silently():
    bad = [
        _box(width=0),
        _box(height=-3),
        _box(cls=99),
        _box(cls=-1),
        {"left": 1, "top": 1, "width": 5},  # missing fields
        _box(left=float("nan")),
        _box(left="3"),
        "not an object",
        _box(cls=True),
        _box(),  # valid
    ]
    frames, rep = parse_annotations(_raw([_frame(boxes=bad)]), CLASSES)
    assert rep.n_boxes_in_file == 10 and rep.n_boxes_valid == 1
    assert rep.rejected_boxes == {
        "non_positive_size": 2,
        "class_index_out_of_range": 3,
        "missing_field": 1,
        "non_finite_or_non_numeric": 2,
        "box_not_object": 1,
    }
    assert sum(rep.rejected_boxes.values()) + rep.n_boxes_valid == rep.n_boxes_in_file
    assert len(frames[0].boxes) == 1


def test_ungrouped_frames_and_duplicates_counted():
    raw = _raw([_frame("weird_name.jpg", boxes=[_box()]), _frame("weird_name.jpg"), _frame()])
    frames, rep = parse_annotations(raw, CLASSES)
    assert rep.frames_ungrouped == 2 and rep.duplicate_image_names == 1
    assert frames[0].group == UNGROUPED
    assert rep.frames_without_valid_boxes == 2


def test_telemetry_keys_preserved_verbatim():
    frames, rep = parse_annotations(_raw([_frame(**{"GPS:": {"la": 1}, "time": 5})]), CLASSES)
    assert frames[0].telemetry == {"GPS:": {"la": 1}, "time": 5}
    assert rep.telemetry_keys == ["GPS:", "time"]


@pytest.mark.parametrize(
    ("raw", "match"),
    [
        ([], "JSON object"),
        ({"annotations": []}, "categories"),
        ({"categories": CLASSES}, "No frame list"),
        ({"categories": [], "annotations": []}, "non-empty"),
        ({"categories": [3], "annotations": []}, "Unsupported category"),
        (_raw(["x"]), "not an object"),
        (_raw([{"bbox": []}]), "image name"),
        (_raw([{"image_name": "a.jpg"}]), "bbox list"),
    ],
)
def test_schema_errors(raw, match):
    with pytest.raises(AnnotationSchemaError, match=match):
        parse_annotations(raw, CLASSES)


def test_load_json_plain_zip_and_errors(tmp_path):
    data = _raw([_frame()])
    plain = tmp_path / "a.json"
    plain.write_text(json.dumps(data))
    assert load_annotation_json(plain)["categories"] == CLASSES

    z = tmp_path / "a.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("annotations.json", json.dumps(data))
    assert load_annotation_json(z)["categories"] == CLASSES

    two = tmp_path / "two.zip"
    with zipfile.ZipFile(two, "w") as zf:
        zf.writestr("a.json", "{}")
        zf.writestr("b.json", "{}")
    with pytest.raises(AnnotationSchemaError, match="exactly one"):
        load_annotation_json(two)

    bad = tmp_path / "bad.json"
    bad.write_text("{oops")
    with pytest.raises(AnnotationSchemaError, match="not valid"):
        load_annotation_json(bad)
    binary = tmp_path / "bin.json"
    binary.write_bytes(b"\xff\xfe\x00\x01garbage")
    with pytest.raises(AnnotationSchemaError):
        load_annotation_json(binary)
    with pytest.raises(FileNotFoundError):
        load_annotation_json(tmp_path / "missing.json")

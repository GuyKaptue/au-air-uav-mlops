"""Regression test: the default grouping rule must work on the file-name pattern seen in the real AU-AIR annotations."""

import re

from uav_mlops.utils.config import load_named

REAL_STYLE = [
    "frame_20190829091111_x_0001973.jpg",
    "frame_20190905091750_x_0000001.jpg",
]


def test_default_regex_groups_real_style_names_and_synthetic_names():
    rx = re.compile(load_named("dataset")["dataset"]["grouping"]["regex"])
    assert [rx.match(n).group(1) for n in REAL_STYLE] == ["20190829091111", "20190905091750"]
    assert rx.match("20190829091111_000001.jpg").group(1) == "20190829091111"  # synthetic fixture style
    assert rx.match("img_001.jpg") is None

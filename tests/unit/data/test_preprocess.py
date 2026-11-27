import numpy as np
import pytest
from PIL import Image

from uav_mlops.data.preprocess import (
    REASON_OUTSIDE,
    REASON_TOO_SMALL,
    CropSpec,
    PreprocessError,
    compute_crop_region,
    crop_and_resize,
    resize_square,
    to_model_input,
)

SPEC = CropSpec(size=32, context_margin=0.25, min_box_side_px=8, min_visible_fraction=0.6)
W, H = 400, 300


def test_centered_box_gets_square_context_region():
    region, reason = compute_crop_region(190, 140, 20, 20, W, H, SPEC)
    assert reason is None
    x0, y0, x1, y1 = region
    assert x1 - x0 == y1 - y0 == 30  # 20 * (1 + 2*0.25)
    assert (x0 + x1) / 2 == 200 and (y0 + y1) / 2 == 150


def test_region_uses_longer_side_to_keep_aspect_context():
    region, _ = compute_crop_region(100, 100, 60, 20, W, H, SPEC)
    assert region[2] - region[0] == region[3] - region[1] == 90


@pytest.mark.parametrize(
    "box",
    [(0, 0, 20, 20), (W - 20, H - 20, 20, 20), (0, H - 30, 40, 30), (W - 40, 0, 40, 30)],
)
def test_border_boxes_shift_inside_image_not_stretched(box):
    region, reason = compute_crop_region(*box, W, H, SPEC)
    assert reason is None
    x0, y0, x1, y1 = region
    assert 0 <= x0 < x1 <= W and 0 <= y0 < y1 <= H
    assert x1 - x0 == y1 - y0


def test_region_side_capped_by_image():
    region, _ = compute_crop_region(10, 10, 280, 280, W, H, SPEC)
    assert region[2] - region[0] == H


def test_box_too_small_rejected():
    assert compute_crop_region(50, 50, 5, 40, W, H, SPEC) == (None, REASON_TOO_SMALL)


def test_box_mostly_outside_rejected_and_fully_outside_rejected():
    assert compute_crop_region(-18, 50, 20, 20, W, H, SPEC) == (None, REASON_OUTSIDE)  # 10% visible
    assert compute_crop_region(-100, 50, 20, 20, W, H, SPEC) == (None, REASON_OUTSIDE)
    region, reason = compute_crop_region(-4, 50, 20, 20, W, H, SPEC)  # 80% visible
    assert reason is None and region is not None


def test_invalid_geometry_raises():
    with pytest.raises(PreprocessError):
        compute_crop_region(0, 0, 10, 10, 0, 100, SPEC)
    with pytest.raises(PreprocessError):
        compute_crop_region(0, 0, 0, 10, W, H, SPEC)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"size": 4},
        {"context_margin": -0.1},
        {"context_margin": 3},
        {"min_visible_fraction": 0},
        {"min_box_side_px": -1},
        {"resample": "magic"},
    ],
)
def test_cropspec_validation(kwargs):
    with pytest.raises(PreprocessError):
        CropSpec(**kwargs)


def test_cropspec_from_config_roundtrip():
    spec = CropSpec.from_config(SPEC.to_dict())
    assert spec == SPEC


def test_crop_and_resize_content_and_determinism():
    arr = np.zeros((H, W, 3), dtype=np.uint8)
    arr[100:140, 200:240] = (255, 0, 0)
    img = Image.fromarray(arr)
    out = crop_and_resize(img, (190, 90, 250, 150), 16)
    assert out.shape == (16, 16, 3) and out.dtype == np.uint8
    assert tuple(out[8, 8]) == (255, 0, 0)
    assert tuple(out[0, 0]) == (0, 0, 0)
    assert np.array_equal(out, crop_and_resize(img, (190, 90, 250, 150), 16))


def test_resize_square_converts_mode_and_rejects_unknown_filter():
    gray = Image.fromarray(np.full((10, 20), 128, dtype=np.uint8))
    out = resize_square(gray, 8)
    assert out.shape == (8, 8, 3)
    with pytest.raises(PreprocessError):
        resize_square(gray, 8, "magic")


def test_to_model_input_contract():
    arr = np.array([[[[0, 128, 255]]]], dtype=np.uint8)  # (1,1,1,3)
    out = to_model_input(arr)
    assert out.shape == (1, 3, 1, 1) and out.dtype == np.float32
    np.testing.assert_allclose(out[0, :, 0, 0], [0.0, 128 / 255, 1.0], rtol=1e-6)
    assert to_model_input(arr[0]).shape == (1, 3, 1, 1)  # HWC accepted


def test_to_model_input_rejects_bad_inputs():
    with pytest.raises(PreprocessError, match="uint8"):
        to_model_input(np.zeros((1, 4, 4, 3), dtype=np.float32))
    with pytest.raises(PreprocessError, match="shape"):
        to_model_input(np.zeros((4, 4), dtype=np.uint8))
    with pytest.raises(PreprocessError, match="shape"):
        to_model_input(np.zeros((1, 4, 4, 4), dtype=np.uint8))

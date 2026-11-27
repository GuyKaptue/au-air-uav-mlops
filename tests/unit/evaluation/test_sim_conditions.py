import numpy as np
import pytest

from uav_mlops.evaluation.sim_conditions import CONDITIONS, ConditionError, build_condition

RNG = np.random.default_rng(0)
IMG = RNG.integers(20, 235, (24, 24, 3), dtype=np.uint8)


@pytest.mark.parametrize("name", sorted(CONDITIONS))
def test_every_condition_is_deterministic_typed_and_shape_preserving(name):
    f = build_condition(name, {})
    a, b = f(IMG, 5), f(IMG, 5)
    assert np.array_equal(a, b) and a.dtype == np.uint8 and a.shape == IMG.shape
    assert not np.shares_memory(a, IMG)


def test_inputs_are_never_mutated():
    before = IMG.copy()
    for name in CONDITIONS:
        build_condition(name, {})(IMG, 1)
    assert np.array_equal(IMG, before)


def test_clear_is_identity():
    assert np.array_equal(build_condition("clear")(IMG, 0), IMG)


def test_low_light_scales_intensity_by_gain():
    out = build_condition("low_light", {"gain": 0.5})(IMG, 0)
    assert np.abs(out.astype(float) - IMG * 0.5).max() <= 0.5 + 1e-6  # rounding only


def test_low_contrast_shrinks_spread_but_keeps_mean():
    out = build_condition("low_contrast", {"factor": 0.5})(IMG, 0)
    assert out.std() == pytest.approx(IMG.std() * 0.5, rel=0.05)
    assert out.mean() == pytest.approx(IMG.mean(), abs=1.0)


def test_fog_matches_scattering_formula_and_lowers_contrast():
    out = build_condition("fog_haze", {"transmission": 0.6, "airlight": 200})(IMG, 0)
    expected = 0.6 * IMG + 0.4 * 200
    assert np.abs(out - expected).max() <= 0.5 + 1e-6
    assert out.std() < IMG.std()


def test_motion_blur_properties():
    assert np.array_equal(build_condition("motion_blur", {"length": 1})(IMG, 0), IMG)
    flat = np.full((16, 16, 3), 77, np.uint8)
    assert np.array_equal(build_condition("motion_blur", {"length": 9})(flat, 0), flat)  # constant stays constant
    out = build_condition("motion_blur", {"length": 7})(IMG, 0)
    assert np.abs(np.diff(out.astype(float), axis=1)).mean() < np.abs(np.diff(IMG.astype(float), axis=1)).mean()
    # horizontal blur must not mix rows: a single bright row stays confined to that row
    one_row = np.zeros((9, 9, 3), np.uint8)
    one_row[4] = 255
    blurred = build_condition("motion_blur", {"length": 5, "axis": "horizontal"})(one_row, 0)
    assert blurred[0].max() == 0 and np.array_equal(blurred[4], one_row[4])
    vert = build_condition("motion_blur", {"length": 5, "axis": "vertical"})(one_row, 0)
    assert vert[3].max() > 0


def test_motion_blur_matches_reference_box_filter():
    a = RNG.integers(0, 255, (6, 11, 3), dtype=np.uint8).astype(np.float64)
    out = build_condition("motion_blur", {"length": 3})(a.astype(np.uint8), 0).astype(float)
    padded = np.pad(a, ((0, 0), (1, 1), (0, 0)), mode="edge")
    ref = (padded[:, :-2] + padded[:, 1:-1] + padded[:, 2:]) / 3
    assert np.abs(out - ref).max() <= 0.5 + 1e-6


def test_sensor_noise_statistics_and_seed_dependence():
    flat = np.full((200, 200, 3), 128, np.uint8)
    out = build_condition("sensor_noise", {"sigma": 10.0})(flat, 3).astype(float)
    assert out.mean() == pytest.approx(128, abs=0.3) and out.std() == pytest.approx(10.0, rel=0.05)
    f = build_condition("sensor_noise", {"sigma": 10.0})
    assert not np.array_equal(f(IMG, 1), f(IMG, 2)) and np.array_equal(f(IMG, 1), f(IMG, 1))
    assert np.array_equal(build_condition("sensor_noise", {"sigma": 0.0})(IMG, 1), IMG)


@pytest.mark.parametrize(
    ("name", "params"),
    [
        ("low_light", {"gain": 0}),
        ("low_light", {"gain": 1.5}),
        ("low_contrast", {"factor": 2}),
        ("fog_haze", {"transmission": 0}),
        ("fog_haze", {"airlight": 300}),
        ("motion_blur", {"length": 0}),
        ("motion_blur", {"axis": "diagonal"}),
        ("sensor_noise", {"sigma": -1}),
        ("low_light", {"typo": 1}),
        ("hail", {}),
    ],
)
def test_invalid_parameters_fail_at_build_time(name, params):
    with pytest.raises(ConditionError):
        build_condition(name, params)


def test_input_validation():
    f = build_condition("low_light")
    with pytest.raises(ConditionError):
        f(IMG.astype(np.float32), 0)
    with pytest.raises(ConditionError):
        f(IMG[..., 0], 0)

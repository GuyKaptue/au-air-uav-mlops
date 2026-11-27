import pytest

from uav_mlops.utils.config import (
    ConfigError,
    apply_overrides,
    config_hash,
    deep_merge,
    get_path,
    load_named,
    load_yaml,
    require_keys,
)


def test_load_yaml_roundtrip(tmp_path):
    f = tmp_path / "c.yaml"
    f.write_text("a: 1\nb: {c: [1, 2]}\n", encoding="utf-8")
    assert load_yaml(f) == {"a": 1, "b": {"c": [1, 2]}}


def test_load_yaml_missing_file(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_yaml(tmp_path / "nope.yaml")


def test_load_yaml_invalid_yaml(tmp_path):
    f = tmp_path / "bad.yaml"
    f.write_text("a: [1, 2\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="Invalid YAML"):
        load_yaml(f)


def test_load_yaml_requires_mapping(tmp_path):
    f = tmp_path / "list.yaml"
    f.write_text("- 1\n- 2\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="mapping"):
        load_yaml(f)


def test_require_keys_reports_all_missing():
    with pytest.raises(ConfigError) as err:
        require_keys({"a": 1}, ["a", "b", "c"], "where")
    assert "b" in str(err.value) and "c" in str(err.value) and "'a'" not in str(err.value)


def test_get_path_default_and_error():
    cfg = {"a": {"b": 2}}
    assert get_path(cfg, "a.b") == 2
    assert get_path(cfg, "a.x", default=7) == 7
    with pytest.raises(ConfigError):
        get_path(cfg, "a.x")
    with pytest.raises(ConfigError):
        get_path(cfg, "a.b.c")  # b is not a mapping


def test_deep_merge_does_not_mutate_inputs():
    base = {"a": {"x": 1, "y": 2}, "b": 1}
    over = {"a": {"y": 3}, "c": 4}
    merged = deep_merge(base, over)
    assert merged == {"a": {"x": 1, "y": 3}, "b": 1, "c": 4}
    assert base == {"a": {"x": 1, "y": 2}, "b": 1}


def test_apply_overrides_types_and_errors():
    cfg = {"train": {"epochs": 3, "amp": False, "lr": 0.1}}
    out = apply_overrides(cfg, ["train.epochs=5", "train.amp=true", "train.lr=1e-3"])
    assert out["train"] == {"epochs": 5, "amp": True, "lr": 0.001}
    assert cfg["train"]["epochs"] == 3
    with pytest.raises(ConfigError, match="key=value"):
        apply_overrides(cfg, ["oops"])
    with pytest.raises(ConfigError, match="unknown key"):
        apply_overrides(cfg, ["train.nope=1"])
    with pytest.raises(ConfigError, match="not a mapping"):
        apply_overrides(cfg, ["train.epochs.x=1"])


def test_apply_overrides_does_not_coerce_non_numeric_strings():
    cfg = {"a": {"name": "x", "lr": 0.1}}
    out = apply_overrides(cfg, ["a.name=nan", "a.lr=2E-4"])
    assert out["a"]["name"] == "nan"  # stays a string, not float('nan')
    assert out["a"]["lr"] == 2e-4


def test_config_hash_is_order_independent_and_sensitive():
    assert config_hash({"a": 1, "b": 2}) == config_hash({"b": 2, "a": 1})
    assert config_hash({"a": 1}) != config_hash({"a": 2})
    assert len(config_hash({})) == 64


def test_repository_dataset_config_is_valid():
    cfg = load_named("dataset")["dataset"]
    require_keys(cfg, ["paths", "classes", "crop", "split", "grouping"], "dataset")
    fractions = cfg["split"]["fractions"]
    assert abs(sum(fractions.values()) - 1.0) < 1e-9
    assert len(cfg["classes"]) == len(set(cfg["classes"])) == 8

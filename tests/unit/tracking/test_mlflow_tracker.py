import pytest

from uav_mlops.tracking.mlflow_tracker import MlflowTracker, TrackingError, get_run_summary, sqlite_uri


def _tracker(tmp_path, name="run1"):
    return MlflowTracker(sqlite_uri(tmp_path / "m.db"), "exp", tmp_path / "artifacts", run_name=name)


def test_roundtrip_params_metrics_tags_artifacts(tmp_path):
    art = tmp_path / "report.json"
    art.write_text("{}")
    with _tracker(tmp_path) as t:
        t.log_params({"lr": 0.001, "model": "mobilenet"})
        t.log_metrics({"val_macro_f1": 0.5}, step=1)
        t.log_metrics({"val_macro_f1": 0.75}, step=2)
        t.set_tags({"data_provenance": "SYNTHETIC"})
        t.log_artifact(art, "reports")
        t.log_dict({"a": 1}, "extra/info.json")
        rid = t.run_id
    s = get_run_summary(t.tracking_uri, rid)
    assert s["status"] == "FINISHED"
    assert s["params"]["lr"] == "0.001" and s["params"]["model"] == "mobilenet"
    assert s["metrics"]["val_macro_f1"] == 0.75  # latest step wins
    assert s["tags"]["data_provenance"] == "SYNTHETIC"
    assert set(s["artifacts"]) == {"reports", "extra"}
    assert s["artifact_uri"].startswith((tmp_path / "artifacts").as_uri())  # honours the configured artifact root
    assert (tmp_path / "artifacts").exists()


def test_environment_metadata_recorded(tmp_path):
    with _tracker(tmp_path) as t:
        rid = t.run_id
    s = get_run_summary(t.tracking_uri, rid)
    assert s["tags"]["python"] and "pkg.numpy" in s["params"] and "pkg.torch" in s["params"]


def test_failed_run_is_marked_failed_and_exception_propagates(tmp_path):
    with pytest.raises(ZeroDivisionError), _tracker(tmp_path) as t:
        rid = t.run_id
        1 / 0  # noqa: B018
    assert get_run_summary(t.tracking_uri, rid)["status"] == "FAILED"


def test_second_run_reuses_experiment(tmp_path):
    with _tracker(tmp_path, "a") as t1:
        pass
    with _tracker(tmp_path, "b") as t2:
        pass
    assert t1.experiment_id == t2.experiment_id and t1.run_id != t2.run_id


def test_use_outside_context_is_an_error(tmp_path):
    with pytest.raises(TrackingError, match="context manager"):
        _tracker(tmp_path).log_params({"a": 1})


def test_missing_artifact_and_unknown_run(tmp_path):
    with _tracker(tmp_path) as t, pytest.raises(TrackingError, match="missing artifact"):
        t.log_artifact(tmp_path / "nope.txt")
    with pytest.raises(TrackingError, match="not found"):
        get_run_summary(t.tracking_uri, "deadbeef")


def test_long_param_values_truncated_not_rejected(tmp_path):
    with _tracker(tmp_path) as t:
        t.log_params({"big": "x" * 5000})
        rid = t.run_id
    assert len(get_run_summary(t.tracking_uri, rid)["params"]["big"]) == 500

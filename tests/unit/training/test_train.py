import json
import shutil

import numpy as np
import pytest

from uav_mlops.data.checksum import ChecksumError
from uav_mlops.tracking.base import NullTracker
from uav_mlops.tracking.mlflow_tracker import MlflowTracker, get_run_summary, sqlite_uri
from uav_mlops.training.train import run_training
from uav_mlops.training.trainer import TrainingError


@pytest.fixture()
def cfg(train_cfg):
    train_cfg.update(epochs=15, batch_size=16)
    return train_cfg


def test_report_contents_and_synthetic_labelling(prepared_dir, model_cfg, cfg, tmp_path):
    rep = run_training(cfg, model_cfg, prepared_dir, tmp_path)
    assert rep["data_provenance"] == "SYNTHETIC" and "say nothing about AU-AIR" in rep["note"]
    assert rep["test"]["n_samples"] == sum(rep["test"]["confusion_matrix"][i][j] for i in range(8) for j in range(8))
    assert 0.0 <= rep["test"]["accuracy"] <= 1.0
    on_disk = json.loads((tmp_path / "train_report.json").read_text())
    assert on_disk["best_epoch"] == rep["best_epoch"] and on_disk["config"]["model"]["name"] == model_cfg["name"]
    assert on_disk["environment"]["packages"]["torch"]


def test_test_split_is_not_used_for_model_selection(prepared_dir, model_cfg, cfg, tmp_path):
    rep = run_training(cfg, model_cfg, prepared_dir, tmp_path)
    assert rep["selection_metric"] == "val_macro_f1"
    assert all("test" not in k for row in rep["history"] for k in row)


def test_tracker_gets_lineage_params(prepared_dir, model_cfg, cfg, tmp_path):
    tracker = NullTracker()
    run_training(cfg, model_cfg, prepared_dir, tmp_path, tracker=tracker)
    for key in ("seed", "model", "dataset_config_hash", "run_config_hash", "n_parameters", "lr"):
        assert key in tracker.params
    assert tracker.tags["data_provenance"] == "SYNTHETIC" and len(tracker.tags["dataset_fingerprint"]) == 64
    assert any(a.endswith("best.pt") for a in tracker.artifacts)
    assert "test_macro_f1" in tracker.metrics[-1][1]


def test_end_to_end_with_real_mlflow_run(prepared_dir, model_cfg, cfg, tmp_path):
    with MlflowTracker(sqlite_uri(tmp_path / "m.db"), "e2e", tmp_path / "art", "t") as tracker:
        rep = run_training(cfg, model_cfg, prepared_dir, tmp_path / "out", tracker=tracker)
    s = get_run_summary(tracker.tracking_uri, rep["run_id"])
    assert s["status"] == "FINISHED" and s["tags"]["data_provenance"] == "SYNTHETIC"
    assert s["metrics"]["test_accuracy"] == pytest.approx(rep["test"]["accuracy"])
    assert {"best.pt", "train_report.json"} <= set(s["artifacts"])


def test_class_or_size_mismatch_is_refused(prepared_dir, model_cfg, cfg, tmp_path):
    with pytest.raises(TrainingError, match="num_classes"):
        run_training(cfg, {**model_cfg, "num_classes": 5}, prepared_dir, tmp_path)
    with pytest.raises(TrainingError, match="input_size"):
        run_training(cfg, {**model_cfg, "input_size": 96}, prepared_dir, tmp_path)


def test_corrupted_dataset_blocks_training(prepared_dir, model_cfg, cfg, tmp_path):
    bad = tmp_path / "bad"
    shutil.copytree(prepared_dir, bad)
    labels = np.load(bad / "train_labels.npy")
    labels[0] = (labels[0] + 1) % 8
    np.save(bad / "train_labels.npy", labels)
    with pytest.raises(ChecksumError):
        run_training(cfg, model_cfg, bad, tmp_path / "out")


def test_resume_via_entry_point(prepared_dir, model_cfg, cfg, tmp_path):
    cfg["epochs"] = 2
    run_training(cfg, model_cfg, prepared_dir, tmp_path)
    cfg["epochs"] = 4
    rep = run_training(cfg, model_cfg, prepared_dir, tmp_path, resume=True)
    assert rep["resumed_from_epoch"] == 2 and rep["epochs_run"] == 4

"""Shared pytest fixtures.

Fixtures that produce image data are SYNTHETIC (``uav_mlops.testing.synthetic_auair``); they are never presented as
AU-AIR data.
"""

from __future__ import annotations

import copy

import pytest

from uav_mlops.data.prepare_auair import prepare_dataset
from uav_mlops.testing.synthetic_auair import make_synthetic_auair
from uav_mlops.utils.config import load_named


@pytest.fixture(autouse=True)
def _isolate_root_env(monkeypatch):
    """Tests must not depend on a developer's UAV_MLOPS_ROOT."""
    monkeypatch.delenv("UAV_MLOPS_ROOT", raising=False)


@pytest.fixture(scope="session")
def dataset_cfg() -> dict:
    """Repository dataset config with a small crop size so tests stay fast.

    The synthetic generator writes 3 instances per class per group, so the production split floor
    (``min_samples_per_class_per_split``, raised to 20 for the real enriched subset) is lowered to 1 here: with a
    floor of 20 no assignment of the 8 synthetic groups can satisfy it. The production value itself is not changed —
    ``tests/unit/data/test_splits.py`` covers the floor's behaviour directly.
    """
    cfg = copy.deepcopy(load_named("dataset")["dataset"])
    cfg["crop"]["size"] = 32
    cfg["crop"]["min_box_side_px"] = 6
    cfg["split"]["min_samples_per_class_per_split"] = 1
    return cfg


@pytest.fixture(scope="session")
def synthetic_raw(tmp_path_factory, dataset_cfg):
    root = tmp_path_factory.mktemp("synthetic_raw")
    return make_synthetic_auair(root, dataset_cfg["classes"], seed=1)


@pytest.fixture(scope="session")
def prepared_dir(tmp_path_factory, synthetic_raw, dataset_cfg):
    """A processed dataset built from SYNTHETIC raw data. Treat as read-only; copy before mutating."""
    out = tmp_path_factory.mktemp("processed")
    prepare_dataset(dataset_cfg, synthetic_raw.annotations_file, synthetic_raw.images_dir, out)
    return out


@pytest.fixture(scope="session")
def model_cfg(dataset_cfg) -> dict:
    cfg = copy.deepcopy(load_named("model")["model"])
    cfg["input_size"] = dataset_cfg["crop"]["size"]
    return cfg


@pytest.fixture()
def train_cfg() -> dict:
    cfg = copy.deepcopy(load_named("train")["train"])
    cfg.update(epochs=3, batch_size=32, device="cpu")
    cfg["early_stopping"] = {"metric": "val_macro_f1", "patience": 0, "min_delta": 0.0}
    cfg["mlflow"]["enabled"] = False
    return cfg


@pytest.fixture(scope="session")
def trained_ckpt(tmp_path_factory, prepared_dir, model_cfg):
    """A checkpoint trained on SYNTHETIC data (enough steps for eval-mode BatchNorm to settle)."""
    from uav_mlops.training.train import run_training

    cfg = copy.deepcopy(load_named("train")["train"])
    cfg.update(epochs=15, batch_size=16, device="cpu")
    cfg["early_stopping"] = {"metric": "val_macro_f1", "patience": 0, "min_delta": 0.0}
    out = tmp_path_factory.mktemp("trained")
    report = run_training(cfg, model_cfg, prepared_dir, out)
    return {"path": out / "best.pt", "report": report, "dir": out}


@pytest.fixture(scope="session")
def onnx_fp32(tmp_path_factory, trained_ckpt, model_cfg):
    from uav_mlops.export.export_onnx import export_to_onnx, load_model_from_checkpoint

    model, _ = load_model_from_checkpoint(trained_ckpt["path"])
    path = tmp_path_factory.mktemp("onnx") / "model.onnx"
    record = export_to_onnx(model, path, model_cfg["input_size"])
    return {"path": path, "record": record, "model": model}


@pytest.fixture(scope="session")
def served_model(onnx_fp32, prepared_dir, model_cfg):
    """The FP32 ONNX file plus its metadata sidecar (SYNTHETIC provenance)."""
    from uav_mlops.data.processed import load_dataset_manifest
    from uav_mlops.serving.inference import write_model_meta

    man = load_dataset_manifest(prepared_dir)
    write_model_meta(
        onnx_fp32["path"], man["class_names"], model_cfg["input_size"], man["crop"]["resample"], man["data_provenance"]
    )
    return onnx_fp32["path"]

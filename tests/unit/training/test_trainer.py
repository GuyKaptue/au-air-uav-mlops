import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from uav_mlops.data.dataset import CropArrayDataset
from uav_mlops.data.processed import load_split
from uav_mlops.models.model_factory import build_model
from uav_mlops.tracking.base import NullTracker
from uav_mlops.training.checkpoint import load_checkpoint
from uav_mlops.training.trainer import (
    VALIDATION_NOT_REPRESENTATIVE,
    TrainingError,
    build_optimizer,
    build_scheduler,
    evaluate,
    fit,
    inverse_frequency_weights,
    predict,
    validate_split_adequacy,
)
from uav_mlops.utils.reproducibility import seed_everything

CPU = torch.device("cpu")


def _loaders(prepared_dir, bs=32):
    mk = lambda s, aug=False: CropArrayDataset(load_split(prepared_dir, s), augment=aug)  # noqa: E731
    return (
        DataLoader(mk("train", True), batch_size=bs, shuffle=True, generator=torch.Generator().manual_seed(0)),
        DataLoader(mk("val"), batch_size=bs),
    )


def _fit(prepared_dir, model_cfg, train_cfg, out, **kw):
    seed_everything(0)
    tl, vl = _loaders(prepared_dir, bs=train_cfg["batch_size"])
    names = load_split(prepared_dir, "val").class_names
    return fit(build_model(model_cfg), tl, vl, names, train_cfg, out, model_cfg, CPU, **kw), names


def test_training_reduces_loss_and_beats_chance_on_separable_synthetic_data(
    prepared_dir, model_cfg, train_cfg, tmp_path
):
    train_cfg.update(epochs=15, batch_size=16)  # >=100 optimizer steps so BatchNorm statistics can settle
    res, _ = _fit(prepared_dir, model_cfg, train_cfg, tmp_path)
    losses = [h["train_loss"] for h in res.history]
    assert losses[-1] < losses[0]
    assert res.best_metric > 1 / 8  # chance level for 8 balanced classes (SYNTHETIC data)
    assert res.epochs_run == 15 and not res.stopped_early
    assert res.best_checkpoint.is_file() and res.last_checkpoint.is_file()


def test_best_checkpoint_corresponds_to_best_epoch(prepared_dir, model_cfg, train_cfg, tmp_path):
    res, names = _fit(prepared_dir, model_cfg, train_cfg, tmp_path)
    best_row = max(res.history, key=lambda r: r["val_macro_f1"])
    assert res.best_epoch == int(best_row["epoch"])
    st = load_checkpoint(res.best_checkpoint)
    assert st["epoch"] == res.best_epoch and st["class_names"] == names
    model = build_model(model_cfg)
    model.load_state_dict(st["model_state"])
    _, vl = _loaders(prepared_dir)
    assert evaluate(model, vl, CPU, names)["macro_f1"] == pytest.approx(best_row["val_macro_f1"], abs=1e-6)


def test_early_stopping_triggers_when_nothing_improves(prepared_dir, model_cfg, train_cfg, tmp_path):
    train_cfg["epochs"] = 10
    train_cfg["optimizer"]["lr"] = 0.0  # no weight updates
    train_cfg["scheduler"] = {"name": "none"}
    train_cfg["early_stopping"] = {"metric": "val_macro_f1", "patience": 2, "min_delta": 0.0}
    res, _ = _fit(prepared_dir, model_cfg, train_cfg, tmp_path)
    # lr=0 freezes the WEIGHTS, not the model's function: BatchNorm running statistics are buffers that the forward
    # pass keeps updating, so eval-mode macro-F1 can still improve for the first few epochs while they converge. The
    # contract under test is therefore the stopping rule itself -- fire `patience` epochs after the last improvement
    # and stop before the epoch budget is exhausted -- not a hard-coded epoch number.
    assert res.stopped_early
    assert res.epochs_run == res.best_epoch + 2  # patience=2
    assert res.epochs_run < train_cfg["epochs"]



def test_resume_continues_from_saved_epoch(prepared_dir, model_cfg, train_cfg, tmp_path):
    train_cfg["epochs"] = 2
    first, _ = _fit(prepared_dir, model_cfg, train_cfg, tmp_path)
    train_cfg["epochs"] = 4
    second, _ = _fit(prepared_dir, model_cfg, train_cfg, tmp_path, resume=True)
    assert second.resumed_from_epoch == 2 and second.epochs_run == 4
    assert second.history[:2] == first.history  # earlier history preserved, not recomputed
    assert [h["epoch"] for h in second.history] == [1.0, 2.0, 3.0, 4.0]


def test_resume_without_checkpoint_starts_fresh(prepared_dir, model_cfg, train_cfg, tmp_path):
    res, _ = _fit(prepared_dir, model_cfg, train_cfg, tmp_path, resume=True)
    assert res.resumed_from_epoch == 0 and res.epochs_run == 3


def test_tracker_receives_per_epoch_metrics(prepared_dir, model_cfg, train_cfg, tmp_path):
    tracker = NullTracker()
    _fit(prepared_dir, model_cfg, train_cfg, tmp_path, tracker=tracker)
    assert [s for s, _ in tracker.metrics] == [1, 2, 3]
    assert {"train_loss", "val_macro_f1", "val_loss", "lr"} <= set(tracker.metrics[0][1])


def test_non_finite_loss_aborts(prepared_dir, model_cfg, train_cfg, tmp_path):
    bad = torch.full((8,), float("nan"))
    with pytest.raises(TrainingError, match="Non-finite"):
        _fit(prepared_dir, model_cfg, train_cfg, tmp_path, loss_weights=bad)


def test_same_seed_gives_identical_history(prepared_dir, model_cfg, train_cfg, tmp_path):
    a, _ = _fit(prepared_dir, model_cfg, train_cfg, tmp_path / "a")
    b, _ = _fit(prepared_dir, model_cfg, train_cfg, tmp_path / "b")
    assert [h["train_loss"] for h in a.history] == [h["train_loss"] for h in b.history]


def test_inverse_frequency_weights():
    w = inverse_frequency_weights(np.array([0, 0, 0, 1]), 3)
    assert w.tolist() == pytest.approx([4 / (2 * 3), 4 / (2 * 1), 0.0])  # absent class -> 0


def test_predict_shapes_and_argmax(prepared_dir, model_cfg):
    _, vl = _loaders(prepared_dir)
    yt, yp, logits = predict(build_model(model_cfg), vl, CPU)
    assert yt.shape == yp.shape == (logits.shape[0],) and logits.shape[1] == 8
    assert np.array_equal(yp, logits.argmax(1))


def test_builders_reject_unknown_names(model_cfg):
    m = build_model(model_cfg)
    with pytest.raises(TrainingError):
        build_optimizer(m, {"name": "lion", "lr": 0.1})
    opt = build_optimizer(m, {"name": "sgd", "lr": 0.1})
    with pytest.raises(TrainingError):
        build_scheduler(opt, {"name": "triangle"}, 3)
    assert build_scheduler(opt, {"name": "none"}, 3) is None


def test_eval_mode_matches_batch_statistics_regression(prepared_dir, model_cfg, train_cfg, tmp_path):
    """Regression: with MobileNetV3's stock BN momentum (0.01) eval-mode macro-F1 stayed ~0.03 while the same
    weights classified 92% correctly with batch statistics. Eval mode must now track train-mode behaviour."""
    train_cfg.update(epochs=15, batch_size=16)
    res, names = _fit(prepared_dir, model_cfg, train_cfg, tmp_path)
    model = build_model(model_cfg)
    model.load_state_dict(load_checkpoint(res.best_checkpoint)["model_state"])
    _, vl = _loaders(prepared_dir)
    eval_mode_f1 = evaluate(model, vl, CPU, names)["macro_f1"]
    assert eval_mode_f1 > 0.5, eval_mode_f1


def test_eval_mode_is_usable_from_the_first_epoch(prepared_dir, model_cfg, train_cfg, tmp_path):
    """Regression for the defect that killed short runs: early stopping read a metric that was not yet meaningful.

    BatchNorm's running statistics are an exponential moving average of the batches seen, so with momentum=0.1 a
    layer needs ~1/momentum optimiser steps before eval mode sees anything close to the real distribution. Measured
    on this fixture with an otherwise identical run: eval mode predicted ONE class for every validation sample for
    the first six epochs (macro-F1 0.0278) while the same weights scored 0.76-0.86 with current-batch statistics.
    `early_stopping: {patience: 5}` therefore terminated the run at epoch 6, i.e. before the model was ever given a
    chance. With the cumulative average (the project default) the statistics are exact after one epoch.

    The assertion is on the degenerate-predictor signature rather than a tight F1 floor: a model that outputs one
    class for everything cannot be selected, ranked, or compared, whatever its score happens to be.
    """
    train_cfg.update(epochs=1, batch_size=16)
    res, names = _fit(prepared_dir, model_cfg, train_cfg, tmp_path)
    model = build_model(model_cfg)
    model.load_state_dict(load_checkpoint(res.best_checkpoint)["model_state"])
    _, vl = _loaders(prepared_dir)
    y_true, y_pred, _ = predict(model, vl, CPU)
    distinct = len(set(y_pred.tolist()))
    assert distinct > 1, f"eval mode collapsed to a constant predictor after 1 epoch (macro-F1 {res.best_metric})"
    assert res.best_metric > 0.25, res.best_metric
    assert len(set(y_true.tolist())) == len(names)  # the val split does contain every class



def test_validate_split_adequacy_reports_missing_and_thin_classes():
    names = ["a", "b", "c", "d"]
    per_class = {
        "a": {"support": 5},
        "b": {"support": 0},
        "c": {"support": 1},
        "d": {"support": 0},
    }
    rep = validate_split_adequacy(names, "val", per_class, min_samples_per_class=2)
    assert rep["adequate"] is False
    assert rep["status"] == VALIDATION_NOT_REPRESENTATIVE
    assert set(rep["missing_classes"]) == {"b", "d"}
    assert set(rep["thin_classes"]) == {"c"}
    assert "val" in rep["reason"]


def test_validate_split_adequacy_adequate_when_all_present():
    names = ["a", "b", "c", "d"]
    per_class = {n: {"support": 3} for n in names}
    rep = validate_split_adequacy(names, "train", per_class, min_samples_per_class=1)
    assert rep["adequate"] is True
    assert rep["status"] == "adequate"
    assert rep["missing_classes"] == []
    assert rep["thin_classes"] == []

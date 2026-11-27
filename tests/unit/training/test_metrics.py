import numpy as np
import pytest
from sklearn import metrics as skm

from uav_mlops.training.metrics import MetricsError, classification_metrics, confusion_matrix

NAMES = ["a", "b", "c", "d"]


def test_matches_sklearn_on_random_labels():
    rng = np.random.default_rng(0)
    yt = rng.integers(0, 4, 500)
    yp = np.where(rng.random(500) < 0.6, yt, rng.integers(0, 4, 500))
    m = classification_metrics(yt, yp, NAMES)
    p, r, f, _ = skm.precision_recall_fscore_support(yt, yp, labels=range(4), zero_division=0)
    np.testing.assert_allclose([m["per_class"][n]["precision"] for n in NAMES], p)
    np.testing.assert_allclose([m["per_class"][n]["recall"] for n in NAMES], r)
    np.testing.assert_allclose([m["per_class"][n]["f1"] for n in NAMES], f)
    assert m["accuracy"] == pytest.approx(skm.accuracy_score(yt, yp))
    assert m["macro_f1"] == pytest.approx(skm.f1_score(yt, yp, average="macro"))
    assert m["weighted_f1"] == pytest.approx(skm.f1_score(yt, yp, average="weighted"))
    np.testing.assert_array_equal(m["confusion_matrix"], skm.confusion_matrix(yt, yp, labels=range(4)))


def test_perfect_prediction():
    y = np.array([0, 1, 2, 3, 3])
    m = classification_metrics(y, y, NAMES)
    assert m["accuracy"] == m["macro_f1"] == 1.0 and m["classes_without_support"] == []


def test_class_without_support_is_excluded_from_macro_but_reported():
    yt, yp = np.array([0, 0, 1, 1]), np.array([0, 1, 1, 1])
    m = classification_metrics(yt, yp, NAMES)
    assert m["classes_without_support"] == ["c", "d"]
    assert m["per_class"]["c"]["support"] == 0
    assert m["macro_f1"] == pytest.approx(skm.f1_score(yt, yp, labels=[0, 1], average="macro"))


def test_never_predicted_class_gets_zero_not_nan():
    m = classification_metrics(np.array([0, 1, 1]), np.array([0, 0, 0]), NAMES)
    assert m["per_class"]["b"]["precision"] == 0.0 and np.isfinite(m["macro_f1"])


def test_confusion_matrix_orientation_rows_true_cols_pred():
    cm = confusion_matrix(np.array([0, 0, 1]), np.array([1, 1, 1]), 2)
    assert cm.tolist() == [[0, 2], [0, 1]]


@pytest.mark.parametrize(
    ("yt", "yp"),
    [([0, 1], [0]), ([], []), ([0, 4], [0, 1]), ([0, 1], [0, -1]), ([[0, 1]], [[0, 1]])],
)
def test_invalid_inputs(yt, yp):
    with pytest.raises(MetricsError):
        confusion_matrix(np.array(yt), np.array(yp), 4)

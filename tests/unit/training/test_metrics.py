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


def test_macro_f1_supported_vs_all_configured_classes():
    # Only classes 0 and 1 have support; classes 2 and 3 are absent.
    yt = np.array([0, 0, 1, 1])
    yp = np.array([0, 1, 1, 1])
    m = classification_metrics(yt, yp, NAMES)
    # Supported-classes policy matches sklearn on labels present in y_true.
    assert m["macro_f1_supported_classes"] == pytest.approx(
        skm.f1_score(yt, yp, labels=[0, 1], average="macro")
    )
    # All-configured policy assigns 0.0 to the two absent classes -> mean over all four.
    assert m["macro_f1_all_configured_classes"] == pytest.approx(
        skm.f1_score(yt, yp, labels=range(4), average="macro", zero_division=0)
    )
    assert m["classes_without_support"] == ["c", "d"]
    assert m["per_class"]["c"]["support"] == 0 and m["per_class"]["c"]["f1"] == 0.0
    assert m["per_class"]["d"]["support"] == 0 and m["per_class"]["d"]["f1"] == 0.0


def test_macro_f1_all_configured_reports_zero_for_absent_not_nan():
    yt = np.array([0, 1, 1])
    yp = np.array([0, 0, 0])
    m = classification_metrics(yt, yp, NAMES)
    # Confusion: (true 0, pred 0)=1, (true 1, pred 0)=2.
    # Class 0: precision=1/3, recall=1/1=1, f1=0.5. Class 1: precision=0, recall=0, f1=0.
    # Classes 2,3 absent: f1=0.
    assert m["macro_f1_supported_classes"] == pytest.approx(0.25)  # (0.5+0)/2
    assert m["macro_f1_all_configured_classes"] == pytest.approx(0.125)  # (0.5+0+0+0)/4
    assert np.isfinite(m["macro_f1_all_configured_classes"])
    assert m["macro_precision_all_configured_classes"] == pytest.approx(1 / 12)  # (1/3+0+0+0)/4
    assert m["macro_recall_all_configured_classes"] == pytest.approx(0.25)  # (1+0+0+0)/4


def test_all_classes_present_policies_agree():
    yt = np.array([0, 1, 2, 3])
    yp = np.array([0, 1, 2, 3])
    m = classification_metrics(yt, yp, NAMES)
    assert m["macro_f1_supported_classes"] == m["macro_f1_all_configured_classes"] == 1.0
    assert m["macro_precision_supported_classes"] == m["macro_precision_all_configured_classes"] == 1.0
    assert m["macro_recall_supported_classes"] == m["macro_recall_all_configured_classes"] == 1.0


def test_no_support_at_all_is_zero_not_nan():
    yt = np.array([0, 0])
    yp = np.array([0, 0])
    m = classification_metrics(yt, yp, NAMES)
    # Class 0 has support (f1=1); classes 1-3 are absent.
    assert m["macro_f1_supported_classes"] == pytest.approx(1.0)
    assert m["macro_f1_all_configured_classes"] == pytest.approx(0.25)
    assert m["classes_without_support"] == ["b", "c", "d"]

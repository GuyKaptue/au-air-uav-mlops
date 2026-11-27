"""Classification metrics implemented directly on a confusion matrix (NumPy only).

Definitions (rows = true class, columns = predicted class): precision_k = TP_k / (TP_k + FP_k),
recall_k = TP_k / (TP_k + FN_k), F1_k = 2PR/(P+R). A class with zero denominator gets 0.0 (sklearn's
``zero_division=0`` convention) and is flagged via ``support``.
"""

from __future__ import annotations

from typing import Any

import numpy as np


class MetricsError(ValueError):
    """Invalid inputs to a metric computation."""


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    yt, yp = np.asarray(y_true), np.asarray(y_pred)
    if yt.shape != yp.shape or yt.ndim != 1:
        raise MetricsError(f"y_true and y_pred must be 1-D and equal length, got {yt.shape} and {yp.shape}")
    if yt.size == 0:
        raise MetricsError("empty inputs")
    for name, arr in (("y_true", yt), ("y_pred", yp)):
        if arr.min() < 0 or arr.max() >= n_classes:
            raise MetricsError(f"{name} contains labels outside [0, {n_classes - 1}]")
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(cm, (yt.astype(np.int64), yp.astype(np.int64)), 1)
    return cm


def _safe_div(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    out = np.zeros_like(num, dtype=np.float64)
    np.divide(num, den, out=out, where=den > 0)
    return out


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, class_names: list[str]) -> dict[str, Any]:
    n = len(class_names)
    cm = confusion_matrix(y_true, y_pred, n)
    tp = np.diag(cm).astype(np.float64)
    support = cm.sum(axis=1).astype(np.float64)
    pred_count = cm.sum(axis=0).astype(np.float64)
    precision = _safe_div(tp, pred_count)
    recall = _safe_div(tp, support)
    f1 = _safe_div(2 * precision * recall, precision + recall)
    present = support > 0
    total = support.sum()
    # Two documented averaging policies:
    #   * _supported_classes : mean over classes with ground-truth support > 0 (the historical behavior,
    #     matches sklearn average="macro" restricted to labels present in y_true).
    #   * _all_configured_classes : mean over ALL configured classes, assigning 0.0 to any class with
    #     zero support so an absent class is never silently rewarded.
    macro_precision_supported = float(precision[present].mean()) if present.any() else 0.0
    macro_recall_supported = float(recall[present].mean()) if present.any() else 0.0
    macro_f1_supported = float(f1[present].mean()) if present.any() else 0.0
    macro_precision_all = float(precision.mean())
    macro_recall_all = float(recall.mean())
    macro_f1_all = float(f1.mean())
    return {
        "accuracy": float(tp.sum() / total),
        # Backward-compatible aliases: the historical macro metrics use the supported-classes policy.
        "macro_precision": macro_precision_supported,
        "macro_recall": macro_recall_supported,
        "macro_f1": macro_f1_supported,
        # Explicitly named averaging policies.
        "macro_precision_supported_classes": macro_precision_supported,
        "macro_recall_supported_classes": macro_recall_supported,
        "macro_f1_supported_classes": macro_f1_supported,
        "macro_precision_all_configured_classes": macro_precision_all,
        "macro_recall_all_configured_classes": macro_recall_all,
        "macro_f1_all_configured_classes": macro_f1_all,
        "weighted_f1": float((f1 * support).sum() / total),
        "n_samples": int(total),
        "classes_without_support": [class_names[i] for i in np.flatnonzero(~present)],
        "per_class": {
            class_names[i]: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i in range(n)
        },
        "confusion_matrix": cm.tolist(),
        "class_names": list(class_names),
    }

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from uav_mlops.data.dataset import CropArrayDataset
from uav_mlops.data.processed import load_split
from uav_mlops.evaluation.evaluator import evaluate_session, predict_onnx
from uav_mlops.export.parity import make_session
from uav_mlops.training.trainer import evaluate


def test_onnx_evaluation_matches_pytorch_evaluation(onnx_fp32, prepared_dir):
    val = load_split(prepared_dir, "val")
    onnx_m = evaluate_session(make_session(onnx_fp32["path"]), val.images, val.labels, val.class_names)
    torch_m = evaluate(
        onnx_fp32["model"], DataLoader(CropArrayDataset(val), batch_size=16), torch.device("cpu"), val.class_names
    )
    assert onnx_m["confusion_matrix"] == torch_m["confusion_matrix"]
    assert onnx_m["macro_f1"] == pytest.approx(torch_m["macro_f1"])


def test_batching_does_not_change_predictions_or_perturbation(onnx_fp32, prepared_dir):
    val = load_split(prepared_dir, "val")
    sess = make_session(onnx_fp32["path"])
    seen = []

    def perturb(a, seed):
        seen.append(seed)
        return np.clip(a.astype(np.int16) + (seed % 7), 0, 255).astype(np.uint8)

    a = predict_onnx(sess, val.images, batch_size=5, perturb=perturb, seed=10)
    assert seen == list(range(10, 10 + len(val)))
    seen.clear()
    b = predict_onnx(sess, val.images, batch_size=len(val), perturb=perturb, seed=10)
    assert seen == list(range(10, 10 + len(val)))
    np.testing.assert_allclose(a, b, atol=1e-4)

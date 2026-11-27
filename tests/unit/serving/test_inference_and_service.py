import io
import json
import subprocess
import sys

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from uav_mlops.data.processed import load_split
from uav_mlops.evaluation.evaluator import predict_onnx
from uav_mlops.export.parity import make_session
from uav_mlops.serving.inference import (
    InvalidImageError,
    ModelLoadError,
    OnnxClassifier,
    meta_path,
    softmax,
    write_model_meta,
)
from uav_mlops.serving.service import create_app


def _png(arr) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture()
def client(served_model):
    with TestClient(create_app(served_model)) as c:
        yield c


def test_service_prediction_equals_offline_evaluation_pipeline(client, served_model, prepared_dir):
    """Serving contract test: PNG (lossless) crop -> /predict must give the same probabilities as the offline
    evaluator on the same array, i.e. training, evaluation and serving share one preprocessing path."""
    val = load_split(prepared_dir, "val")
    logits = predict_onnx(make_session(served_model), val.images[:6])
    for i in range(6):
        r = client.post("/predict", files={"file": ("c.png", _png(np.array(val.images[i])), "image/png")})
        assert r.status_code == 200
        body = r.json()
        expected = softmax(logits[i].astype(np.float64))
        got = np.array([body["probabilities"][c] for c in val.class_names])
        np.testing.assert_allclose(got, expected, atol=1e-5)
        assert (
            body["class_id"] == int(expected.argmax()) and body["predicted_class"] == val.class_names[body["class_id"]]
        )
        assert sum(body["probabilities"].values()) == pytest.approx(1.0)
        assert body["inference_ms"] > 0 and len(body["model_sha256"]) == 64


def test_different_inputs_give_different_outputs_not_hardcoded(client, prepared_dir):
    val = load_split(prepared_dir, "val")
    seen = {
        client.post("/predict", files={"file": ("c.png", _png(np.array(val.images[i])), "image/png")}).json()[
            "predicted_class"
        ]
        for i in range(len(val))
    }
    assert len(seen) > 3  # many distinct classes predicted across a class-balanced set


def test_resizes_arbitrary_input_size(client):
    big = np.random.default_rng(0).integers(0, 255, (200, 120, 3), dtype=np.uint8)
    assert client.post("/predict", files={"file": ("a.png", _png(big), "image/png")}).status_code == 200


def test_health_ready_info(client, served_model):
    assert client.get("/healthz").json() == {"status": "alive"}
    assert client.get("/readyz").json() == {"status": "ready"}
    info = client.get("/info").json()
    assert info["input_size"] == 32 and len(info["class_names"]) == 8 and info["data_provenance"] == "SYNTHETIC"


@pytest.mark.parametrize(
    ("payload", "status"),
    [(b"", 400), (b"not an image", 400), (b"\x89PNG\r\n\x1a\ntruncated", 400)],
)
def test_invalid_uploads_are_rejected_not_crashing(client, payload, status):
    assert client.post("/predict", files={"file": ("x.png", payload, "image/png")}).status_code == status
    assert client.get("/healthz").status_code == 200  # still alive afterwards


def test_missing_file_field_is_422(client):
    assert client.post("/predict").status_code == 422


def test_oversized_upload_and_oversized_image(served_model):
    with TestClient(create_app(served_model, max_upload_bytes=1000)) as c:
        noisy = np.random.default_rng(1).integers(0, 255, (64, 64, 3), dtype=np.uint8)
        assert c.post("/predict", files={"file": ("a.png", _png(noisy), "image/png")}).status_code == 413
    with TestClient(create_app(served_model, max_image_side_px=16)) as c:
        r = c.post("/predict", files={"file": ("a.png", _png(np.zeros((64, 64, 3), np.uint8)), "image/png")})
        assert r.status_code == 400 and "exceeds limit" in r.json()["detail"]


def test_not_ready_without_model_but_alive(tmp_path):
    with TestClient(create_app(tmp_path / "missing.onnx")) as c:
        assert c.get("/healthz").status_code == 200
        r = c.get("/readyz")
        assert r.status_code == 503 and "not found" in r.json()["detail"]
        assert c.post("/predict", files={"file": ("a.png", b"x", "image/png")}).status_code == 503
        assert c.get("/info").status_code == 503


def test_env_var_selects_model(served_model, monkeypatch):
    monkeypatch.setenv("UAV_MODEL_PATH", str(served_model))
    with TestClient(create_app()) as c:
        assert c.get("/readyz").status_code == 200
    monkeypatch.delenv("UAV_MODEL_PATH")
    with TestClient(create_app()) as c:
        assert c.get("/readyz").status_code == 503


def test_hash_mismatch_is_refused_at_startup(served_model, tmp_path):
    """The recorded hash no longer matches the file (equivalent to a swapped/modified model)."""
    import shutil

    bad = tmp_path / "m.onnx"
    shutil.copy(served_model, bad)
    meta = json.loads(meta_path(served_model).read_text())
    meta["sha256"] = "0" * 64
    meta_path(bad).write_text(json.dumps(meta))
    with pytest.raises(ModelLoadError, match="does not match"):
        OnnxClassifier(bad)
    with TestClient(create_app(bad)) as c:
        assert c.get("/readyz").status_code == 503
    assert OnnxClassifier(bad, verify_hash=False).input_size == 32  # explicit opt-out only


def test_corrupted_model_bytes_are_refused(served_model, tmp_path):
    import shutil

    bad = tmp_path / "m.onnx"
    shutil.copy(served_model, bad)
    shutil.copy(meta_path(served_model), meta_path(bad))
    with bad.open("ab") as fh:
        fh.write(b"0")
    with pytest.raises(ModelLoadError, match="does not match"):
        OnnxClassifier(bad)


def test_metadata_errors(served_model, tmp_path):
    import shutil

    m = tmp_path / "m.onnx"
    shutil.copy(served_model, m)
    with pytest.raises(ModelLoadError, match="metadata not found"):
        OnnxClassifier(m)
    meta_path(m).write_text("{oops")
    with pytest.raises(ModelLoadError, match="not valid JSON"):
        OnnxClassifier(m)
    meta = json.loads(meta_path(served_model).read_text())
    del meta["class_names"]
    meta_path(m).write_text(json.dumps(meta))
    with pytest.raises(ModelLoadError, match="class_names"):
        OnnxClassifier(m)
    write_model_meta(m, ["a", "b"], 32, "bilinear", "SYNTHETIC")  # wrong class count for an 8-output model
    with pytest.raises(ModelLoadError, match="outputs"):
        OnnxClassifier(m)
    with pytest.raises(ModelLoadError, match="not found"):
        OnnxClassifier(tmp_path / "none.onnx")


def test_garbage_model_file_rejected(tmp_path):
    g = tmp_path / "g.onnx"
    g.write_bytes(b"garbage")
    write_model_meta(g, ["a"], 32, "bilinear", "SYNTHETIC")
    with pytest.raises(ModelLoadError, match="cannot load"):
        OnnxClassifier(g)


def test_decode_errors(served_model):
    clf = OnnxClassifier(served_model)
    with pytest.raises(InvalidImageError, match="empty"):
        clf.decode(b"")


def test_softmax_is_stable_and_normalised():
    p = softmax(np.array([[1000.0, 1001.0, 999.0]]))
    assert np.isfinite(p).all() and p.sum() == pytest.approx(1.0) and p.argmax() == 1


def test_model_is_loaded_once_not_per_request(served_model):
    app = create_app(served_model)
    with TestClient(app) as c:
        first = app.state.model
        c.post("/predict", files={"file": ("a.png", _png(np.zeros((32, 32, 3), np.uint8)), "image/png")})
        assert app.state.model is first


def test_serving_does_not_import_pytorch():
    code = (
        "import sys; sys.modules['torch']=None; sys.modules['torchvision']=None; "
        "import uav_mlops.serving.service as s; print('ok')"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert out.returncode == 0 and "ok" in out.stdout, out.stderr[-400:]

"""Smoke test of the real service as a separate uvicorn process over HTTP (what the container CMD runs)."""

import io
import json
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

import numpy as np
from PIL import Image

from uav_mlops.data.processed import load_split


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _get(url, timeout=2):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def _start(model_path, port):
    env = {"UAV_MODEL_PATH": str(model_path), "PATH": "/usr/bin:/bin"}
    return subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "uav_mlops.serving.service:app_from_env",
            "--factory",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--log-level",
            "warning",
        ],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )


def _wait(port, proc, want=200, secs=30):
    end = time.time() + secs
    while time.time() < end:
        if proc.poll() is not None:
            raise AssertionError(proc.stdout.read().decode()[-500:])
        try:
            if _get(f"http://127.0.0.1:{port}/readyz")[0] == want:
                return
        except (urllib.error.URLError, ConnectionError, OSError):
            pass
        time.sleep(0.3)
    raise AssertionError("service did not reach expected readiness")


def test_real_process_serves_real_inference(served_model, prepared_dir):
    port = _free_port()
    proc = _start(served_model, port)
    try:
        _wait(port, proc)
        assert _get(f"http://127.0.0.1:{port}/healthz") == (200, {"status": "alive"})
        val = load_split(prepared_dir, "val")
        buf = io.BytesIO()
        Image.fromarray(np.array(val.images[0])).save(buf, format="PNG")
        boundary = "----x"
        body = (
            (
                f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="c.png"\r\n'
                f"Content-Type: image/png\r\n\r\n"
            ).encode()
            + buf.getvalue()
            + f"\r\n--{boundary}--\r\n".encode()
        )
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/predict",
            data=body,
            method="POST",
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        )
        with urllib.request.urlopen(req, timeout=10) as r:
            out = json.loads(r.read())
        assert r.status == 200 and out["predicted_class"] in val.class_names
        assert out["class_id"] == int(np.argmax([out["probabilities"][c] for c in val.class_names]))
    finally:
        proc.terminate()
        proc.wait(timeout=10)


def test_real_process_without_model_is_alive_but_not_ready(tmp_path):
    port = _free_port()
    proc = _start(tmp_path / "missing.onnx", port)
    try:
        _wait(port, proc, want=503)
        assert _get(f"http://127.0.0.1:{port}/healthz")[0] == 200
        code, body = _get(f"http://127.0.0.1:{port}/readyz")
        assert code == 503 and "not found" in body["detail"]
    finally:
        proc.terminate()
        proc.wait(timeout=10)

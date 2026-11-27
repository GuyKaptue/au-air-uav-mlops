"""ONNX Runtime inference wrapper with the exact preprocessing contract used in training/evaluation.

Imports no PyTorch: the serving image needs only onnxruntime + NumPy + Pillow. The service accepts an already cropped
object image (e.g. produced by a detector or by annotation); it does not detect objects.
"""

from __future__ import annotations

import io
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from PIL import Image, UnidentifiedImageError

from uav_mlops.data.checksum import atomic_write_text, sha256_file
from uav_mlops.data.preprocess import resize_square, to_model_input

META_SUFFIX = ".meta.json"


class ModelLoadError(RuntimeError):
    """Model or metadata missing, inconsistent or corrupted."""


class InvalidImageError(ValueError):
    """The request image cannot be decoded or violates the size limits."""


def meta_path(model_path: str | Path) -> Path:
    p = Path(model_path)
    return p.with_name(p.name + META_SUFFIX)


def write_model_meta(
    model_path: str | Path,
    class_names: list[str],
    input_size: int,
    resample: str,
    data_provenance: str,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Write the sidecar describing how to feed and interpret a model (class order, input size, hash)."""
    p = Path(model_path)
    meta = {
        "schema": "uav_mlops.model_meta.v1",
        "model_file": p.name,
        "sha256": sha256_file(p),
        "class_names": class_names,
        "input_size": input_size,
        "resample": resample,
        "data_provenance": data_provenance,
        **(extra or {}),
    }
    out = meta_path(p)
    atomic_write_text(out, json.dumps(meta, indent=2) + "\n")
    return out


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


@dataclass
class Prediction:
    class_id: int
    class_name: str
    confidence: float
    probabilities: dict[str, float]
    inference_ms: float


class OnnxClassifier:
    def __init__(
        self, model_path: str | Path, threads: int = 1, verify_hash: bool = True, max_image_side_px: int = 4096
    ) -> None:
        p = Path(model_path)
        if not p.is_file():
            raise ModelLoadError(f"Model file not found: {p}")
        mp = meta_path(p)
        if not mp.is_file():
            raise ModelLoadError(f"Model metadata not found: {mp} (write it with write_model_meta)")
        try:
            meta = json.loads(mp.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ModelLoadError(f"{mp} is not valid JSON: {exc}") from exc
        for key in ("sha256", "class_names", "input_size", "resample", "data_provenance"):
            if key not in meta:
                raise ModelLoadError(f"{mp} lacks required key {key!r}")
        self.sha256 = sha256_file(p)
        if verify_hash and self.sha256 != meta["sha256"]:
            raise ModelLoadError(f"Model hash {self.sha256} does not match metadata {meta['sha256']}")
        self.class_names: list[str] = list(meta["class_names"])
        self.input_size = int(meta["input_size"])
        self.resample = str(meta["resample"])
        self.data_provenance = str(meta["data_provenance"])
        self.max_side = max_image_side_px
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.log_severity_level = 3
        try:
            self.session = ort.InferenceSession(str(p), opts, providers=["CPUExecutionProvider"])
        except Exception as exc:
            raise ModelLoadError(f"onnxruntime cannot load {p}: {exc}") from exc
        self.input_name = self.session.get_inputs()[0].name
        n_out = self.session.get_outputs()[0].shape[-1]
        if isinstance(n_out, int) and n_out != len(self.class_names):
            raise ModelLoadError(f"model has {n_out} outputs but metadata lists {len(self.class_names)} classes")

    def decode(self, data: bytes) -> np.ndarray:
        """Bytes -> uint8 HWC crop of the model input size (same resize as dataset preparation)."""
        if not data:
            raise InvalidImageError("empty request body")
        try:
            with Image.open(io.BytesIO(data)) as im:
                if max(im.size) > self.max_side:
                    raise InvalidImageError(f"image side {max(im.size)} px exceeds limit {self.max_side}")
                im.load()
                return resize_square(im, self.input_size, self.resample)
        except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError) as exc:
            raise InvalidImageError(f"cannot decode image: {exc}") from exc

    def predict_array(self, crop_uint8: np.ndarray) -> Prediction:
        x = to_model_input(crop_uint8)
        t0 = time.perf_counter()
        logits = self.session.run(None, {self.input_name: x})[0][0]
        ms = (time.perf_counter() - t0) * 1000.0
        probs = softmax(logits.astype(np.float64))
        k = int(probs.argmax())
        return Prediction(
            k,
            self.class_names[k],
            float(probs[k]),
            {c: float(p) for c, p in zip(self.class_names, probs, strict=True)},
            ms,
        )

    def predict_bytes(self, data: bytes) -> Prediction:
        return self.predict_array(self.decode(data))

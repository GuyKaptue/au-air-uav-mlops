"""FastAPI service. Liveness never depends on the model; readiness requires a successfully loaded model."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path

import onnxruntime as ort
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse

from uav_mlops.serving.inference import InvalidImageError, ModelLoadError, OnnxClassifier
from uav_mlops.serving.schemas import HealthResponse, InfoResponse, PredictionResponse
from uav_mlops.utils.logging import get_logger

log = get_logger("serving.service")
MODEL_ENV = "UAV_MODEL_PATH"


def create_app(
    model_path: str | Path | None = None,
    max_upload_bytes: int = 5 * 1024 * 1024,
    threads: int = 1,
    verify_hash: bool = True,
    max_image_side_px: int = 4096,
) -> FastAPI:
    path = model_path or os.environ.get(MODEL_ENV)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.model = None
        app.state.load_error = None
        try:
            if not path:
                raise ModelLoadError(f"no model configured (set {MODEL_ENV})")
            app.state.model = OnnxClassifier(path, threads, verify_hash, max_image_side_px)  # loaded once
            log.info("model loaded: %s sha256=%s", path, app.state.model.sha256)
        except ModelLoadError as exc:
            app.state.load_error = str(exc)
            log.error("model failed to load: %s", exc)
        yield

    app = FastAPI(title="au-air-uav-mlops inference", version="0.1.0", lifespan=lifespan)

    @app.get("/healthz", response_model=HealthResponse)
    def healthz() -> HealthResponse:
        return HealthResponse(status="alive")

    @app.get("/readyz", response_model=HealthResponse)
    def readyz():
        if app.state.model is None:
            return JSONResponse({"status": "not ready", "detail": app.state.load_error}, status_code=503)
        return HealthResponse(status="ready")

    def _model() -> OnnxClassifier:
        if app.state.model is None:
            raise HTTPException(503, f"model not loaded: {app.state.load_error}")
        return app.state.model

    @app.get("/info", response_model=InfoResponse)
    def info() -> InfoResponse:
        m = _model()
        return InfoResponse(
            model_sha256=m.sha256,
            class_names=m.class_names,
            input_size=m.input_size,
            data_provenance=m.data_provenance,
            onnxruntime=ort.__version__,
            execution_provider="CPUExecutionProvider",
        )

    @app.post("/predict", response_model=PredictionResponse)
    async def predict(file: UploadFile = File(...)) -> PredictionResponse:
        m = _model()
        data = await file.read(max_upload_bytes + 1)
        if len(data) > max_upload_bytes:
            raise HTTPException(413, f"upload exceeds {max_upload_bytes} bytes")
        try:
            pred = m.predict_bytes(data)
        except InvalidImageError as exc:
            log.warning("rejected request: %s", exc)
            raise HTTPException(400, str(exc)) from exc
        log.info("predict class=%s conf=%.3f ms=%.2f", pred.class_name, pred.confidence, pred.inference_ms)
        return PredictionResponse(
            predicted_class=pred.class_name,
            class_id=pred.class_id,
            confidence=pred.confidence,
            probabilities=pred.probabilities,
            model_sha256=m.sha256,
            inference_ms=pred.inference_ms,
        )

    return app


def app_from_env() -> FastAPI:
    """Entry point for ``uvicorn uav_mlops.serving.service:app_from_env --factory``."""
    return create_app()

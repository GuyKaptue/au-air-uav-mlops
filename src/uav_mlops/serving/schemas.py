"""Pydantic response schemas for the inference service."""

from __future__ import annotations

from pydantic import BaseModel, Field


class PredictionResponse(BaseModel):
    predicted_class: str
    class_id: int
    confidence: float = Field(ge=0.0, le=1.0)
    probabilities: dict[str, float]
    model_sha256: str
    inference_ms: float


class HealthResponse(BaseModel):
    status: str


class InfoResponse(BaseModel):
    model_sha256: str
    class_names: list[str]
    input_size: int
    data_provenance: str
    onnxruntime: str
    execution_provider: str

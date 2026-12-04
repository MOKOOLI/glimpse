"""FastAPI service exposing validated Glimpse predictions."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from glimpse.explain.shap_explainer import explain_sample
from glimpse.models.trainer import METRICS_PATH, load_model

app = FastAPI(
    title="Glimpse API",
    version="0.2.0",
    description=(
        "Research decision-support API for LC-HR-MS data. "
        "Outputs are not a diagnosis and require clinical review."
    ),
)

_model = None
_features = None


def _ensure_loaded():
    global _model, _features
    if _model is None:
        try:
            _model, _features = load_model()
        except (FileNotFoundError, OSError) as exc:
            raise HTTPException(
                status_code=503,
                detail="Model artifacts are unavailable. Train and validate a model first.",
            ) from exc
    if not _features:
        raise HTTPException(status_code=503, detail="Model feature manifest is unavailable")


class PredictRequest(BaseModel):
    features: list[float] = Field(
        ...,
        min_length=1,
        description="Complete ordered feature vector matching GET /features",
    )

    @field_validator("features")
    @classmethod
    def features_must_be_finite(cls, values: list[float]) -> list[float]:
        if not np.isfinite(np.asarray(values, dtype=float)).all():
            raise ValueError("All feature values must be finite numbers")
        return values


class Contribution(BaseModel):
    feature: str
    shap_value: float
    feature_value: float


class PredictResponse(BaseModel):
    risk_score: float
    risk_label: str
    top_contributions: list[Contribution]
    disclaimer: str = "Research decision support only; not a diagnosis. Clinical review is required."


@app.get("/health")
def health() -> dict:
    """Liveness probe; does not imply that model artifacts are ready."""
    return {"status": "ok"}


@app.get("/ready")
def ready() -> dict:
    """Readiness probe for deployment orchestration."""
    _ensure_loaded()
    return {"status": "ready", "n_features": len(_features)}


@app.get("/features")
def features() -> dict:
    _ensure_loaded()
    return {"n_features": len(_features), "features": _features}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    _ensure_loaded()
    x = np.asarray(req.features, dtype=float)
    if x.shape[0] != len(_features):
        raise HTTPException(
            status_code=422,
            detail=f"Expected exactly {len(_features)} ordered features, got {x.shape[0]}",
        )
    try:
        result = explain_sample(_model, _features, x)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return PredictResponse(**result)

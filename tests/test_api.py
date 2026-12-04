import numpy as np
import pytest
from pydantic import ValidationError
from fastapi import HTTPException

from glimpse.api import main as api


def test_predict_request_rejects_non_finite_values():
    with pytest.raises(ValidationError):
        api.PredictRequest(features=[1.0, float("inf")])
    with pytest.raises(ValidationError):
        api.PredictRequest(features=[1.0, float("nan")])


def test_predict_endpoint_requires_exact_feature_count(monkeypatch):
    monkeypatch.setattr(api, "_model", object())
    monkeypatch.setattr(api, "_features", ["a", "b"])
    with pytest.raises(HTTPException) as exc:
        api.predict(api.PredictRequest(features=[1.0]))
    assert getattr(exc.value, "status_code", None) == 422


def test_predict_endpoint_returns_research_disclaimer(monkeypatch):
    monkeypatch.setattr(api, "_model", object())
    monkeypatch.setattr(api, "_features", ["a", "b"])
    monkeypatch.setattr(api, "explain_sample", lambda *args: {
        "risk_score": 0.73,
        "risk_label": "high",
        "top_contributions": [
            {"feature": "a", "shap_value": 0.2, "feature_value": 1.0}
        ],
    })
    result = api.predict(api.PredictRequest(features=[1.0, 2.0]))
    assert result.risk_score == 0.73
    assert "not a diagnosis" in result.disclaimer.lower()

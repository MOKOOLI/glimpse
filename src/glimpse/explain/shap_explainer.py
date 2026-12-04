"""Per-sample explanations for Glimpse model pipelines."""
from __future__ import annotations

import numpy as np
import shap
from sklearn.pipeline import Pipeline


def explain_sample(model, features: list[str], x: np.ndarray, top_k: int = 5) -> dict:
    """Explain one sample using the fitted XGBoost estimator inside the pipeline."""
    values = np.asarray(x, dtype=float).reshape(-1)
    if values.shape[0] != len(features):
        raise ValueError(f"Expected {len(features)} features, got {values.shape[0]}")
    if not np.isfinite(values).all():
        raise ValueError("Input features must all be finite")
    if top_k < 1:
        raise ValueError("top_k must be at least 1")

    if isinstance(model, Pipeline):
        estimator = model.named_steps.get("clf")
        if estimator is None:
            raise ValueError("Pipeline must contain a 'clf' estimator")
        transformed = model[:-1].transform(values.reshape(1, -1))
    else:
        estimator = model
        transformed = values.reshape(1, -1)

    explainer = shap.TreeExplainer(estimator)
    shap_values = explainer.shap_values(transformed)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]
    contributions = np.asarray(shap_values)
    if contributions.ndim == 3:
        contributions = contributions[0, :, -1]
    else:
        contributions = contributions.reshape(-1, len(features))[0]

    order = np.argsort(np.abs(contributions))[::-1][: min(top_k, len(features))]
    result = [
        {
            "feature": features[i],
            "shap_value": round(float(contributions[i]), 6),
            "feature_value": round(float(values[i]), 6),
        }
        for i in order
    ]
    probability = float(model.predict_proba(values.reshape(1, -1))[0, 1])
    return {
        "risk_score": round(probability, 6),
        "risk_label": "high" if probability >= 0.5 else "low",
        "top_contributions": result,
    }

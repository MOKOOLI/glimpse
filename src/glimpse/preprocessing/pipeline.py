"""Signal preprocessing for LC-HR-MS metabolite matrices."""
from __future__ import annotations

import numpy as np
import pandas as pd

METADATA_COLUMNS = {"label", "patient_id", "sample_id", "filename"}


def _feature_columns(df: pd.DataFrame) -> list[str]:
    return [
        column for column in df.select_dtypes(include=[np.number]).columns
        if column not in METADATA_COLUMNS
    ]


def baseline_correction(X: np.ndarray, quantile: float = 0.05) -> np.ndarray:
    if X.ndim != 2 or X.shape[1] == 0:
        raise ValueError("Feature matrix must contain at least one numeric feature")
    if not 0 <= quantile <= 1:
        raise ValueError("quantile must be between 0 and 1")
    baseline = np.nanquantile(X, quantile, axis=1, keepdims=True)
    return np.clip(X - baseline, a_min=0, a_max=None)


def total_ion_normalize(X: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    row_sums = np.nansum(X, axis=1, keepdims=True)
    return X / np.maximum(row_sums, eps)


def log_transform(X: np.ndarray, offset: float = 1.0) -> np.ndarray:
    if offset <= 0:
        raise ValueError("offset must be positive")
    return np.log1p(X + offset)


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize numeric metabolite columns without modifying labels or IDs.

    Missing measurements remain NaN for fold-local model imputation. Replacing
    them with zero here would conflate an absent measurement with a true zero.
    """
    feature_cols = _feature_columns(df)
    if not feature_cols:
        raise ValueError("No numeric metabolite columns found for preprocessing")
    X = df[feature_cols].to_numpy(dtype=float)
    if np.isinf(X).any():
        raise ValueError("Metabolite matrix contains infinite values")
    X = baseline_correction(X)
    X = total_ion_normalize(X)
    X = log_transform(X)
    out = df.copy()
    out[feature_cols] = X
    return out

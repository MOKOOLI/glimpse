"""Signal preprocessing for LC-HR-MS spectra and metabolite tables."""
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
    """Apply spectral transforms only to binned raw m/z columns.

    Already-identified metabolite tables (for example, named Miller biomarkers)
    are preserved as supplied. Missing values remain NaN for fold-local model
    imputation; a missing assay is never silently converted to a measured zero.
    """
    feature_cols = _feature_columns(df)
    if not feature_cols:
        raise ValueError("No numeric metabolite columns found for preprocessing")
    X = df[feature_cols].to_numpy(dtype=float)
    if np.isinf(X).any():
        raise ValueError("Metabolite matrix contains infinite values")

    # Baseline/TIC transforms are for raw fixed-width m/z bins, not already
    # quantified metabolite abundance tables.
    if not all(column.startswith("mz_") for column in feature_cols):
        return df.copy()

    X = baseline_correction(X)
    X = total_ion_normalize(X)
    X = log_transform(X)
    out = df.copy()
    out[feature_cols] = X
    return out

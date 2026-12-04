"""Leakage-aware model training for Glimpse."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

MODELS_DIR = Path("models")
MODEL_PATH = MODELS_DIR / "model.joblib"
XGB_JSON_PATH = MODELS_DIR / "model.json"
FEATURES_PATH = MODELS_DIR / "features.json"
METRICS_PATH = MODELS_DIR / "metrics.json"

LABEL_COL = "label"
GROUP_COL = "patient_id"
AUX_COLS = (GROUP_COL, "sample_id", "filename")


def _build_pipeline() -> Pipeline:
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", XGBClassifier(
                n_estimators=300, max_depth=3, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8, eval_metric="logloss",
                random_state=42, n_jobs=-1,
            )),
        ]
    )


def _clean_features(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray]:
    """Validate labels, patient groups and numeric model features."""
    if LABEL_COL not in df.columns:
        raise ValueError(f"Missing '{LABEL_COL}' column")
    if GROUP_COL not in df.columns:
        raise ValueError(
            "Patient-level validation requires a real 'patient_id' column. "
            "Do not generate patient IDs from row numbers or sample IDs. "
            "Add a verified patient-to-sample mapping before training."
        )
    if df[GROUP_COL].isna().any():
        raise ValueError("patient_id contains missing values; resolve the patient mapping first")

    y_series = pd.to_numeric(df[LABEL_COL], errors="coerce")
    if y_series.isna().any() or not set(y_series.unique()).issubset({0, 1}):
        raise ValueError("label must contain only binary values 0 and 1")
    y = y_series.astype(int).to_numpy()
    groups_series = df[GROUP_COL].astype(str).str.strip()
    if groups_series.eq("").any():
        raise ValueError("patient_id cannot be empty")
    groups = groups_series.to_numpy()

    group_labels = pd.DataFrame({GROUP_COL: groups, LABEL_COL: y}).groupby(GROUP_COL)[LABEL_COL].nunique()
    if (group_labels > 1).any():
        raise ValueError("A patient_id maps to multiple labels; resolve conflicting patient diagnoses")

    numeric = df.drop(columns=[LABEL_COL, GROUP_COL], errors="ignore").select_dtypes(include=[np.number])
    X = numeric.drop(columns=[c for c in numeric.columns if c in AUX_COLS], errors="ignore")
    X = X.loc[:, X.notna().any(axis=0)]
    if X.empty:
        raise ValueError("No usable numeric model features were found")
    if np.isinf(X.to_numpy(dtype=float)).any():
        raise ValueError("Feature matrix contains infinite values; clean the input data")

    return X.to_numpy(dtype=float), y, X.columns.tolist(), groups


def train(df: pd.DataFrame, n_splits: int = 5) -> dict:
    """Train with stratified patient-group folds; refuse sample-level leakage."""
    X, y, feature_names, groups = _clean_features(df)
    group_table = pd.DataFrame({"group": groups, "label": y}).drop_duplicates()
    groups_per_class = group_table.groupby("label")["group"].nunique()
    if set(groups_per_class.index) != {0, 1}:
        raise ValueError("Training data must contain both classes 0 and 1")
    n_splits = min(n_splits, int(groups_per_class.min()))
    if n_splits < 2:
        raise ValueError("At least two independent patient groups per class are required for grouped validation")

    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)
    scores: list[float] = []
    for fold, (train_idx, test_idx) in enumerate(cv.split(X, y, groups), start=1):
        if set(groups[train_idx]).intersection(set(groups[test_idx])):
            raise RuntimeError(f"Patient leakage detected in validation fold {fold}")
        if len(np.unique(y[train_idx])) != 2 or len(np.unique(y[test_idx])) != 2:
            raise ValueError(f"Fold {fold} does not contain both classes. More independent patients are needed.")
        fold_model = _build_pipeline()
        fold_model.fit(X[train_idx], y[train_idx])
        scores.append(float(roc_auc_score(y[test_idx], fold_model.predict_proba(X[test_idx])[:, 1])))

    final_model = _build_pipeline()
    final_model.fit(X, y)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, MODEL_PATH)
    final_model.named_steps["clf"].save_model(XGB_JSON_PATH)
    FEATURES_PATH.write_text(json.dumps(feature_names, indent=2))

    metrics = {
        "auc_mean": float(np.mean(scores)),
        "auc_std": float(np.std(scores)),
        "auc_fold_range": [float(np.min(scores)), float(np.max(scores))],
        "n_samples": int(len(df)),
        "n_patients": int(len(np.unique(groups))),
        "n_features": int(len(feature_names)),
        "n_features_selected": int(len(feature_names)),
        "cv_strategy": "StratifiedGroupKFold",
        "group_column": GROUP_COL,
        "patient_level_split": True,
        "n_splits": int(n_splits),
        "cv_scores": scores,
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    return metrics


def load_model(path: str | Path = MODEL_PATH):
    """Load a trained pipeline and its ordered feature names."""
    pipeline = joblib.load(path)
    if XGB_JSON_PATH.exists():
        clf = XGBClassifier()
        clf.load_model(str(XGB_JSON_PATH))
        pipeline.named_steps["clf"] = clf
    feature_names = json.loads(FEATURES_PATH.read_text()) if FEATURES_PATH.exists() else []
    return pipeline, feature_names

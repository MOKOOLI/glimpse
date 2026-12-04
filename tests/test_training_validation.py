import numpy as np
import pandas as pd
import pytest

from glimpse.models.trainer import _clean_features


def test_training_refuses_synthetic_or_missing_patient_ids():
    frame = pd.DataFrame({"label": [0, 1, 0, 1], "metabolite_a": [1, 2, 3, 4]})
    with pytest.raises(ValueError, match="real 'patient_id'"):
        _clean_features(frame)


def test_training_preserves_real_patient_groups_and_drops_metadata():
    frame = pd.DataFrame({
        "patient_id": ["p1", "p2", "p3", "p4"],
        "sample_id": ["s1", "s2", "s3", "s4"],
        "label": [0, 0, 1, 1],
        "metabolite_a": [1.0, 2.0, 3.0, 4.0],
    })
    X, y, names, groups = _clean_features(frame)
    assert X.shape == (4, 1)
    assert names == ["metabolite_a"]
    assert y.tolist() == [0, 0, 1, 1]
    assert groups.tolist() == ["p1", "p2", "p3", "p4"]


def test_training_rejects_conflicting_labels_for_same_patient():
    frame = pd.DataFrame({
        "patient_id": ["p1", "p1", "p2", "p3"],
        "label": [0, 1, 0, 1],
        "metabolite_a": [1.0, 2.0, 3.0, 4.0],
    })
    with pytest.raises(ValueError, match="multiple labels"):
        _clean_features(frame)


def test_training_rejects_infinite_measurements():
    frame = pd.DataFrame({
        "patient_id": ["p1", "p2", "p3", "p4"],
        "label": [0, 0, 1, 1],
        "metabolite_a": [1.0, np.inf, 3.0, 4.0],
    })
    with pytest.raises(ValueError, match="infinite"):
        _clean_features(frame)


def test_train_records_patient_grouped_validation(tmp_path, monkeypatch):
    from pathlib import Path
    from sklearn.base import BaseEstimator, ClassifierMixin
    from sklearn.pipeline import Pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    import glimpse.models.trainer as trainer

    class FakeXGB(ClassifierMixin, BaseEstimator):
        def fit(self, X, y):
            self.classes_ = np.array([0, 1])
            self.is_fitted_ = True
            return self

        def predict_proba(self, X):
            probability = 1.0 / (1.0 + np.exp(-X[:, 0]))
            return np.column_stack([1.0 - probability, probability])

        def save_model(self, path):
            Path(path).write_text("{}")

    monkeypatch.setattr(trainer, "XGBClassifier", FakeXGB)
    monkeypatch.setattr(trainer.joblib, "dump", lambda model, path: Path(path).write_bytes(b"test"))
    monkeypatch.setattr(trainer, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(trainer, "MODEL_PATH", tmp_path / "model.joblib")
    monkeypatch.setattr(trainer, "XGB_JSON_PATH", tmp_path / "model.json")
    monkeypatch.setattr(trainer, "FEATURES_PATH", tmp_path / "features.json")
    monkeypatch.setattr(trainer, "METRICS_PATH", tmp_path / "metrics.json")
    monkeypatch.setattr(
        trainer,
        "_build_pipeline",
        lambda: Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", FakeXGB()),
        ]),
    )

    patient_ids = np.repeat([f"p{i}" for i in range(20)], 2)
    labels = np.repeat(np.array([0] * 10 + [1] * 10), 2)
    frame = pd.DataFrame({
        "patient_id": patient_ids,
        "label": labels,
        "metabolite_a": labels.astype(float) + np.tile([0.01, -0.01], 20),
        "metabolite_b": np.linspace(0.1, 2.0, len(labels)),
    })
    metrics = trainer.train(frame, n_splits=4)

    assert metrics["patient_level_split"] is True
    assert metrics["cv_strategy"] == "StratifiedGroupKFold"
    assert metrics["n_patients"] == 20
    assert len(metrics["cv_scores"]) == 4
    assert "auc_ci95" not in metrics
    assert "auc_fold_range" in metrics
    assert (tmp_path / "metrics.json").exists()

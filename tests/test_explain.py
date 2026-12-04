import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from glimpse.explain import shap_explainer


class FakeTreeExplainer:
    def __init__(self, estimator):
        self.estimator = estimator

    def shap_values(self, X):
        assert X.shape == (1, 2)
        return np.array([[0.25, -0.1]])


def test_explain_sample_transforms_input_before_shap(monkeypatch):
    monkeypatch.setattr(shap_explainer.shap, "TreeExplainer", FakeTreeExplainer)
    model = Pipeline([
        ("scale", StandardScaler()),
        ("clf", LogisticRegression()),
    ])
    X = np.array([[0.0, 1.0], [1.0, 0.0], [2.0, 1.0], [3.0, 0.0]])
    y = np.array([0, 0, 1, 1])
    model.fit(X, y)

    result = shap_explainer.explain_sample(model, ["met_a", "met_b"], np.array([2.0, 1.0]))

    assert 0 <= result["risk_score"] <= 1
    assert len(result["top_contributions"]) == 2
    assert result["top_contributions"][0]["feature"] == "met_a"


def test_explain_sample_rejects_wrong_feature_count():
    import pytest

    with pytest.raises(ValueError, match="Expected 2 features"):
        shap_explainer.explain_sample(object(), ["a", "b"], np.array([1.0]))

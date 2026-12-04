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

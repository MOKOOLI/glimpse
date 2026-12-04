import pandas as pd
import pytest

from glimpse.data_mapping import apply_patient_mapping


def test_apply_patient_mapping_joins_verified_ids():
    samples = pd.DataFrame({"sample_id": ["s1", "s2"], "label": [0, 1]})
    mapping = pd.DataFrame({"sample_id": ["s1", "s2"], "patient_id": ["p1", "p2"]})
    result = apply_patient_mapping(samples, mapping)
    assert result["patient_id"].tolist() == ["p1", "p2"]
    assert result["label"].tolist() == [0, 1]


def test_apply_patient_mapping_refuses_unmapped_samples():
    samples = pd.DataFrame({"sample_id": ["s1", "s2"], "label": [0, 1]})
    mapping = pd.DataFrame({"sample_id": ["s1"], "patient_id": ["p1"]})
    with pytest.raises(ValueError, match="incomplete"):
        apply_patient_mapping(samples, mapping)


def test_apply_patient_mapping_refuses_duplicate_sample_mapping():
    samples = pd.DataFrame({"sample_id": ["s1"], "label": [0]})
    mapping = pd.DataFrame({
        "sample_id": ["s1", "s1"],
        "patient_id": ["p1", "p2"],
    })
    with pytest.raises(ValueError, match="exactly one row"):
        apply_patient_mapping(samples, mapping)


def test_apply_patient_mapping_refuses_empty_patient_id():
    samples = pd.DataFrame({"sample_id": ["s1"], "label": [0]})
    mapping = pd.DataFrame({"sample_id": ["s1"], "patient_id": [" "]})
    with pytest.raises(ValueError, match="cannot be empty"):
        apply_patient_mapping(samples, mapping)

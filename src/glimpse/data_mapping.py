"""Verified sample-to-patient mapping utilities."""
from __future__ import annotations

import pandas as pd


def apply_patient_mapping(samples: pd.DataFrame, mapping: pd.DataFrame) -> pd.DataFrame:
    """Attach pseudonymous patient IDs using an explicit one-row-per-sample map."""
    if "sample_id" not in samples.columns:
        raise ValueError("Dataset must contain sample_id before patient mapping")
    if not {"sample_id", "patient_id"}.issubset(mapping.columns):
        raise ValueError("Mapping CSV must contain sample_id and patient_id")

    sample_keys = samples["sample_id"].astype("string").str.strip()
    mapping_keys = mapping["sample_id"].astype("string").str.strip()
    patient_keys = mapping["patient_id"].astype("string").str.strip()
    if sample_keys.isna().any() or sample_keys.eq("").any() or mapping_keys.isna().any() or mapping_keys.eq("").any():
        raise ValueError("sample_id cannot be empty")
    if patient_keys.isna().any() or patient_keys.eq("").any():
        raise ValueError("patient_id cannot be empty")
    if sample_keys.duplicated().any():
        raise ValueError("Dataset contains duplicate sample_id values")
    if mapping_keys.duplicated().any():
        raise ValueError("Mapping must contain exactly one row per sample_id")

    sample_ids = set(sample_keys)
    mapped_ids = set(mapping_keys)
    missing = sorted(sample_ids - mapped_ids)
    if missing:
        raise ValueError(
            f"Patient mapping is incomplete: {len(missing)} sample IDs are unmapped "
            f"(examples: {missing[:5]})"
        )

    lookup = dict(zip(mapping_keys, patient_keys))
    result = samples.copy()
    result["sample_id"] = sample_keys
    result["patient_id"] = result["sample_id"].map(lookup)
    if result["patient_id"].isna().any():
        raise RuntimeError("Patient mapping unexpectedly produced missing IDs")
    return result

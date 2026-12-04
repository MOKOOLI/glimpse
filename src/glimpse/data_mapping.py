"""Verified sample-to-patient mapping utilities."""
from __future__ import annotations

import pandas as pd


def apply_patient_mapping(samples: pd.DataFrame, mapping: pd.DataFrame) -> pd.DataFrame:
    """Attach pseudonymous patient IDs using an explicit one-row-per-sample map."""
    required_samples = {"sample_id"}
    required_mapping = {"sample_id", "patient_id"}
    if not required_samples.issubset(samples.columns):
        raise ValueError("Dataset must contain sample_id before patient mapping")
    if not required_mapping.issubset(mapping.columns):
        raise ValueError("Mapping CSV must contain sample_id and patient_id")
    if samples["sample_id"].isna().any() or mapping["sample_id"].isna().any():
        raise ValueError("sample_id cannot be empty")
    if mapping["patient_id"].isna().any() or mapping["patient_id"].astype(str).str.strip().eq("").any():
        raise ValueError("patient_id cannot be empty")
    if samples["sample_id"].duplicated().any():
        raise ValueError("Dataset contains duplicate sample_id values")
    if mapping["sample_id"].duplicated().any():
        raise ValueError("Mapping must contain exactly one row per sample_id")

    sample_ids = set(samples["sample_id"].astype(str))
    mapped_ids = set(mapping["sample_id"].astype(str))
    missing = sorted(sample_ids - mapped_ids)
    if missing:
        raise ValueError(
            f"Patient mapping is incomplete: {len(missing)} sample IDs are unmapped "
            f"(examples: {missing[:5]})"
        )

    lookup = dict(zip(mapping["sample_id"].astype(str), mapping["patient_id"].astype(str).str.strip()))
    result = samples.copy()
    result["patient_id"] = result["sample_id"].astype(str).map(lookup)
    if result["patient_id"].isna().any():
        raise RuntimeError("Patient mapping unexpectedly produced missing IDs")
    return result

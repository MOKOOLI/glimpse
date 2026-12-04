# 🧬 Glimpse
### Explainable early detection of rare metabolic diseases from LC-HR-MS spectra.

> *"Rare diseases are not rare. They are just rarely diagnosed."*

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://glimpse-utewutpspwnhkaigecpk8f.streamlit.app/)
[![CI](https://github.com/MOKOOLI/glimpse/actions/workflows/ci.yml/badge.svg)](https://github.com/MOKOOLI/glimpse/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)

---

## 🎯 The Problem

Rare metabolic disorders often take months to years to diagnose. Mass spectrometry (LC-HR-MS) carries the signal — but the data is noisy, high-dimensional, and hard to interpret. Every day of delay can mean irreversible neurological damage.

## 💡 The Solution

**Glimpse** is an end-to-end, explainable machine learning pipeline that turns raw spectra into a risk score **plus** a human-readable explanation of *which* features drove that decision.

### ✨ Key Features
- **Explainable AI (XAI):** Every prediction is accompanied by SHAP-based feature attributions. No black boxes.
- **Leakage-aware validation:** Stratified patient-group splitting is enforced when verified patient IDs are available; training refuses to fabricate patient IDs from sample rows.
- **Research prototype:** REST API (FastAPI), interactive dashboard (Streamlit), Docker-oriented deployment, and automated tests.
- **Workflow Automation:** Integrated n8n workflow to send real-time alerts for high-risk cases.

---

## 🚀 Live Demo

👉 **[Try the live app here](https://glimpse-utewutpspwnhkaigecpk8f.streamlit.app/)** 👈

*(Note: The live demo uses **synthetic data** to demonstrate the end-to-end pipeline. The architecture is ready to be trained on real clinical data. See [Research-only status](#research-only-status) below.)*

---

## 🏗️ Architecture

```text
Raw mzML/mzXML (or Tabular Peaks)
   │
   ▼
[Preprocessing]  peak picking → baseline correction → normalization
   │
   ▼
[Features]       peak intensity matrix + derived ratios + QC flags
   │
   ▼
[Model]          XGBoost + SHAP (patient-level cross-validation)
   │
   ▼
[Outputs]        risk score + top contributing features
   │
   ├── REST API (FastAPI)
   ├── Dashboard (Streamlit)
   ├── Batch CLI
   └── n8n alert workflow

## Dataset & Historical Model Metrics

- **Source:** Miller et al. 2015 (JIMD) supplementary dataset — 88 samples
  (18 MSUD, 70 no-diagnosis), 1203 metabolite features.
- **Historical result:** The committed metrics report AUC = 1.0, but that score was generated using sample-level stratified cross-validation. It is not a patient-independent estimate.
- **No clinical performance claim:** A high score on this small dataset does not establish generalization, calibration, sensitivity at a clinically chosen threshold, or clinical utility.
- **Required before retraining:** Supply a verified `patient_id` for every sample. The current public-data conversion preserves source `sample_id` values but does not infer patient identity from them. Never substitute row numbers or sample IDs for verified patient IDs.
- **Current validation implementation:** `StratifiedGroupKFold` keeps all samples from a patient in one fold, checks for conflicting patient labels, and records the group-based validation method in `models/metrics.json`. Training fails closed if patient grouping is absent or insufficient.
- **Clinical limitation:** This is a research prototype. It is not a diagnostic device and must not be used to make patient-care decisions. Independent external validation, calibration, analytical validation, and prospective clinical evaluation are required.

## Validation and safe data handling

### Patient-level split is mandatory

The training command now requires a verified `patient_id` column. Multiple samples from one patient must share the same identifier and diagnosis. The model uses `StratifiedGroupKFold`; it checks that train/test folds do not share patient IDs and refuses conflicting labels or folds without both classes.

The Miller conversion script preserves the original `sample_id`, but does **not** pretend that a sample identifier is a patient identifier. If the source data provider supplies a patient-to-sample mapping, join that verified mapping into the training CSV as `patient_id`. Without it, the training command intentionally stops.

### Missing measurements

Preprocessing distinguishes raw fixed-width `mz_*` spectra from already-quantified named-metabolite tables. Baseline correction, total-ion normalization, and log transform are applied only to raw binned spectra; named metabolite abundance tables are preserved rather than being subjected to an unverified second normalization. Metadata columns are preserved, and missing values stay missing for fold-local model imputation. A missing measurement is not silently converted to a measured zero. The dashboard requires at least 80% feature coverage before generating a research score and supports a one-row CSV upload.

### Research-only status

The currently committed model metrics are historical sample-level results and are not patient-independent validation. The dashboard labels them accordingly. Do not interpret risk scores as diagnoses or use the prototype to guide clinical decisions. Do not upload directly identifiable patient information to the public demo.

### Local development

```bash
python -m pip install -e ".[dev]"
pytest -q
```

For patient-grouped training, the input CSV must include `label`, `patient_id`, and numeric metabolite columns. If the source file has only `sample_id`, first prepare a verified, pseudonymous mapping CSV with exactly two columns: `sample_id,patient_id`. Then run:

```bash
python -m glimpse.cli map-patients \\
  --input data/real/real_dataset.csv \\
  --mapping data/real/sample_patient_mapping.csv \\
  --out data/real/verified_training.csv

python -m glimpse.cli train --input data/real/verified_training.csv
```

The mapping utility refuses duplicate sample IDs, missing patient IDs, and incomplete mappings. Use pseudonymous patient codes; never place names, national IDs, or other direct identifiers in the mapping file.


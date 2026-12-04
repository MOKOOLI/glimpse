"""Extract features from raw LC-MS data (mzML/mzXML).

This module uses pyteomics to read raw mass spectrometry files and bins the m/z
axis into fixed windows, taking the maximum intensity within each window.
"""

from pathlib import Path
from typing import List
import numpy as np
import pandas as pd
from pyteomics import mzml, mzxml

def bin_spectrum(mz_array: np.ndarray, intensity_array: np.ndarray, mz_min: float = 50.0, mz_max: float = 1000.0, bin_size: float = 1.0) -> np.ndarray:
    """Bin a single spectrum into fixed m/z windows and return max intensity per bin."""
    if bin_size <= 0 or mz_max <= mz_min:
        raise ValueError("Invalid m/z bin range")
    if mz_array.ndim != 1 or intensity_array.ndim != 1 or mz_array.shape != intensity_array.shape:
        raise ValueError("m/z and intensity arrays must be one-dimensional and have equal length")
    if not np.isfinite(mz_array).all() or not np.isfinite(intensity_array).all():
        raise ValueError("Spectrum contains non-finite m/z or intensity values")
    if (intensity_array < 0).any():
        raise ValueError("Spectrum contains negative intensities")
    n_bins = int((mz_max - mz_min) / bin_size)
    bins = np.zeros(n_bins)
    
    # ایجاد اندیس‌های بازه‌ها
    bin_indices = np.floor((mz_array - mz_min) / bin_size).astype(int)
    
    # فیلتر کردن پیک‌هایی که در محدوده ما هستند
    valid_mask = (bin_indices >= 0) & (bin_indices < n_bins)
    valid_bins = bin_indices[valid_mask]
    valid_intensities = intensity_array[valid_mask]
    
    # گرفتن بیشترین شدت در هر بازه
    for idx, intensity in zip(valid_bins, valid_intensities):
        if intensity > bins[idx]:
            bins[idx] = intensity
            
    return bins

def process_mzml_file(file_path: Path, mz_min: float = 50.0, mz_max: float = 1000.0, bin_size: float = 1.0) -> np.ndarray:
    """Process a single mzML file and return a binned feature vector."""
    total_bins = np.zeros(int((mz_max - mz_min) / bin_size))
    
    try:
        # خواندن فایل mzML
        with mzml.MzML(str(file_path)) as reader:
            for spectrum in reader:
                if 'm/z array' in spectrum and 'intensity array' in spectrum:
                    mz_array = spectrum['m/z array']
                    intensity_array = spectrum['intensity array']
                    
                    binned = bin_spectrum(mz_array, intensity_array, mz_min, mz_max, bin_size)
                    total_bins = np.maximum(total_bins, binned) # ترکیب طیف‌ها
    except Exception as exc:
        raise RuntimeError(f"Failed to parse mass spectrum file {file_path}") from exc

    if not np.any(total_bins > 0):
        raise ValueError(f"No usable signal found in mass spectrum file {file_path}")
    return total_bins

def build_dataset_from_directory(directory_path: Path, labels: dict, mz_min: float = 50.0, mz_max: float = 1000.0, bin_size: float = 1.0) -> pd.DataFrame:
    """Process all mzML files in a directory and build a DataFrame with labels.
    
    Args:
        directory_path: Path to the folder containing .mzML files.
        labels: A dictionary mapping filenames to their label (0 for control, 1 for disease).
    """
    data = []
    feature_names = [f"mz_{int(mz_min + i*bin_size)}" for i in range(int((mz_max - mz_min) / bin_size))]
    
    for file_path in directory_path.glob("*.mzML"):
        print(f"Processing {file_path.name}...")
        features = process_mzml_file(file_path, mz_min, mz_max, bin_size)
        
        # اگر فایل در لیبل‌ها نبود، آن را نادیده بگیر
        if file_path.name not in labels:
            print(f"Warning: No label found for {file_path.name}. Skipping.")
            continue
            
        label_record = labels[file_path.name]
        if isinstance(label_record, dict):
            label = label_record["label"]
            patient_id = label_record.get("patient_id")
        else:
            label = label_record
            patient_id = None
        row = {
            "filename": file_path.name,
            "sample_id": file_path.stem,
            "label": label,
        }
        if patient_id is not None and not pd.isna(patient_id) and str(patient_id).strip():
            row["patient_id"] = str(patient_id).strip()
        row.update(dict(zip(feature_names, features)))
        data.append(row)
        
    if not data:
        raise ValueError("No usable spectra were extracted; verify the files and labels mapping")
    df = pd.DataFrame(data)
    return df
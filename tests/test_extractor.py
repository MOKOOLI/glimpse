import numpy as np
import pytest

from glimpse.preprocessing.extractor import bin_spectrum


def test_bin_spectrum_uses_maximum_intensity_per_window():
    mz = np.array([50.1, 50.8, 51.2, 999.9, 1000.2])
    intensity = np.array([3.0, 7.0, 4.0, 2.0, 99.0])
    result = bin_spectrum(mz, intensity, mz_min=50, mz_max=1000, bin_size=1)
    assert result[0] == 7.0
    assert result[1] == 4.0
    assert result[-1] == 2.0


def test_bin_spectrum_rejects_mismatched_arrays():
    with pytest.raises(ValueError, match="equal length"):
        bin_spectrum(np.array([50.0]), np.array([1.0, 2.0]))


def test_bin_spectrum_rejects_negative_intensity():
    with pytest.raises(ValueError, match="negative intensities"):
        bin_spectrum(np.array([50.0]), np.array([-1.0]))

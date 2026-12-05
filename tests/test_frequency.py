"""Tests for DFT, spectrum, and frequency-domain filtering."""
import numpy as np
import pytest

from src.frequency import (
    apply_frequency_filter, centred_spectrum, dft, frequency_mask,
    high_pass, inverse_dft, low_pass,
)


def test_dft_inverse_round_trip_hand_worked():
    # A constant 2x2 image [1,1;1,1] has F[0,0]=4 and all other bins zero.
    image = np.ones((2, 2), dtype=np.float64)
    transform = dft(image)
    expected = np.array([[4, 0], [0, 0]], dtype=np.complex128)
    assert np.allclose(transform, expected)
    assert np.allclose(inverse_dft(transform), image)


def test_centred_spectrum_is_finite_and_correct_shape():
    image = np.arange(64, dtype=np.uint8).reshape(8, 8)
    spectrum = centred_spectrum(image)
    assert spectrum.shape == image.shape
    assert np.isfinite(spectrum).all()
    assert spectrum[4, 4] == pytest.approx(np.log1p(abs(dft(image)[0, 0])))


@pytest.mark.parametrize("kind", ["ideal", "butterworth", "gaussian"])
def test_low_high_masks_are_complements(kind):
    low = frequency_mask((32, 40), 5, kind, "low", order=2)
    high = frequency_mask((32, 40), 5, kind, "high", order=2)
    assert np.allclose(low + high, 1.0)
    assert low.shape == (32, 40)
    assert 0 <= low.min() <= low.max() <= 1


def test_gaussian_low_pass_preserves_constant_image():
    image = np.full((32, 32), 80, dtype=np.uint8)
    filtered = low_pass(image, "gaussian", cutoff=5)
    assert np.allclose(filtered, image, atol=1e-10)


def test_high_pass_removes_constant_image():
    image = np.full((32, 32), 80, dtype=np.uint8)
    filtered = high_pass(image, "gaussian", cutoff=5)
    assert np.max(np.abs(filtered)) < 1e-10


def test_frequency_filter_rejects_invalid_parameters():
    with pytest.raises(ValueError):
        frequency_mask((10, 10), 0)
    with pytest.raises(ValueError):
        frequency_mask((10, 10), 2, pass_type="middle")
    with pytest.raises(ValueError):
        apply_frequency_filter(np.zeros((4, 4)), "unknown", 2)

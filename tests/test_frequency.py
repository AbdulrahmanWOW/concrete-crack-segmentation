"""Tests for DFT, spectrum, and frequency-domain filtering (cutoffs in cycles/pixel)."""
import numpy as np
import pytest

from src.frequency import (
    apply_frequency_filter, centred_spectrum, dft, frequency_mask, high_pass,
    inverse_dft, low_pass, spatial_sigma_to_cutoff,
)
from src.ops import conv2d, gaussian_kernel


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


# ------------------------------------------------------------------------- masks

def test_ideal_mask_hand_worked_5x5():
    # Bins are 0.2 cycles/pixel apart on a 5x5 grid. D0 = 0.25 keeps the centre and its
    # four neighbours (distance 0.2), but not the diagonals (0.283) or the outer ring.
    expected = np.array([
        [0, 0, 0, 0, 0],
        [0, 0, 1, 0, 0],
        [0, 1, 1, 1, 0],
        [0, 0, 1, 0, 0],
        [0, 0, 0, 0, 0],
    ], dtype=np.float64)
    assert np.array_equal(frequency_mask((5, 5), 0.25, "ideal"), expected)


def test_ideal_mask_includes_bins_exactly_on_the_cutoff():
    # 3 / 10 is 0.30000000000000004 in floating point; a bin on the cutoff still counts.
    mask = frequency_mask((10, 10), 0.3, "ideal")
    assert mask[5, 5] == 1 and mask[5, 8] == 1 and mask[8, 5] == 1
    assert mask[5, 9] == 0 and mask[9, 5] == 0


def test_gaussian_and_butterworth_masks_hand_worked_5x5():
    # D0 = 0.2 is exactly one bin. Neighbour distance = D0, diagonal distance = sqrt(2) D0.
    gaussian = frequency_mask((5, 5), 0.2, "gaussian")
    assert gaussian[2, 2] == 1.0
    assert gaussian[2, 3] == pytest.approx(np.exp(-0.5))   # d^2 / (2 D0^2) = 1/2
    assert gaussian[3, 3] == pytest.approx(np.exp(-1.0))   # d^2 / (2 D0^2) = 1
    butter = frequency_mask((5, 5), 0.2, "butterworth", order=2)
    assert butter[2, 2] == 1.0
    assert butter[2, 3] == pytest.approx(0.5)               # half power at D0
    assert butter[3, 3] == pytest.approx(1 / (1 + 2 ** 2))  # 1 / (1 + (sqrt 2)^4) = 0.2


def test_mask_is_centred_on_zero_frequency_for_even_and_odd_sizes():
    for shape in [(8, 10), (9, 11), (8, 11)]:
        mask = frequency_mask(shape, 0.05, "gaussian")
        assert mask.shape == shape
        assert mask[shape[0] // 2, shape[1] // 2] == 1.0
        assert mask.max() == 1.0 and np.count_nonzero(mask == 1.0) == 1


@pytest.mark.parametrize("kind", ["ideal", "butterworth", "gaussian"])
def test_low_high_masks_are_complements(kind):
    low = frequency_mask((32, 40), 0.1, kind, "low", order=2)
    high = frequency_mask((32, 40), 0.1, kind, "high", order=2)
    assert np.allclose(low + high, 1.0)
    assert low.shape == (32, 40)
    assert 0 <= low.min() <= low.max() <= 1


def test_gaussian_low_pass_preserves_constant_image():
    image = np.full((32, 32), 80, dtype=np.uint8)
    filtered = low_pass(image, "gaussian", cutoff=0.1)
    assert np.allclose(filtered, image, atol=1e-10)


def test_high_pass_removes_constant_image():
    image = np.full((32, 32), 80, dtype=np.uint8)
    filtered = high_pass(image, "gaussian", cutoff=0.1)
    assert np.max(np.abs(filtered)) < 1e-10


def test_frequency_filter_rejects_invalid_parameters():
    with pytest.raises(ValueError):
        frequency_mask((10, 10), 0)
    with pytest.raises(ValueError):
        frequency_mask((10, 10), 0.1, pass_type="middle")
    with pytest.raises(ValueError):
        frequency_mask((10, 10), 0.1, order=0)
    with pytest.raises(ValueError):
        frequency_mask((0, 10), 0.1)
    with pytest.raises(ValueError):
        apply_frequency_filter(np.zeros((4, 4)), "unknown", 0.1)


# --------------------------------------------- isotropy on non-square images (review)

def test_low_pass_is_isotropic_on_a_non_square_image():
    # A 40 x 100 image: the same frequency of 0.1 cycles/pixel (4 cycles vertically, 10
    # horizontally) must be attenuated by the same factor in both directions. With a
    # cutoff measured in DFT bins, the vertical one would be attenuated far more.
    rows, cols, f, cutoff = 40, 100, 0.1, 0.1
    y, x = np.mgrid[:rows, :cols]
    vertical = np.cos(2 * np.pi * f * y)
    horizontal = np.cos(2 * np.pi * f * x)
    expected_gain = np.exp(-f ** 2 / (2 * cutoff ** 2))   # Gaussian response = 0.6065
    for wave in (vertical, horizontal):
        # pad=False: the waves are exactly periodic on the grid, so the plain circular
        # DFT gives the textbook gain; padding would add a tiny edge error.
        out = apply_frequency_filter(wave, "gaussian", cutoff, pad=False)
        assert out.max() == pytest.approx(expected_gain, abs=1e-9)
        assert np.allclose(out, expected_gain * wave, atol=1e-9)


@pytest.mark.parametrize("kind", ["ideal", "butterworth", "gaussian"])
def test_mask_radius_is_the_same_in_pixels_along_both_axes(kind):
    # The 0.5-level (or edge) radius must be ~cutoff * n bins along each axis.
    rows, cols, cutoff = 60, 120, 0.2
    mask = frequency_mask((rows, cols), cutoff, kind)
    vertical_bins = np.count_nonzero(mask[:, cols // 2] >= 0.5) / 2
    horizontal_bins = np.count_nonzero(mask[rows // 2, :] >= 0.5) / 2
    assert vertical_bins / rows == pytest.approx(horizontal_bins / cols, abs=1.5 / rows)


# -------------------------------- spatial Gaussian <-> frequency Gaussian equivalence

def test_spatial_sigma_to_cutoff_values():
    assert spatial_sigma_to_cutoff(1.2) == pytest.approx(1 / (2 * np.pi * 1.2))
    # The review's numbers: about 100 bins on 756 rows and 134 bins on 1008 columns.
    assert spatial_sigma_to_cutoff(1.2) * 756 == pytest.approx(100.3, abs=0.1)
    assert spatial_sigma_to_cutoff(1.2) * 1008 == pytest.approx(133.7, abs=0.1)
    with pytest.raises(ValueError):
        spatial_sigma_to_cutoff(0)


@pytest.mark.parametrize("shape", [(96, 96), (80, 128)])
def test_frequency_gaussian_at_matching_cutoff_equals_spatial_gaussian(shape):
    sigma = 1.2
    rng = np.random.default_rng(3)
    image = rng.integers(0, 256, shape).astype(np.float64)
    spatial = conv2d(image, gaussian_kernel(15, sigma))      # +-7 px = +-5.8 sigma
    frequency = low_pass(image, "gaussian", spatial_sigma_to_cutoff(sigma))
    # Both sides now use the reflect101 border, so they agree on the whole image.
    assert np.max(np.abs(spatial - frequency)) < 0.5
    # A cutoff in bins (the old units) would not even be close to the spatial result.
    too_strong = low_pass(image, "gaussian", spatial_sigma_to_cutoff(sigma) / 4)
    assert np.max(np.abs(spatial - too_strong)) > 10


def test_edge_impulse_does_not_wrap_to_the_opposite_edge():
    # A single white pixel on the left edge of a 64x64 image. Without padding the
    # circular DFT carries about 20 gray levels of it to the right edge; with reflect
    # padding the right edge stays at 0, as the spatial reflect101 filter does.
    image = np.zeros((64, 64))
    image[32, 0] = 255.0
    cutoff = spatial_sigma_to_cutoff(1.2)
    padded = apply_frequency_filter(image, "gaussian", cutoff, pad=True)
    wrapped = apply_frequency_filter(image, "gaussian", cutoff, pad=False)
    assert np.max(np.abs(padded[:, -1])) < 1e-3
    assert np.max(np.abs(wrapped[:, -1])) > 1.0
    spatial = conv2d(image, gaussian_kernel(15, 1.2))
    assert np.max(np.abs(padded - spatial)) < 0.5

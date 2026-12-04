"""Hand-worked and library-comparison tests for restoration operations."""
import cv2
import numpy as np
import pytest
from scipy.ndimage import maximum_filter, minimum_filter

from src.restoration import (
    add_gaussian, add_poisson, add_salt_pepper, add_speckle, denoise,
    max_filter_numpy, median_filter_numpy, min_filter_numpy,
)

IMAGE = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=np.uint8)


@pytest.mark.parametrize("function,args", [
    (add_gaussian, {"sigma": 12}),
    (add_salt_pepper, {"amount": 0.25}),
    (add_speckle, {"var": 0.1}),
    (add_poisson, {}),
])
def test_noise_models_are_seed_reproducible_and_uint8(function, args):
    first = function(IMAGE, seed=42, **args)
    second = function(IMAGE, seed=42, **args)
    assert first.dtype == np.uint8
    assert first.shape == IMAGE.shape
    assert np.array_equal(first, second)


def test_noise_models_change_pixels_and_keep_range():
    image = np.full((80, 80), 120, dtype=np.uint8)
    for noisy in (add_gaussian(image, 20, 1), add_salt_pepper(image, .2, 1),
                  add_speckle(image, .2, 1), add_poisson(image, 1)):
        assert noisy.min() >= 0 and noisy.max() <= 255
        assert np.any(noisy != image)


def test_noise_rejects_bad_parameters():
    with pytest.raises(ValueError):
        add_gaussian(IMAGE, -1, 1)
    with pytest.raises(ValueError):
        add_salt_pepper(IMAGE, 1.1, 1)
    with pytest.raises(ValueError):
        add_speckle(IMAGE, -0.1, 1)


def test_median_filter_hand_worked_center_and_replicate_border():
    # The centre window is [1..9], whose median is 5. At the top-left, edge
    # replication gives [[1,1,2],[1,1,2],[4,4,5]], median = 2.
    result = median_filter_numpy(IMAGE, 3)
    assert result[1, 1] == 5
    assert result[0, 0] == 2
    assert result.dtype == np.uint8


def test_median_matches_opencv_replicate_border():
    rng = np.random.default_rng(12)
    image = rng.integers(0, 256, (23, 31), dtype=np.uint8)
    expected = cv2.medianBlur(image, 3)
    assert np.array_equal(median_filter_numpy(image, 3), expected)


@pytest.mark.parametrize("ksize", [3, 5, 7])
def test_min_max_match_scipy_nearest_border(ksize):
    rng = np.random.default_rng(7)
    image = rng.integers(0, 256, (19, 27), dtype=np.uint8)
    assert np.array_equal(min_filter_numpy(image, ksize),
                          minimum_filter(image, size=ksize, mode="nearest"))
    assert np.array_equal(max_filter_numpy(image, ksize),
                          maximum_filter(image, size=ksize, mode="nearest"))


def test_denoise_dispatch_and_alpha_trimmed():
    assert np.array_equal(denoise(IMAGE, "median", 3), median_filter_numpy(IMAGE, 3))
    assert denoise(IMAGE, "arithmetic", 3).dtype == np.uint8
    assert denoise(IMAGE, "geometric", 3).dtype == np.uint8
    assert denoise(IMAGE, "alpha_trimmed", 3, d=2).shape == IMAGE.shape
    with pytest.raises(ValueError):
        denoise(IMAGE, "unknown")

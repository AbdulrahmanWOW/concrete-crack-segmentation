"""Tests for the binary segmentation API and the two NumPy implementations."""

import cv2
import numpy as np
import pytest

from src.segmentation import otsu_threshold_numpy, segment, sobel_magnitude_numpy


def test_sobel_matches_hand_work_and_opencv():
    gray = np.array([[0, 10, 20], [10, 20, 30], [20, 30, 40]], dtype=np.uint8)
    # At the center, the right and left columns sum to 120 and 40 after
    # weighting by (1, 2, 1), so dx=80. The same holds for dy. Reflection
    # cancels the normal derivative at each border and both at every corner.
    expected = [[0, 80, 0], [80, np.sqrt(12800), 80], [0, 80, 0]]
    actual = sobel_magnitude_numpy(gray)
    np.testing.assert_allclose(actual, expected, atol=1e-5)
    for image in (gray, np.random.default_rng(22).integers(0, 256, (31, 29), dtype=np.uint8)):
        dx = cv2.Sobel(image, cv2.CV_32F, 1, 0, ksize=3, borderType=cv2.BORDER_REFLECT_101)
        dy = cv2.Sobel(image, cv2.CV_32F, 0, 1, ksize=3, borderType=cv2.BORDER_REFLECT_101)
        assert np.max(np.abs(sobel_magnitude_numpy(image) - cv2.magnitude(dx, dy))) <= 2e-4


def test_otsu_matches_hand_work_and_opencv():
    gray = np.array([[0, 0, 0], [0, 1, 9], [9, 9, 9]], dtype=np.uint8)
    # At t=0 the unnormalized between-class variance is 4*5*(37/5)^2=1095.2.
    # At t=1..8 it is 5*4*(9-1/5)^2=1548.8. The first maximizing t is 1.
    assert otsu_threshold_numpy(gray) == 1
    for image in (gray, np.full((3, 3), 100, dtype=np.uint8),
                  np.random.default_rng(7).integers(0, 256, (31, 29), dtype=np.uint8)):
        reference, expected = cv2.threshold(
            image, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU
        )
        assert otsu_threshold_numpy(image) == reference
        assert np.array_equal(segment(image, "otsu"), expected)


def test_otsu_selects_lowest_cutoff_when_scores_tie():
    gray = np.array([[0, 1, 1, 2]], dtype=np.uint8)
    # For t=0 and t=1 the class sizes are (1, 3) and (3, 1).
    # Both mean differences are 4/3, so both scores are 3*(4/3)**2.
    reference, _ = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    assert reference in (0, 1)
    assert otsu_threshold_numpy(gray) == 0
    np.testing.assert_array_equal(segment(gray, "otsu"), [[1, 0, 0, 0]])


@pytest.mark.parametrize("method", [
    "roberts", "prewitt", "sobel", "laplacian", "log", "line",
    "global", "otsu", "adaptive_mean", "adaptive_gaussian",
])
def test_detectors_and_thresholds_return_binary_masks(method):
    gray = np.full((15, 15), 210, dtype=np.uint8)
    gray[:, 7] = 30
    mask = segment(gray, method)
    assert mask.shape == gray.shape
    assert mask.dtype == np.uint8
    assert np.array_equal(np.unique(mask), [0, 1])
    if method in {"line", "global", "otsu", "adaptive_mean", "adaptive_gaussian"}:
        assert mask[7, 7] == 1
        assert mask[7, 3] == 0


def test_global_includes_cutoff_and_validates_input():
    gray = np.array([[126, 127, 128]], dtype=np.uint8)
    assert np.array_equal(segment(gray, "global"), [[1, 1, 0]])
    with pytest.raises(ValueError, match="uint8"):
        segment(gray.astype(float), "sobel")
    with pytest.raises(ValueError, match="Unknown"):
        segment(gray, "unknown")



def test_log_accepts_gaussian_parameters():
    gray = np.full((15, 15), 210, dtype=np.uint8)
    gray[:, 7] = 30
    blurred = cv2.GaussianBlur(gray.astype(np.float32), (7, 7), 2.0,
                              borderType=cv2.BORDER_REFLECT_101)
    expected = np.abs(cv2.Laplacian(blurred, cv2.CV_32F, ksize=1)) / 2 > 10
    np.testing.assert_array_equal(segment(gray, "log", ksize=7, sigma=2, threshold=10), expected)
    assert not np.array_equal(segment(gray, "log", threshold=10), expected)
    with pytest.raises(ValueError, match="ksize"):
        segment(gray, "log", ksize=4)
    with pytest.raises(ValueError, match="sigma"):
        segment(gray, "log", sigma=0)

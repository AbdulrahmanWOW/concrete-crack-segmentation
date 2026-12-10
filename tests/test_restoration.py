"""Hand-worked and library-comparison tests for noise models and restoration filters."""
import tracemalloc

import cv2
import numpy as np
import pytest
from scipy.ndimage import maximum_filter, minimum_filter

from src.restoration import (
    _gray_uint8, add_gaussian, add_poisson, add_salt_pepper, add_speckle, denoise,
    max_filter_numpy, median_filter_numpy, min_filter_numpy,
)

IMAGE = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=np.uint8)
# Three rows of 0, 3 and 15. The centre window holds all nine values, and
# value + 1 = 1, 4, 16 (three each), whose product is 4**3 * 16**3 = 2**18.
STRIPES = np.array([[0, 0, 0], [3, 3, 3], [15, 15, 15]], dtype=np.uint8)


# ---------------------------------------------------------------- input conversion

def test_float_images_in_unit_range_are_scaled_not_collapsed():
    # Zero noise isolates the conversion. A [0, 1] float image must become 0..255, not
    # the almost-all-0/1 image that plain rounding would produce.
    image = np.array([[0.0, 0.2], [0.6, 1.0]])
    assert np.array_equal(add_gaussian(image, 0.0, seed=1), [[0, 51], [153, 255]])
    assert np.array_equal(_gray_uint8(image), [[0, 51], [153, 255]])


def test_float_images_in_gray_range_are_rounded():
    image = np.array([[0.0, 10.4], [200.6, 255.0]])
    assert np.array_equal(_gray_uint8(image), [[0, 10], [201, 255]])


@pytest.mark.parametrize("bad", [
    np.array([[0.0, 300.0]]), np.array([[-1.0, 5.0]]), np.array([[np.nan, 5.0]]),
    np.array([[np.inf, 5.0]]),
])
def test_out_of_range_or_non_finite_input_raises_instead_of_clipping(bad):
    with pytest.raises(ValueError):
        add_gaussian(bad, 1.0, seed=1)
    with pytest.raises(ValueError):
        denoise(bad, "median")


def test_non_numeric_or_non_2d_input_is_rejected():
    with pytest.raises(TypeError):
        _gray_uint8(np.array([["a", "b"]]))
    with pytest.raises(ValueError):
        _gray_uint8(np.zeros((3, 3, 3), dtype=np.uint8))


# ------------------------------------------------------------------- noise models

@pytest.mark.parametrize("function,args", [
    (add_gaussian, {"sigma": 12}),
    (add_salt_pepper, {"amount": 0.25}),
    (add_speckle, {"var": 0.1}),
    (add_poisson, {}),
    (add_poisson, {"peak": 50.0}),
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
    with pytest.raises(ValueError):
        add_poisson(IMAGE, 1, peak=0)
    with pytest.raises(ValueError):
        add_poisson(IMAGE, 1, peak=-5)


def test_poisson_noise_depends_only_on_pixel_value_not_on_image_maximum():
    # Regression: the scale used to come from image.max(), so a flat dark image was far
    # noisier (std ~15.6) than the same pixels next to one bright pixel (std ~5.5).
    flat = np.full((200, 200), 30, dtype=np.uint8)
    with_bright = flat.copy()
    with_bright[0, 0] = 255
    plain = add_poisson(flat, seed=3).astype(np.float64)
    other = add_poisson(with_bright, seed=3).astype(np.float64)
    rest = np.ones(flat.shape, dtype=bool)
    rest[0, 0] = False
    # Poisson variance equals the mean, so the gray-level std is sqrt(30) = 5.48
    # (quantisation to integers adds 1/12 to the variance).
    expected = np.sqrt(30.0 + 1.0 / 12.0)
    assert plain.std() == pytest.approx(expected, abs=0.1)
    assert other[rest].std() == pytest.approx(expected, abs=0.1)
    assert plain.mean() == pytest.approx(30.0, abs=0.1)


def test_poisson_peak_scales_the_noise_level():
    flat = np.full((200, 200), 30, dtype=np.uint8)
    weak = add_poisson(flat, seed=5, peak=2550.0).astype(np.float64)
    strong = add_poisson(flat, seed=5, peak=25.5).astype(np.float64)
    # Variance = I * 255 / peak: 3 gray^2 for peak 2550 and 300 gray^2 for peak 25.5.
    assert weak.std() == pytest.approx(np.sqrt(3.0 + 1.0 / 12.0), abs=0.1)
    assert strong.std() == pytest.approx(np.sqrt(300.0), abs=0.5)
    assert strong.std() > 5 * weak.std()


# --------------------------------------------------- order-statistic filters (spec 3.4)

def test_median_filter_hand_worked_center_and_replicate_border():
    # The centre window is [1..9], whose median is 5. At the top-left, edge
    # replication gives [[1,1,2],[1,1,2],[4,4,5]], median = 2.
    result = median_filter_numpy(IMAGE, 3)
    assert result[1, 1] == 5
    assert result[0, 0] == 2
    assert result.dtype == np.uint8


def test_min_and_max_filters_hand_worked_3x3_with_replicated_border():
    # Edge-replicated padding of IMAGE:      Window at (0, 0) is [[1,1,2],[1,1,2],[4,4,5]]
    #   1 1 2 3 3                            (min 1, max 5); at (1, 1) it is the whole
    #   1 1 2 3 3                            image (min 1, max 9); at (2, 2) it is
    #   4 4 5 6 6                            [[5,6,6],[8,9,9],[8,9,9]] (min 5, max 9).
    #   7 7 8 9 9
    #   7 7 8 9 9
    expected_min = [[1, 1, 2], [1, 1, 2], [4, 4, 5]]
    expected_max = [[5, 6, 6], [8, 9, 9], [8, 9, 9]]
    assert np.array_equal(min_filter_numpy(IMAGE, 3), expected_min)
    assert np.array_equal(max_filter_numpy(IMAGE, 3), expected_max)
    assert np.array_equal(denoise(IMAGE, "min", 3), expected_min)
    assert np.array_equal(denoise(IMAGE, "max", 3), expected_max)
    assert min_filter_numpy(IMAGE, 3).dtype == np.uint8
    assert max_filter_numpy(IMAGE, 3).dtype == np.uint8


def test_midpoint_filter_hand_worked_center():
    # The centre window holds 2..8 with min 2 and max 8, so the midpoint is 5.
    image = np.array([[2, 4, 6], [8, 5, 3], [4, 6, 5]], dtype=np.uint8)
    assert denoise(image, "midpoint", 3)[1, 1] == 5


@pytest.mark.parametrize("ksize", [3, 5, 7])
def test_median_matches_opencv_replicate_border(ksize):
    rng = np.random.default_rng(12)
    image = rng.integers(0, 256, (23, 31), dtype=np.uint8)
    assert np.array_equal(median_filter_numpy(image, ksize), cv2.medianBlur(image, ksize))


@pytest.mark.parametrize("ksize", [3, 5, 7])
def test_min_max_match_scipy_nearest_border(ksize):
    rng = np.random.default_rng(7)
    image = rng.integers(0, 256, (19, 27), dtype=np.uint8)
    assert np.array_equal(min_filter_numpy(image, ksize),
                          minimum_filter(image, size=ksize, mode="nearest"))
    assert np.array_equal(max_filter_numpy(image, ksize),
                          maximum_filter(image, size=ksize, mode="nearest"))


# ---------------------------------------------------------------------- mean filters

@pytest.mark.parametrize("ksize", [3, 5, 7])
def test_arithmetic_mean_matches_opencv_blur_with_reflect101(ksize):
    rng = np.random.default_rng(21)
    image = rng.integers(0, 256, (37, 52), dtype=np.uint8)  # non-square on purpose
    expected = cv2.blur(image, (ksize, ksize), borderType=cv2.BORDER_REFLECT_101)
    assert np.array_equal(denoise(image, "arithmetic", ksize), expected)
    assert np.array_equal(denoise(image, "mean", ksize), expected)


def test_arithmetic_mean_hand_worked():
    # The centre window is 1..9, whose mean is 45 / 9 = 5.
    assert denoise(IMAGE, "arithmetic", 3)[1, 1] == 5
    # Reflect101 at the top-left corner reads [[5,4,5],[2,1,2],[5,4,5]]: 33 / 9 = 3.67.
    assert denoise(IMAGE, "arithmetic", 3)[0, 0] == 4


def test_geometric_mean_hand_worked_with_epsilon_shift():
    # Centre window of STRIPES: (value + 1) = 1,1,1,4,4,4,16,16,16 with product 2**18, so
    # the geometric mean of the shifted values is 2**(18/9) = 4 and the result is 4 - 1.
    assert denoise(STRIPES, "geometric", 3)[1, 1] == 3
    # For comparison: arithmetic mean (0+9+45)/9 = 6 and median 3 on the same window.
    assert denoise(STRIPES, "arithmetic", 3)[1, 1] == 6
    assert denoise(STRIPES, "median", 3)[1, 1] == 3


def test_geometric_mean_epsilon_keeps_flat_regions_and_softens_pepper():
    flat = np.full((7, 7), 77, dtype=np.uint8)
    for epsilon in (0.01, 1.0, 50.0):
        assert np.array_equal(denoise(flat, "geometric", 5, epsilon=epsilon), flat)
    # One pepper pixel among eight 100s: the plain geometric mean would be exactly 0, the
    # shifted one is 101**(8/9) - 1 = 59.47 -> 59 (it is documented in the docstring).
    window = np.full((3, 3), 100, dtype=np.uint8)
    window[0, 0] = 0
    assert denoise(window, "geometric", 3)[1, 1] == 59
    with pytest.raises(ValueError):
        denoise(window, "geometric", 3, epsilon=0)


# ------------------------------------------------------------------ alpha-trimmed

def test_alpha_trimmed_hand_worked_center():
    # Sorted centre window of STRIPES: 0 0 0 3 3 3 15 15 15.
    # d=2 drops one 0 and one 15: (0+0+3+3+3+15+15) / 7 = 5.57 -> 6.
    # d=4 drops two from each end: (0+3+3+3+15) / 5 = 4.8 -> 5. d=8 leaves the median 3.
    assert denoise(STRIPES, "alpha_trimmed", 3, d=2)[1, 1] == 6
    assert denoise(STRIPES, "alpha_trimmed", 3, d=4)[1, 1] == 5
    assert denoise(STRIPES, "alpha_trimmed", 3, d=8)[1, 1] == 3


def test_alpha_trimmed_limits_are_median_and_mean():
    rng = np.random.default_rng(4)
    image = rng.integers(0, 256, (21, 25), dtype=np.uint8)
    # d = ksize**2 - 1 keeps only the middle value, which is the median (same border).
    assert np.array_equal(denoise(image, "alpha_trimmed", 5, d=24),
                          median_filter_numpy(image, 5))
    # d = 0 is a plain mean; the borders differ (replicate vs reflect101), so compare
    # the interior only.
    interior = (slice(2, -2), slice(2, -2))
    assert np.array_equal(denoise(image, "alpha_trimmed", 5, d=0)[interior],
                          denoise(image, "arithmetic", 5)[interior])


@pytest.mark.parametrize("d", [1, 3, -2, 9, 10, 2.5])
def test_alpha_trimmed_rejects_invalid_d(d):
    with pytest.raises(ValueError):
        denoise(IMAGE, "alpha_trimmed", 3, d=d)


# ----------------------------------------------------------------- denoise contract

def test_denoise_dispatch_and_output_type():
    assert np.array_equal(denoise(IMAGE, "median", 3), median_filter_numpy(IMAGE, 3))
    assert np.array_equal(denoise(IMAGE, "Alpha-Trimmed", 3, d=2),
                          denoise(IMAGE, "alpha_trimmed", 3, d=2))
    for method in ("arithmetic", "geometric", "median", "max", "min", "midpoint",
                   "alpha_trimmed"):
        result = denoise(IMAGE, method, 3)
        assert result.dtype == np.uint8 and result.shape == IMAGE.shape


def test_denoise_rejects_unknown_method_and_bad_ksize():
    with pytest.raises(ValueError):
        denoise(IMAGE, "unknown")
    for ksize in (0, 2, 4, -3, 3.5):
        for method in ("arithmetic", "geometric", "median", "alpha_trimmed"):
            with pytest.raises(ValueError):
                denoise(IMAGE, method, ksize)


@pytest.mark.parametrize("method,params", [
    ("median", {"d": 2}),
    ("max", {"epsilon": 1.0}),
    ("arithmetic", {"epsilon": 1.0}),
    ("geometric", {"d": 2}),
    ("geometric", {"eps": 1.0}),          # a typo must not be silently ignored
    ("alpha_trimmed", {"epsilon": 1.0}),
    ("alpha_trimmed", {"d": 2, "foo": 1}),
])
def test_denoise_rejects_unknown_keyword_arguments(method, params):
    with pytest.raises(TypeError, match="unexpected keyword"):
        denoise(IMAGE, method, 3, **params)


@pytest.mark.parametrize("method,params", [
    ("median", {}), ("midpoint", {}), ("alpha_trimmed", {"d": 4}),
])
def test_order_statistic_filters_do_not_build_a_float_window_stack(method, params):
    # Regression for the memory issue: casting the whole sliding-window view to float64
    # needs 8 bytes * H * W * k**2. Keeping uint8 windows needs about a quarter of that.
    rng = np.random.default_rng(0)
    image = rng.integers(0, 256, (150, 200), dtype=np.uint8)
    ksize = 5
    stack_bytes = image.size * ksize * ksize  # uint8 windows
    tracemalloc.start()
    denoise(image, method, ksize, **params)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 4 * stack_bytes

"""Hand-worked examples and OpenCV checks for the shared NumPy filtering ops."""

import cv2
import numpy as np
import pytest

from src.ops import conv2d, correlate2d, gaussian_kernel

CV2_BORDERS = {
    "reflect101": cv2.BORDER_REFLECT_101,
    "replicate": cv2.BORDER_REPLICATE,
    "constant": cv2.BORDER_CONSTANT,
}

IMAGE_3X3 = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=np.float64)


def test_conv2d_box_sum_hand_worked_reflect101() -> None:
    # reflect101 pads by mirroring without repeating the edge pixel (row -1 = row 1,
    # column -1 = column 1):
    #   5 4 5 6 5
    #   2 1 2 3 2
    #   5 4 5 6 5
    #   8 7 8 9 8
    #   5 4 5 6 5
    # A 3x3 kernel of ones sums each 3x3 window of the padded image:
    #   (0,0): 5+4+5 + 2+1+2 + 5+4+5 = 33   (0,1): 4+5+6 + 1+2+3 + 4+5+6 = 36
    #   (0,2): 5+6+5 + 2+3+2 + 5+6+5 = 39   (1,1): 1+2+...+9 = 45
    #   (2,2): 5+6+5 + 8+9+8 + 5+6+5 = 57   and so on, 3 more per column, 9 per row.
    expected = np.array([[33, 36, 39], [42, 45, 48], [51, 54, 57]], dtype=np.float64)
    out = conv2d(IMAGE_3X3, np.ones((3, 3)))
    assert out.dtype == np.float64
    assert np.array_equal(out, expected)


def test_conv2d_box_corner_hand_worked_other_borders() -> None:
    # Corner (0,0) with a 3x3 kernel of ones.
    # replicate repeats the edge pixel: window [[1,1,2],[1,1,2],[4,4,5]] -> 21.
    # constant pads with zeros:         window [[0,0,0],[0,1,2],[0,4,5]] -> 12.
    ones = np.ones((3, 3))
    assert conv2d(IMAGE_3X3, ones, border="replicate")[0, 0] == 21.0
    assert conv2d(IMAGE_3X3, ones, border="constant")[0, 0] == 12.0


def test_conv2d_flips_kernel_but_correlate2d_does_not() -> None:
    # The kernel has a single 1 to the right of its centre, at (row 1, column 2).
    # Correlation reads the right neighbour: out[y, x] = img[y, x + 1].
    #   row 0: img[0,1]=2, img[0,2]=3, img[0,3]=img[0,1]=2 (reflect101) -> [2, 3, 2]
    # Convolution rotates the kernel by 180 degrees, so it reads the left neighbour:
    # out[y, x] = img[y, x - 1].
    #   row 0: img[0,-1]=img[0,1]=2, img[0,0]=1, img[0,1]=2 -> [2, 1, 2]
    kernel = np.array([[0, 0, 0], [0, 0, 1], [0, 0, 0]], dtype=np.float64)
    expected_corr = np.array([[2, 3, 2], [5, 6, 5], [8, 9, 8]], dtype=np.float64)
    expected_conv = np.array([[2, 1, 2], [5, 4, 5], [8, 7, 8]], dtype=np.float64)
    assert np.array_equal(correlate2d(IMAGE_3X3, kernel), expected_corr)
    assert np.array_equal(conv2d(IMAGE_3X3, kernel), expected_conv)


@pytest.mark.parametrize("border", sorted(CV2_BORDERS))
@pytest.mark.parametrize("ksize", [(3, 3), (5, 5), (3, 7), (15, 15)])
def test_correlate2d_and_conv2d_match_cv2_filter2d(border, ksize) -> None:
    rng = np.random.default_rng(18)
    img = rng.integers(0, 256, size=(37, 52)).astype(np.uint8)
    kernel = rng.normal(size=ksize)
    flag = CV2_BORDERS[border]
    reference = img.astype(np.float64)

    expected_corr = cv2.filter2D(reference, -1, kernel, borderType=flag)
    expected_conv = cv2.filter2D(reference, -1, cv2.flip(kernel, -1), borderType=flag)

    # OpenCV switches to a DFT for large kernels, so the summation order differs and
    # results agree to rounding error rather than bit for bit.
    assert np.max(np.abs(correlate2d(img, kernel, border) - expected_corr)) < 1e-9
    assert np.max(np.abs(conv2d(img, kernel, border) - expected_conv)) < 1e-9


def test_gaussian_kernel_hand_worked_3x3_sigma_1() -> None:
    # 1-D weights exp(-x^2 / 2) for x = -1, 0, 1: e^-0.5 = 0.60653066, 1, 0.60653066.
    # Sum = 2.21306132, so g = [0.27406862, 0.45186276, 0.27406862].
    # 2-D kernel = outer(g, g):
    #   corner 0.27406862^2              = 0.07511361
    #   edge   0.27406862 * 0.45186276   = 0.12384140
    #   centre 0.45186276^2              = 0.20417996
    expected = np.array([
        [0.07511361, 0.12384140, 0.07511361],
        [0.12384140, 0.20417996, 0.12384140],
        [0.07511361, 0.12384140, 0.07511361],
    ])
    kernel = gaussian_kernel(3, 1.0)
    assert kernel.dtype == np.float64
    assert np.max(np.abs(kernel - expected)) < 1e-8
    assert np.isclose(kernel.sum(), 1.0)


@pytest.mark.parametrize("size, sigma", [(1, 0.5), (3, 0.8), (5, 1.0), (7, 1.5), (11, 3.0)])
def test_gaussian_kernel_matches_cv2(size, sigma) -> None:
    g = cv2.getGaussianKernel(size, sigma, ktype=cv2.CV_64F)
    assert np.max(np.abs(gaussian_kernel(size, sigma) - np.outer(g, g))) < 1e-12


def test_gaussian_smoothing_matches_cv2_gaussian_blur() -> None:
    rng = np.random.default_rng(18)
    img = rng.integers(0, 256, size=(40, 30)).astype(np.float64)
    expected = cv2.GaussianBlur(img, (5, 5), 1.2, borderType=cv2.BORDER_REFLECT_101)
    assert np.max(np.abs(conv2d(img, gaussian_kernel(5, 1.2)) - expected)) < 1e-9


@pytest.mark.parametrize("size, sigma", [(4, 1.0), (0, 1.0), (3, 0.0), (3, -1.0)])
def test_gaussian_kernel_rejects_bad_parameters(size, sigma) -> None:
    with pytest.raises(ValueError):
        gaussian_kernel(size, sigma)


def test_conv2d_rejects_bad_inputs() -> None:
    with pytest.raises(ValueError):
        conv2d(IMAGE_3X3, np.ones((2, 3)))
    with pytest.raises(ValueError):
        conv2d(np.zeros((3, 3, 3)), np.ones((3, 3)))
    with pytest.raises(ValueError):
        conv2d(IMAGE_3X3, np.ones((3, 3)), border="wrap")

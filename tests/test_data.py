"""Hand-worked examples and OpenCV checks for the NumPy data operations."""

import cv2
import numpy as np
import pytest

from src.data import DEGRADATION_LEVELS, area_downscale, bgr_to_gray, degrade


def test_bgr_to_gray_hand_worked_pixels() -> None:
    # Pixels in B, G, R order. uint8 path: (3735 B + 19235 G + 9798 R + 16384) >> 15.
    #   (10, 20, 30):  37350 + 384700 + 293940 = 715990; + 16384 = 732374;
    #                  732374 / 32768 = 22.35 -> 22
    #   white (255, 255, 255): 32768 * 255 + 16384 -> 255 (the weights sum to 2^15)
    #   blue  (255, 0, 0):   3735 * 255 = 952425;  + 16384 = 968809;  / 32768 = 29.56 -> 29
    #   green (0, 255, 0):  19235 * 255 = 4904925; + 16384 = 4921309; / 32768 = 150.2 -> 150
    #   red   (0, 0, 255):   9798 * 255 = 2498490; + 16384 = 2514874; / 32768 = 76.7 -> 76
    #   black (0, 0, 0): 16384 >> 15 = 0
    # Float path: 0.114 B + 0.587 G + 0.299 R, e.g. 1.14 + 11.74 + 8.97 = 21.85.
    pixels = np.array(
        [[[10, 20, 30], [255, 255, 255], [255, 0, 0], [0, 255, 0], [0, 0, 255], [0, 0, 0]]],
        dtype=np.uint8,
    )
    gray = bgr_to_gray(pixels)
    assert gray.dtype == np.uint8
    assert np.array_equal(gray, np.array([[22, 255, 29, 150, 76, 0]], dtype=np.uint8))
    expected_float = np.array([[21.85, 255.0, 29.07, 149.685, 76.245, 0.0]])
    assert np.max(np.abs(bgr_to_gray(pixels.astype(np.float64)) - expected_float)) < 1e-9


@pytest.mark.parametrize("blue", [0, 1, 37, 128, 200, 254, 255])
def test_bgr_to_gray_uint8_matches_cv2_for_all_green_red_values(blue) -> None:
    # Every (G, R) combination for a fixed B: 65,536 pixels per case.
    green, red = np.meshgrid(np.arange(256), np.arange(256), indexing="ij")
    image = np.stack([np.full_like(green, blue), green, red], axis=-1).astype(np.uint8)
    assert np.array_equal(bgr_to_gray(image), cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))


def test_bgr_to_gray_float_matches_cv2() -> None:
    rng = np.random.default_rng(19)
    image = rng.random((40, 50, 3)).astype(np.float32)
    expected = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    assert np.max(np.abs(bgr_to_gray(image) - expected)) < 1e-6


def test_area_downscale_hand_worked_factor_2() -> None:
    # 4x4 image, factor 2: each output pixel is the mean of one 2x2 block.
    #    1  2 |  3  4      top-left     (1 + 2 + 5 + 6) / 4     = 3.5  -> 4
    #    5  6 |  7  8      top-right    (3 + 4 + 7 + 8) / 4     = 5.5  -> 6
    #   ------+------      bottom-left  (9 + 10 + 13 + 14) / 4  = 11.5 -> 12
    #    9 10 | 11 12      bottom-right (11 + 12 + 15 + 16) / 4 = 13.5 -> 14
    #   13 14 | 15 16
    # For factor 2 OpenCV rounds an exact half up: (sum + 2) >> 2.
    image = np.arange(1, 17, dtype=np.uint8).reshape(4, 4)
    out = area_downscale(image, 2)
    assert out.dtype == np.uint8
    assert np.array_equal(out, np.array([[4, 6], [12, 14]], dtype=np.uint8))
    as_float = area_downscale(image.astype(np.float64), 2)
    assert np.array_equal(as_float, np.array([[3.5, 5.5], [11.5, 13.5]]))


def test_area_downscale_hand_worked_factor_4_rounds_half_to_even() -> None:
    # 4x8 image, factor 4, two 4x4 blocks:
    #   left block:  eight 3s and eight 2s, sum 40, mean 40 / 16 = 2.5 -> 2 (even)
    #   right block: eight 4s and eight 3s, sum 56, mean 56 / 16 = 3.5 -> 4 (even)
    # Factors other than 2 round an exact half to the even value, as OpenCV does.
    image = np.array([
        [3, 3, 3, 3, 4, 4, 4, 4],
        [3, 3, 3, 3, 4, 4, 4, 4],
        [2, 2, 2, 2, 3, 3, 3, 3],
        [2, 2, 2, 2, 3, 3, 3, 3],
    ], dtype=np.uint8)
    assert np.array_equal(area_downscale(image, 4), np.array([[2, 4]], dtype=np.uint8))


def test_area_downscale_drops_incomplete_blocks() -> None:
    # A 5x5 image with factor 2 keeps the top-left 4x4 part: the last row and column
    # do not fill a whole 2x2 block, so they are dropped rather than padded.
    image = np.zeros((5, 5), dtype=np.uint8)
    image[:4, :4] = np.arange(1, 17, dtype=np.uint8).reshape(4, 4)
    image[4, :] = 255
    image[:, 4] = 255
    assert np.array_equal(area_downscale(image, 2), np.array([[4, 6], [12, 14]]))


@pytest.mark.parametrize("factor", [1, 2, 3, 4, 5, 8])
@pytest.mark.parametrize("shape", [(48, 64), (37, 53), (378, 504)])
def test_area_downscale_matches_cv2_inter_area(factor, shape) -> None:
    rng = np.random.default_rng(19)
    image = rng.integers(0, 256, size=shape, dtype=np.uint8)
    height, width = shape[0] // factor, shape[1] // factor
    cropped = image[:height * factor, :width * factor]

    expected = cv2.resize(cropped, (width, height), interpolation=cv2.INTER_AREA)
    assert np.array_equal(area_downscale(image, factor), expected)

    # OpenCV multiplies by float weights 1 / factor^2, so float results agree to
    # rounding error rather than bit for bit.
    as_float = cropped.astype(np.float64)
    expected_float = cv2.resize(as_float, (width, height), interpolation=cv2.INTER_AREA)
    assert np.max(np.abs(area_downscale(image.astype(np.float64), factor)
                         - expected_float)) < 1e-5


@pytest.mark.parametrize("factor", [0, -2, 1.5])
def test_area_downscale_rejects_bad_factor(factor) -> None:
    with pytest.raises(ValueError):
        area_downscale(np.zeros((4, 4), dtype=np.uint8), factor)


def test_bad_shapes_are_rejected() -> None:
    with pytest.raises(ValueError):
        area_downscale(np.zeros((4, 4, 3), dtype=np.uint8), 2)
    with pytest.raises(ValueError):
        area_downscale(np.zeros((3, 3), dtype=np.uint8), 4)
    with pytest.raises(ValueError):
        bgr_to_gray(np.zeros((4, 4), dtype=np.uint8))


NOISES = sorted(DEGRADATION_LEVELS)
LEVELS = ("low", "medium", "high")


def _test_image() -> np.ndarray:
    rng = np.random.default_rng(45)
    return rng.integers(20, 236, size=(64, 80), dtype=np.uint8)


@pytest.mark.parametrize("noise", NOISES)
@pytest.mark.parametrize("level", LEVELS)
def test_degrade_same_seed_same_output_and_keeps_dtype(noise, level) -> None:
    image = _test_image()
    first = degrade(image, noise, level, seed=7)
    assert np.array_equal(first, degrade(image, noise, level, seed=7))
    assert not np.array_equal(first, degrade(image, noise, level, seed=8))
    assert first.dtype == np.uint8 and first.shape == image.shape
    assert first.min() >= 0 and first.max() <= 255


def test_degrade_does_not_touch_global_random_state() -> None:
    np.random.seed(0)
    expected = np.random.random()
    np.random.seed(0)
    degrade(_test_image(), "gaussian", "high", seed=1)
    assert np.random.random() == expected


@pytest.mark.parametrize("noise", ["gaussian", "speckle", "poisson"])
def test_degrade_levels_match_the_documented_noise_std_at_mid_gray(noise) -> None:
    # A flat image at I = 128: the measured noise std must be close to 5, 15 and 25
    # gray levels, the common scale the levels were chosen for.
    flat = np.full((400, 400), 128, dtype=np.uint8)
    for level, target in zip(LEVELS, (5.0, 15.0, 25.0)):
        std = degrade(flat, noise, level, seed=3).astype(np.float64).std()
        assert abs(std - target) < 0.6, (noise, level, std)


def test_degrade_salt_and_pepper_fraction() -> None:
    flat = np.full((400, 400), 128, dtype=np.uint8)
    for level, amount in DEGRADATION_LEVELS["salt_and_pepper"].items():
        changed = (degrade(flat, "salt_and_pepper", level, seed=5) != 128).mean()
        assert abs(changed - amount) < 0.01, (level, changed)


@pytest.mark.parametrize("bad", [("blur", "low"), ("gaussian", "extreme")])
def test_degrade_rejects_unknown_noise_or_level(bad) -> None:
    with pytest.raises(ValueError):
        degrade(_test_image(), bad[0], bad[1], seed=0)


def test_degrade_rejects_non_uint8_or_color_input() -> None:
    with pytest.raises(ValueError):
        degrade(_test_image().astype(np.float64), "gaussian", "low", seed=0)
    with pytest.raises(ValueError):
        degrade(np.zeros((4, 4, 3), dtype=np.uint8), "gaussian", "low", seed=0)

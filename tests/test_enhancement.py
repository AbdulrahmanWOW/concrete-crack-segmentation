"""Reference and hand-worked tests for grayscale enhancement operations."""

import cv2
import numpy as np
import pytest

import src.enhancement as enhancement
from src.enhancement import (
    enhance,
    gamma_transform,
    gaussian_smooth,
    gradient_sharpen,
    histogram_equalize_numpy,
    laplacian_numpy,
    laplacian_sharpen,
    mean_smooth,
    median_smooth,
    negative,
    run_smoothing_study,
    save_comparison_figure,
)


def test_histogram_equalization_hand_worked_example_matches_opencv():
    # Hand calculation: hist=[3, 2, 2, 2], CDF=[3, 5, 7, 9], CDFmin=3.
    # Thus the LUT is [0, round(2*255/6), round(4*255/6), 255] = [0,85,170,255].
    image = np.array([[0, 0, 0], [1, 1, 2], [2, 3, 3]], dtype=np.uint8)
    expected = np.array([[0, 0, 0], [85, 85, 170], [170, 255, 255]], dtype=np.uint8)

    actual = histogram_equalize_numpy(image)

    assert np.array_equal(actual, expected)
    assert np.array_equal(actual, cv2.equalizeHist(image))


def test_histogram_equalization_numpy_matches_opencv_on_general_image():
    image = np.array(
        [[10, 10, 12, 18], [3, 12, 20, 20], [0, 8, 20, 255]], dtype=np.uint8
    )
    difference = np.abs(
        histogram_equalize_numpy(image).astype(np.int16)
        - cv2.equalizeHist(image).astype(np.int16)
    )
    assert difference.max() == 0


def test_histogram_equalization_matches_opencv_at_half_integer_boundary():
    # CDFmin=1 and denominator=14: level 1 maps to 7*255/14 = 127.5.
    # OpenCV truncates this half-integer to 127, not NumPy's bankers-rounded 128.
    image = np.array([0] + [1] * 7 + [2] * 7, dtype=np.uint8).reshape(3, 5)

    actual = histogram_equalize_numpy(image)

    assert actual[0, 1] == 127
    assert np.array_equal(actual, cv2.equalizeHist(image))


def test_laplacian_hand_worked_example_matches_opencv():
    # At the centre: north + west - 4*centre + east + south = 0+0-4*10+0+0 = -40.
    image = np.array([[0, 0, 0], [0, 10, 0], [0, 0, 0]], dtype=np.uint8)
    expected = cv2.Laplacian(
        image, cv2.CV_64F, ksize=1, borderType=cv2.BORDER_REFLECT_101
    )

    actual = laplacian_numpy(image)

    assert actual.dtype == np.float64
    assert actual[1, 1] == -40.0
    assert np.max(np.abs(actual - expected)) == 0.0


def test_mean_smoothing_matches_opencv_reflect101_with_rounding_tolerance():
    image = np.array([[0, 15, 30], [45, 60, 75], [90, 105, 120]], dtype=np.uint8)
    expected = cv2.blur(image, (3, 3), borderType=cv2.BORDER_REFLECT_101)
    difference = np.abs(mean_smooth(image).astype(np.int16) - expected.astype(np.int16))
    assert difference.max() <= 1


def test_gaussian_smoothing_matches_opencv_reflect101_with_rounding_tolerance():
    image = np.array([[0, 15, 30], [45, 60, 75], [90, 105, 120]], dtype=np.uint8)
    sigma = 1.1
    expected = cv2.GaussianBlur(
        image, (5, 5), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REFLECT_101
    )
    difference = np.abs(
        gaussian_smooth(image, kernel_size=5, sigma=sigma).astype(np.int16)
        - expected.astype(np.int16)
    )
    assert difference.max() <= 1


def test_median_smoothing_matches_opencv_replicate_border():
    image = np.array([[0, 255, 0], [255, 4, 255], [0, 255, 0]], dtype=np.uint8)
    assert np.array_equal(median_smooth(image), cv2.medianBlur(image, 3))


def test_dispatcher_and_sharpening_return_uint8():
    image = np.array([[0, 40, 80], [30, 90, 150], [50, 120, 255]], dtype=np.uint8)
    for method in ("negative", "log", "gamma", "contrast_stretch", "histogram_equalization"):
        assert enhance(image, method).dtype == np.uint8
    assert enhance(image, "gaussian", kernel_size=3).shape == image.shape
    assert laplacian_sharpen(image).dtype == np.uint8
    assert gradient_sharpen(image).dtype == np.uint8
    assert np.array_equal(enhance(image, "negative"), negative(image))
    assert gamma_transform(image, gamma=0.7).dtype == np.uint8


def test_dispatcher_rejects_unknown_methods_and_bad_inputs():
    image = np.zeros((3, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="Unknown enhancement method"):
        enhance(image, "bilateral")
    with pytest.raises(TypeError, match="uint8"):
        enhance(image.astype(np.float32), "negative")
    with pytest.raises(ValueError, match="two-dimensional"):
        enhance(np.zeros((3, 3, 3), dtype=np.uint8), "negative")


@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
def test_enhancement_rejects_nonfinite_parameters(invalid):
    image = np.full((3, 3), 127, dtype=np.uint8)
    with pytest.raises(ValueError, match="finite"):
        gamma_transform(image, gamma=invalid)
    with pytest.raises(ValueError, match="finite"):
        gaussian_smooth(image, sigma=invalid)
    with pytest.raises(ValueError, match="finite"):
        laplacian_sharpen(image, amount=invalid)
    with pytest.raises(ValueError, match="finite"):
        gradient_sharpen(image, amount=invalid)


def test_smoothing_study_honours_custom_log_path(monkeypatch, tmp_path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "data:\n  working_scale: 0.25\n  splits_dir: data/splits\n"
        "split:\n  seed: 42\n",
        encoding="utf-8",
    )
    log_path = tmp_path / "custom-log.csv"
    calls = []
    image = np.array([[80, 120, 160], [100, 127, 140], [90, 110, 130]], dtype=np.uint8)
    mask = np.array([[1, 1, 0], [1, 1, 0], [1, 1, 0]], dtype=np.uint8)
    monkeypatch.setattr(enhancement, "SMOOTHING_METHODS", ("mean",))
    monkeypatch.setattr(enhancement, "KERNEL_SIZES", (3,))
    monkeypatch.setattr(enhancement, "read_split", lambda _: [("image", "mask")])
    monkeypatch.setattr(enhancement, "load_image", lambda *_args, **_kwargs: image)
    monkeypatch.setattr(enhancement, "load_mask", lambda *_args, **_kwargs: mask)
    monkeypatch.setattr(enhancement, "log_run", lambda **kwargs: calls.append(kwargs))

    run_smoothing_study(
        config_path=config_path,
        output_csv=tmp_path / "study.csv",
        log_path=log_path,
    )

    assert len(calls) == 1
    assert calls[0]["log_path"] == log_path


def test_comparison_figure_logs_each_dev_example(monkeypatch, tmp_path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "data:\n  working_scale: 0.25\n  splits_dir: data/splits\n"
        "split:\n  seed: 42\n",
        encoding="utf-8",
    )
    examples = {
        "shadow.jpg": np.array([[10, 20], [10, 20]], dtype=np.uint8),
        "low-contrast.jpg": np.array([[100, 101], [100, 101]], dtype=np.uint8),
    }
    calls = []
    monkeypatch.setattr(
        enhancement,
        "read_split",
        lambda _: [("shadow.jpg", "shadow-mask.png"), ("low-contrast.jpg", "low-mask.png")],
    )
    monkeypatch.setattr(
        enhancement,
        "load_image",
        lambda image_path, **_kwargs: examples[str(image_path)],
    )
    monkeypatch.setattr(enhancement, "log_run", lambda **kwargs: calls.append(kwargs))

    figure_path = save_comparison_figure(
        config_path=config_path,
        output_path=tmp_path / "comparison.png",
        log_path=tmp_path / "comparison-log.csv",
    )

    assert figure_path.is_file()
    assert {call["method"] for call in calls} == {"gamma", "histogram_equalization"}
    assert all(call["split"] == "dev" for call in calls)
    assert all(call["log_path"].name == "comparison-log.csv" for call in calls)

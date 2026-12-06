"""Grayscale enhancement operations used by the segmentation experiments.

Pipeline transforms accept a two-dimensional ``uint8`` image and return one.
The sole exception is :func:`laplacian_numpy`, a signed ``float64`` reference used
to compare the un-clipped NumPy response with ``cv2.Laplacian``. Linear filters use
``BORDER_REFLECT_101`` (NumPy ``pad(mode='reflect')``) through shared
:func:`src.ops.conv2d`; median filtering deliberately uses OpenCV's replicate
border, matching :func:`cv2.medianBlur`.
"""

from __future__ import annotations

import argparse
import csv
from collections.abc import Callable
from pathlib import Path
import time

import cv2
import numpy as np
import yaml

from src.data import load_image, load_mask, read_split
from src.evaluate import log_run
from src.metrics import dice, iou
from src.ops import conv2d, gaussian_kernel


LAPLACIAN_KERNEL = np.array(
    [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], dtype=np.float64
)
SMOOTHING_METHODS = ("mean", "gaussian", "median")
KERNEL_SIZES = (3, 5, 7)
PIPELINE_A_THRESHOLD = 127


def _gray_uint8(gray: np.ndarray) -> np.ndarray:
    """Validate and return a grayscale uint8 input without copying it."""
    image = np.asarray(gray)
    if image.ndim != 2:
        raise ValueError("Enhancement expects a two-dimensional grayscale image.")
    if image.dtype != np.uint8:
        raise TypeError("Enhancement expects uint8 input.")
    return image


def _uint8(values: np.ndarray) -> np.ndarray:
    """Round, clip to the display range, and return uint8 pixels."""
    return np.clip(np.rint(values), 0, 255).astype(np.uint8)


def _odd_kernel_size(kernel_size: int) -> int:
    if not isinstance(kernel_size, (int, np.integer)) or kernel_size < 3:
        raise ValueError("kernel_size must be an odd integer of at least 3.")
    if kernel_size % 2 == 0:
        raise ValueError("kernel_size must be odd.")
    return int(kernel_size)


def _positive_finite(value: float, name: str) -> float:
    """Return a finite positive scalar or raise a clear parameter error."""
    try:
        scalar = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a finite positive number.") from error
    if not np.isfinite(scalar) or scalar <= 0:
        raise ValueError(f"{name} must be a finite positive number.")
    return scalar


def _nonnegative_finite(value: float, name: str) -> float:
    """Return a finite non-negative scalar or raise a clear parameter error."""
    try:
        scalar = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a finite non-negative number.") from error
    if not np.isfinite(scalar) or scalar < 0:
        raise ValueError(f"{name} must be a finite non-negative number.")
    return scalar


def negative(gray: np.ndarray) -> np.ndarray:
    """Invert intensities: dark cracks become bright, and vice versa."""
    return 255 - _gray_uint8(gray)


def log_transform(gray: np.ndarray) -> np.ndarray:
    """Apply ``255 * log1p(pixel) / log(256)`` to expand shadow detail."""
    image = _gray_uint8(gray)
    return _uint8(255.0 * np.log1p(image.astype(np.float64)) / np.log(256.0))


def gamma_transform(gray: np.ndarray, gamma: float = 1.0) -> np.ndarray:
    """Apply power-law mapping; gamma below one brightens shadowed images."""
    gamma_value = _positive_finite(gamma, "gamma")
    image = _gray_uint8(gray).astype(np.float64) / 255.0
    return _uint8(255.0 * np.power(image, gamma_value))


def contrast_stretch(
    gray: np.ndarray, low_percent: float = 2.0, high_percent: float = 98.0
) -> np.ndarray:
    """Stretch robust percentile limits to [0, 255] for low-contrast images.

    The 2nd and 98th percentiles suppress a few saturated pixels rather than
    allowing them to determine the full display range.
    """
    if not 0.0 <= low_percent < high_percent <= 100.0:
        raise ValueError("Require 0 <= low_percent < high_percent <= 100.")
    image = _gray_uint8(gray)
    low, high = np.percentile(image, [low_percent, high_percent])
    if high <= low:
        return image.copy()
    return _uint8((image.astype(np.float64) - low) * 255.0 / (high - low))


def histogram_equalize_numpy(gray: np.ndarray) -> np.ndarray:
    """Equalize a uint8 image with a 256-bin CDF lookup table.

    This NumPy reference has the same output convention as ``cv2.equalizeHist``.
    It has no spatial border handling because it is a pointwise LUT operation.
    """
    image = _gray_uint8(gray)
    histogram = np.bincount(image.ravel(), minlength=256)
    cdf = histogram.cumsum()
    present = cdf[cdf > 0]
    if present.size == 0 or present[0] == image.size:
        return image.copy()
    cdf_min = present[0]
    # Match OpenCV's float32 scale followed by nearest-integer conversion.  Keeping
    # the scale in float32 also reproduces its behaviour at half-integer boundaries.
    scale = np.float32(255.0 / (image.size - cdf_min))
    lookup = np.rint((cdf - cdf_min).astype(np.float32) * scale)
    return np.clip(lookup, 0, 255).astype(np.uint8)[image]


def histogram_equalize(gray: np.ndarray) -> np.ndarray:
    """Equalize the full-image histogram using OpenCV's uint8 implementation."""
    return cv2.equalizeHist(_gray_uint8(gray))


def mean_smooth(gray: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """Uniform smoothing with reflect-101 borders via shared ``conv2d``.

    Kernel sizes 3, 5, and 7 are the requested study levels: they trade noise
    reduction against widening or erasing the thin crack structures.
    """
    size = _odd_kernel_size(kernel_size)
    kernel = np.full((size, size), 1.0 / (size * size), dtype=np.float64)
    return _uint8(conv2d(_gray_uint8(gray), kernel, border="reflect101"))


def gaussian_smooth(
    gray: np.ndarray, kernel_size: int = 3, sigma: float | None = None
) -> np.ndarray:
    """Gaussian smoothing with reflect-101 borders via shared ``conv2d``.

    If omitted, sigma follows OpenCV's kernel-size heuristic, which gives an
    isotropic low-pass kernel without introducing a separately tuned variable.
    """
    size = _odd_kernel_size(kernel_size)
    default_sigma = 0.3 * ((size - 1) * 0.5 - 1) + 0.8
    sigma_value = _positive_finite(default_sigma if sigma is None else sigma, "sigma")
    kernel = gaussian_kernel(size, sigma_value)
    return _uint8(conv2d(_gray_uint8(gray), kernel, border="reflect101"))


def median_smooth(gray: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """Median smoothing using OpenCV's replicate border (``medianBlur``).

    A median suppresses isolated impulse-like texture while retaining an edge
    more strongly than averaging, so it is compared at the same 3/5/7 sizes.
    """
    return cv2.medianBlur(_gray_uint8(gray), _odd_kernel_size(kernel_size))


def laplacian_numpy(gray: np.ndarray) -> np.ndarray:
    """Return the signed 4-neighbour Laplacian with reflect-101 borders.

    The convention and border mode match ``cv2.Laplacian(..., ksize=1,
    borderType=cv2.BORDER_REFLECT_101)``; the float64 result is intentionally
    signed so callers can choose whether to sharpen or visualise it.
    """
    return conv2d(_gray_uint8(gray), LAPLACIAN_KERNEL, border="reflect101")


def laplacian_sharpen(gray: np.ndarray, amount: float = 1.0) -> np.ndarray:
    """Sharpen with ``original - amount * Laplacian`` using reflect-101 borders."""
    amount_value = _nonnegative_finite(amount, "amount")
    image = _gray_uint8(gray).astype(np.float64)
    return _uint8(image - amount_value * laplacian_numpy(gray))


def gradient_sharpen(gray: np.ndarray, amount: float = 1.0) -> np.ndarray:
    """Add Sobel gradient magnitude to sharpen crack edges (reflect-101 border)."""
    amount_value = _nonnegative_finite(amount, "amount")
    image = _gray_uint8(gray)
    grad_x = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3, borderType=cv2.BORDER_REFLECT_101)
    grad_y = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3, borderType=cv2.BORDER_REFLECT_101)
    magnitude = np.hypot(grad_x, grad_y)
    return _uint8(image.astype(np.float64) + amount_value * magnitude)


_METHODS: dict[str, Callable[..., np.ndarray]] = {
    "negative": negative,
    "log": log_transform,
    "gamma": gamma_transform,
    "contrast_stretch": contrast_stretch,
    "histogram_equalization": histogram_equalize,
    "mean": mean_smooth,
    "gaussian": gaussian_smooth,
    "median": median_smooth,
    "laplacian": laplacian_sharpen,
    "gradient": gradient_sharpen,
}


def enhance(gray: np.ndarray, method: str, **params: object) -> np.ndarray:
    """Run one named enhancement method and return a uint8 grayscale image.

    ``method`` is one of ``negative``, ``log``, ``gamma``,
    ``contrast_stretch``, ``histogram_equalization``, ``mean``, ``gaussian``,
    ``median``, ``laplacian``, or ``gradient``.
    """
    if method not in _METHODS:
        choices = ", ".join(sorted(_METHODS))
        raise ValueError(f"Unknown enhancement method {method!r}. Choose from: {choices}.")
    result = _METHODS[method](_gray_uint8(gray), **params)
    return _gray_uint8(result)


def pipeline_a_threshold(
    gray: np.ndarray, threshold: int = PIPELINE_A_THRESHOLD
) -> np.ndarray:
    """Apply Pipeline A's fixed dark-pixel baseline threshold (``gray <= 127``)."""
    if not 0 <= threshold <= 255:
        raise ValueError("threshold must lie in [0, 255].")
    return (_gray_uint8(gray) <= threshold).astype(np.uint8)


def run_smoothing_study(
    *,
    config_path: str | Path = "configs/default.yaml",
    output_csv: str | Path = "experiments/results/enhancement_kernel_study_dev.csv",
    log_path: str | Path = "experiments/log.csv",
) -> list[dict[str, float | int | str]]:
    """Score all requested smoothing kernels on the frozen development split.

    The protocol loads each image and mask at the configured working scale, smooths
    the image, then uses Pipeline A's fixed threshold 127.  It never reads the test
    split.  Each of the nine experiments is appended through ``log_run`` so the
    aggregate table and the experiment ledger agree.
    """
    config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    data_config = config["data"]
    scale = float(data_config["working_scale"])
    pairs = read_split(Path(data_config["splits_dir"]) / "dev.txt")
    rows: list[dict[str, float | int | str]] = []

    for method in SMOOTHING_METHODS:
        for kernel_size in KERNEL_SIZES:
            start = time.perf_counter()
            ious: list[float] = []
            dices: list[float] = []
            areas: list[float] = []
            for image_path, mask_path in pairs:
                gray = load_image(image_path, scale=scale)
                mask = load_mask(mask_path, scale=scale)
                prediction = pipeline_a_threshold(
                    enhance(gray, method, kernel_size=kernel_size)
                )
                ious.append(iou(prediction, mask))
                dices.append(dice(prediction, mask))
                areas.append(float(prediction.mean() * 100.0))
            elapsed = time.perf_counter() - start
            metrics = {
                "mean_iou": float(np.mean(ious)),
                "mean_dice": float(np.mean(dices)),
                "mean_predicted_crack_area_percent": float(np.mean(areas)),
            }
            log_run(
                pipeline="Pipeline A",
                stage="enhancement_kernel_study",
                method=method,
                params={
                    "kernel_size": kernel_size,
                    "threshold": PIPELINE_A_THRESHOLD,
                    "working_scale": scale,
                    "border": "reflect101" if method != "median" else "replicate",
                },
                seed=int(config["split"]["seed"]),
                time_s=elapsed,
                split="dev",
                metrics=metrics,
                log_path=log_path,
            )
            rows.append({"method": method, "kernel_size": kernel_size, **metrics})

    rows.sort(key=lambda row: float(row["mean_iou"]), reverse=True)
    destination = Path(output_csv)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def save_comparison_figure(
    *,
    config_path: str | Path = "configs/default.yaml",
    output_path: str | Path = "experiments/figures/enhancement_comparison_dev.png",
    log_path: str | Path = "experiments/log.csv",
) -> Path:
    """Save dev histograms before/after on darkest and low-contrast examples.

    The darkest development image is selected by its mean intensity.  The image with
    the smallest standard deviation is selected as a reproducible low-contrast case;
    gamma 0.7 targets shadows, while histogram equalization expands compressed tones.
    Both dev-only visual comparisons are recorded with before/after intensity summary
    metrics through :func:`src.evaluate.log_run`.
    """
    import matplotlib.pyplot as plt

    config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    data_config = config["data"]
    scale = float(data_config["working_scale"])
    pairs = read_split(Path(data_config["splits_dir"]) / "dev.txt")
    summaries: list[tuple[float, float, str]] = []
    for image_path, _ in pairs:
        gray = load_image(image_path, scale=scale)
        summaries.append((float(gray.mean()), float(gray.std()), image_path))
    darkest = min(summaries, key=lambda item: item[0])
    lowest_contrast = min(summaries, key=lambda item: item[1])
    examples = [
        ("darkest", darkest[2], "gamma", {"gamma": 0.7}),
        ("low contrast", lowest_contrast[2], "histogram_equalization", {}),
    ]

    figure, axes = plt.subplots(2, 3, figsize=(13, 8), constrained_layout=True)
    for row, (label, image_path, method, params) in enumerate(examples):
        before = load_image(image_path, scale=scale)
        start = time.perf_counter()
        after = enhance(before, method, **params)
        elapsed = time.perf_counter() - start
        stem = Path(image_path).name
        log_run(
            pipeline="Pipeline A",
            stage="enhancement_comparison",
            method=method,
            params={
                **params,
                "example": label,
                "image": stem,
                "working_scale": scale,
            },
            seed=int(config["split"]["seed"]),
            time_s=elapsed,
            split="dev",
            metrics={
                "mean_intensity_before": float(before.mean()),
                "mean_intensity_after": float(after.mean()),
                "std_intensity_before": float(before.std()),
                "std_intensity_after": float(after.std()),
            },
            log_path=log_path,
        )
        axes[row, 0].imshow(before, cmap="gray", vmin=0, vmax=255)
        axes[row, 0].set_title(f"{label}: {stem} (before)")
        axes[row, 1].imshow(after, cmap="gray", vmin=0, vmax=255)
        axes[row, 1].set_title(f"after {method.replace('_', ' ')}")
        axes[row, 2].hist(before.ravel(), bins=256, range=(0, 256), alpha=0.65, label="before")
        axes[row, 2].hist(after.ravel(), bins=256, range=(0, 256), alpha=0.65, label="after")
        axes[row, 2].set_xlim(0, 255)
        axes[row, 2].set_title("intensity histogram")
        axes[row, 2].legend()
        axes[row, 0].axis("off")
        axes[row, 1].axis("off")
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=160)
    plt.close(figure)
    return destination


def main() -> None:
    """Run the reproducible enhancement comparison and/or smoothing study on dev."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--study-dev", action="store_true", help="Run the 3/5/7 study.")
    parser.add_argument(
        "--comparison", action="store_true", help="Save before/after histograms."
    )
    args = parser.parse_args()
    if not args.study_dev and not args.comparison:
        parser.error("choose --study-dev, --comparison, or both")
    if args.comparison:
        print(f"Saved {save_comparison_figure(config_path=args.config)}")
    if args.study_dev:
        results = run_smoothing_study(config_path=args.config)
        winner = results[0]
        print(
            "Best smoothing setting: "
            f"{winner['method']} {winner['kernel_size']}x{winner['kernel_size']}, "
            f"mean IoU {winner['mean_iou']:.4f}"
        )


if __name__ == "__main__":
    main()

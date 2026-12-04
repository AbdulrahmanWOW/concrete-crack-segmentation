"""Segmentation of dark concrete cracks in grayscale uint8 images."""

from __future__ import annotations

import operator

import cv2
import numpy as np


_PREWITT_X = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=np.float32)
_ROBERTS_X = np.array([[1, 0], [0, -1]], dtype=np.float32)
_ROBERTS_Y = np.array([[0, 1], [-1, 0]], dtype=np.float32)
_LINE_CENTERS = (
    np.eye(3, dtype=bool),
    np.fliplr(np.eye(3, dtype=bool)),
    np.array([[0, 0, 0], [1, 1, 1], [0, 0, 0]], dtype=bool),
    np.array([[0, 1, 0], [0, 1, 0], [0, 1, 0]], dtype=bool),
)
_LINE_KERNELS = tuple(np.where(center, -2, 1).astype(np.float32)
                      for center in _LINE_CENTERS)
_BORDER = cv2.BORDER_REFLECT_101


def _gray_uint8(gray: np.ndarray) -> np.ndarray:
    gray = np.asarray(gray)
    if gray.ndim != 2 or gray.dtype != np.uint8 or gray.size == 0:
        raise ValueError("Expected a nonempty 2-D grayscale uint8 image")
    return gray


def sobel_magnitude_numpy(gray: np.ndarray) -> np.ndarray:
    """Return raw 3x3 Sobel magnitude with reflect padding (BORDER_REFLECT_101)."""
    pixels = np.pad(_gray_uint8(gray).astype(np.float32), 1, mode="reflect")
    top, middle, bottom = pixels[:-2], pixels[1:-1], pixels[2:]
    dx = (top[:, 2:] - top[:, :-2]
          + 2 * (middle[:, 2:] - middle[:, :-2])
          + bottom[:, 2:] - bottom[:, :-2])
    dy = (bottom[:, :-2] - top[:, :-2]
          + 2 * (bottom[:, 1:-1] - top[:, 1:-1])
          + bottom[:, 2:] - top[:, 2:])
    return np.hypot(dx, dy)


def otsu_threshold_numpy(gray: np.ndarray) -> int:
    """Return the lowest maximizing uint8 Otsu cutoff, with no border handling.

    Treat scores that differ only by floating-point roundoff as ties. OpenCV
    can choose another valid cutoff when the between-class variance is tied.
    """
    gray = _gray_uint8(gray)
    histogram = np.bincount(gray.ravel(), minlength=256)
    lower_count = histogram.cumsum()
    upper_count = gray.size - lower_count
    valid = (lower_count > 0) & (upper_count > 0)
    if not valid.any():
        return 0
    lower_sum = (histogram * np.arange(256)).cumsum(dtype=np.float64)
    difference = (lower_sum[valid] / lower_count[valid]
                  - (lower_sum[-1] - lower_sum[valid]) / upper_count[valid])
    variance = lower_count[valid].astype(float) * upper_count[valid] * difference**2
    tolerance = 8 * np.finfo(variance.dtype).eps
    tied = np.isclose(variance, variance.max(), rtol=tolerance, atol=0)
    return int(np.flatnonzero(valid)[tied.argmax()])


def _response(gray: np.ndarray, method: str, *, ksize: int, sigma: float) -> np.ndarray:
    if method == "sobel":
        return sobel_magnitude_numpy(gray) / 4
    if method in {"roberts", "prewitt"}:
        if method == "roberts":
            kernel_x, kernel_y, gain = _ROBERTS_X, _ROBERTS_Y, 1
        else:
            kernel_x, kernel_y, gain = _PREWITT_X, _PREWITT_X.T, 3
        gx = cv2.filter2D(gray, cv2.CV_32F, kernel_x, borderType=_BORDER)
        gy = cv2.filter2D(gray, cv2.CV_32F, kernel_y, borderType=_BORDER)
        return np.hypot(gx, gy) / gain
    if method == "line":
        # Off-line mean minus on-line mean favors dark line centers at four angles.
        response = np.zeros(gray.shape, dtype=np.float32)
        for kernel in _LINE_KERNELS:
            values = cv2.filter2D(gray, cv2.CV_32F, kernel, borderType=_BORDER)
            np.maximum(response, values, out=response)
        return response / 6
    source = gray.astype(np.float32)
    if method == "log":
        source = cv2.GaussianBlur(source, (ksize, ksize), sigma, borderType=_BORDER)
    return np.abs(cv2.Laplacian(source, cv2.CV_32F, ksize=1, borderType=_BORDER)) / 2


def segment(gray: np.ndarray, method: str, **params: float) -> np.ndarray:
    """Return a same-shape uint8 mask with cracks=1 and background=0.

    Global uses threshold=127 and selects intensities at or below it. Otsu
    estimates that cutoff from the image. Adaptive mean and Gaussian use an
    odd block_size (default 15) and subtract c (default 5) from the local level.
    Detectors select responses above threshold (default 20). Responses are in
    scaled grayscale contrast units: divide Sobel by 4, Prewitt by 3,
    Laplacian/LoG by 2, and line masks by 6; Roberts is unscaled. A cutoff
    of 40 therefore tests the scaled response rather than the raw kernel sum.
    LoG accepts an odd Gaussian ksize (default 5) and sigma (default 1.0).
    """
    gray = _gray_uint8(gray)
    if method in {"adaptive_mean", "adaptive_gaussian"}:
        block_size = operator.index(params.pop("block_size", 15))
        c = params.pop("c", 5)
        if params or block_size < 3 or block_size % 2 == 0 or not np.isfinite(c):
            raise ValueError("Expected an odd block_size >= 3 and finite c")
        local_method = (cv2.ADAPTIVE_THRESH_MEAN_C if method == "adaptive_mean"
                        else cv2.ADAPTIVE_THRESH_GAUSSIAN_C)
        return cv2.adaptiveThreshold(
            gray, 1, local_method, cv2.THRESH_BINARY_INV, block_size, c
        )
    if method == "otsu":
        if params:
            raise ValueError("Otsu accepts no parameters")
        return (gray <= otsu_threshold_numpy(gray)).astype(np.uint8)
    if method not in {"global", "roberts", "prewitt", "sobel", "laplacian", "log", "line"}:
        raise ValueError(f"Unknown segmentation method: {method!r}")
    threshold = params.pop("threshold", 127 if method == "global" else 20)
    ksize, sigma = 5, 1.0
    if method == "log":
        ksize = operator.index(params.pop("ksize", ksize))
        sigma = params.pop("sigma", sigma)
        if ksize < 3 or ksize % 2 == 0 or not np.isfinite(sigma) or sigma <= 0:
            raise ValueError("LoG needs an odd ksize >= 3 and a positive finite sigma")
    if params or not np.isfinite(threshold) or threshold < 0:
        raise ValueError("Expected only a finite, nonnegative threshold")
    if method == "global":
        return (gray <= threshold).astype(np.uint8)
    response = _response(gray, method, ksize=ksize, sigma=sigma)
    return (response > threshold).astype(np.uint8)

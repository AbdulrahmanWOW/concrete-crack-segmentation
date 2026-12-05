"""Seeded noise models and classical spatial restoration filters.

All public functions accept a 2-D grayscale image and return uint8 values in
[0, 255]. NumPy neighbourhood filters use edge replication at the border.
"""
from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def _gray_uint8(img: np.ndarray) -> np.ndarray:
    """Validate a grayscale image and return a uint8 view/copy."""
    image = np.asarray(img)
    if image.ndim != 2:
        raise ValueError(f"Expected a 2-D grayscale image, got {image.shape}")
    if not np.issubdtype(image.dtype, np.number) or not np.isfinite(image).all():
        raise TypeError("Image must contain finite numeric values")
    return np.clip(np.rint(image), 0, 255).astype(np.uint8)


def _rng(seed: int | None) -> np.random.Generator:
    """Create an isolated generator so calls never mutate global RNG state."""
    return np.random.default_rng(seed)


def add_gaussian(img: np.ndarray, sigma: float, seed: int | None = None) -> np.ndarray:
    """Add zero-mean Gaussian noise with intensity-domain std ``sigma``."""
    image = _gray_uint8(img)
    if sigma < 0:
        raise ValueError("sigma must be non-negative")
    noise = _rng(seed).normal(0.0, float(sigma), size=image.shape)
    return np.clip(np.rint(image.astype(np.float64) + noise), 0, 255).astype(np.uint8)


def add_salt_pepper(
    img: np.ndarray, amount: float, seed: int | None = None
) -> np.ndarray:
    """Replace ``amount`` of pixels with salt or pepper using equal probabilities."""
    image = _gray_uint8(img).copy()
    if not 0.0 <= amount <= 1.0:
        raise ValueError("amount must be in [0, 1]")
    rng = _rng(seed)
    selected = rng.random(image.shape) < amount
    salt = rng.random(image.shape) < 0.5
    image[selected & salt] = 255
    image[selected & ~salt] = 0
    return image


def add_speckle(img: np.ndarray, var: float, seed: int | None = None) -> np.ndarray:
    """Add multiplicative zero-mean Gaussian speckle with variance ``var``."""
    image = _gray_uint8(img).astype(np.float64)
    if var < 0:
        raise ValueError("var must be non-negative")
    noise = _rng(seed).normal(0.0, np.sqrt(var), size=image.shape)
    return np.clip(np.rint(image * (1.0 + noise)), 0, 255).astype(np.uint8)


def add_poisson(img: np.ndarray, seed: int | None = None) -> np.ndarray:
    """Apply signal-dependent Poisson noise, preserving the 8-bit intensity range."""
    image = _gray_uint8(img).astype(np.float64)
    # A power-of-two photon scale keeps the mapping stable and is at least 256.
    peak = float(2 ** int(np.ceil(np.log2(max(float(image.max()), 1.0)))))
    noisy = _rng(seed).poisson(image * (peak / 255.0)) * (255.0 / peak)
    return np.clip(np.rint(noisy), 0, 255).astype(np.uint8)


def _window_view(img: np.ndarray, ksize: int) -> np.ndarray:
    """Return ksize windows after edge-replication padding."""
    if int(ksize) != ksize or ksize < 1 or ksize % 2 == 0:
        raise ValueError("ksize must be a positive odd integer")
    radius = int(ksize) // 2
    padded = np.pad(img, ((radius, radius), (radius, radius)), mode="edge")
    return sliding_window_view(padded, (int(ksize), int(ksize)))


def median_filter_numpy(img: np.ndarray, ksize: int = 3) -> np.ndarray:
    """Median filter implemented with NumPy; border pixels are replicated."""
    image = _gray_uint8(img)
    windows = _window_view(image, ksize)
    return np.median(windows, axis=(-2, -1)).astype(np.uint8)


def min_filter_numpy(img: np.ndarray, ksize: int = 3) -> np.ndarray:
    """Minimum filter implemented with NumPy and replicate borders."""
    image = _gray_uint8(img)
    return _window_view(image, ksize).min(axis=(-2, -1)).astype(np.uint8)


def max_filter_numpy(img: np.ndarray, ksize: int = 3) -> np.ndarray:
    """Maximum filter implemented with NumPy and replicate borders."""
    image = _gray_uint8(img)
    return _window_view(image, ksize).max(axis=(-2, -1)).astype(np.uint8)


def denoise(
    gray: np.ndarray, method: str, ksize: int = 3, **params: float
) -> np.ndarray:
    """Apply a spatial restoration filter and return grayscale uint8 [0, 255].

    Supported methods: arithmetic, geometric, median, max, min, midpoint,
    alpha_trimmed. Arithmetic/geometric filters use reflect101 borders through
    ``src.ops.correlate2d``; order-statistic filters use replicate borders.
    """
    image = _gray_uint8(gray)
    windows = None
    name = method.lower().replace("-", "_")
    if name in {"median", "max", "min", "midpoint", "alpha_trimmed"}:
        windows = _window_view(image, ksize).astype(np.float64)
    if name == "median":
        result = np.median(windows, axis=(-2, -1))
    elif name == "max":
        result = windows.max(axis=(-2, -1))
    elif name == "min":
        result = windows.min(axis=(-2, -1))
    elif name == "midpoint":
        result = (windows.max(axis=(-2, -1)) + windows.min(axis=(-2, -1))) / 2.0
    elif name == "alpha_trimmed":
        trim = int(params.get("d", 2))
        flat = np.sort(windows.reshape(*windows.shape[:2], -1), axis=-1)
        if trim < 0 or trim >= flat.shape[-1] or trim % 2:
            raise ValueError("alpha-trimmed d must be even and in [0, ksize**2)")
        result = flat[..., trim // 2:flat.shape[-1] - trim // 2 or None].mean(axis=-1)
    elif name in {"arithmetic", "mean", "geometric"}:
        if int(ksize) != ksize or ksize < 1 or ksize % 2 == 0:
            raise ValueError("ksize must be a positive odd integer")
        radius = int(ksize) // 2
        # np.pad(mode="reflect") matches OpenCV BORDER_REFLECT_101.
        if name in {"arithmetic", "mean"}:
            padded = np.pad(image.astype(np.float64), radius, mode="reflect")
            result = sliding_window_view(padded, (ksize, ksize)).mean(axis=(-2, -1))
        else:
            eps = float(params.get("epsilon", 1.0))
            if eps <= 0:
                raise ValueError("epsilon must be positive")
            logged = np.log(image.astype(np.float64) + eps)
            padded = np.pad(logged, radius, mode="reflect")
            result = np.exp(sliding_window_view(padded, (ksize, ksize)).mean(
                axis=(-2, -1))) - eps
    else:
        raise ValueError(f"Unknown denoising method: {method}")
    return np.clip(np.rint(result), 0, 255).astype(np.uint8)

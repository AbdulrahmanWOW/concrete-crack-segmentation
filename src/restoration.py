"""Seeded noise models and classical spatial restoration filters.

Owner: Restoration and Frequency Engineer.

All public functions take a 2-D grayscale image and return ``uint8`` values in
[0, 255]. Input is converted with the project's shared ``src.data._to_uint8``: ``uint8``
passes through, integer and float images in [0, 255] are rounded, floats in [0, 1] are
scaled by 255, and anything else (NaN, negative or out-of-range values) raises instead of
being clipped silently.

Border handling (the names match ``src.ops``):

* Mean-type filters (``arithmetic``, ``geometric``) use ``src.ops.correlate2d`` with the
  ``reflect101`` border, so they agree with ``cv2.blur`` and with the enhancement code.
* Order-statistic filters (``median``, ``min``, ``max``, ``midpoint``, ``alpha_trimmed``)
  replicate the edge pixels, which is what ``cv2.medianBlur`` and
  ``scipy.ndimage`` with ``mode="nearest"`` do.
"""
from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from src.data import _to_uint8
from src.ops import correlate2d

DENOISE_METHODS = (
    "arithmetic", "geometric", "median", "max", "min", "midpoint", "alpha_trimmed",
)
# Keyword arguments each method accepts through ``denoise(..., **params)``.
_METHOD_PARAMS = {"geometric": {"epsilon"}, "alpha_trimmed": {"d"}}


def _gray_uint8(img: np.ndarray) -> np.ndarray:
    """Validate a 2-D grayscale image and return it as ``uint8``.

    The conversion is delegated to ``src.data._to_uint8`` so every module treats float
    images the same way (scale [0, 1], accept [0, 255], raise otherwise).
    """
    image = np.asarray(img)
    if image.ndim != 2:
        raise ValueError(f"Expected a 2-D grayscale image, got {image.shape}")
    if not np.issubdtype(image.dtype, np.number):
        raise TypeError(f"Image must have a numeric dtype, got {image.dtype}")
    return _to_uint8(image)


def _rng(seed: int | None) -> np.random.Generator:
    """Create an isolated generator so calls never mutate global RNG state."""
    return np.random.default_rng(seed)


def add_gaussian(img: np.ndarray, sigma: float, seed: int | None = None) -> np.ndarray:
    """Add zero-mean Gaussian noise with intensity-domain std ``sigma`` (gray levels)."""
    image = _gray_uint8(img)
    if sigma < 0:
        raise ValueError("sigma must be non-negative")
    noise = _rng(seed).normal(0.0, float(sigma), size=image.shape)
    return np.clip(np.rint(image.astype(np.float64) + noise), 0, 255).astype(np.uint8)


def add_salt_pepper(
    img: np.ndarray, amount: float, seed: int | None = None
) -> np.ndarray:
    """Replace ``amount`` of the pixels with salt (255) or pepper (0), equally likely."""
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
    """Add multiplicative zero-mean Gaussian speckle: ``I * (1 + n)``, ``n ~ N(0, var)``."""
    image = _gray_uint8(img).astype(np.float64)
    if var < 0:
        raise ValueError("var must be non-negative")
    noise = _rng(seed).normal(0.0, np.sqrt(var), size=image.shape)
    return np.clip(np.rint(image * (1.0 + noise)), 0, 255).astype(np.uint8)


def add_poisson(
    img: np.ndarray, seed: int | None = None, peak: float = 255.0
) -> np.ndarray:
    """Apply signal-dependent Poisson (shot) noise with a fixed, image-independent scale.

    A pixel of gray level ``I`` is the expected photon count ``I * peak / 255`` and the
    observed count is drawn from a Poisson distribution, then scaled back to gray levels:
    ``out = Poisson(I * peak / 255) * 255 / peak``. The result has mean ``I`` and
    variance ``I * 255 / peak``, so the noise level depends only on the pixel's own value
    and on ``peak``, never on other pixels in the image. (An earlier version derived the
    scale from ``image.max()``, which made a dark image much noisier than a bright one
    with identical pixel values.)

    Args:
        img: 2-D grayscale image.
        seed: seed for an isolated generator, for reproducible noise.
        peak: photon count that corresponds to gray level 255. The default 255 treats
            each gray value as a photon count (``rng.poisson(image)``); a larger peak
            gives weaker noise, a smaller peak stronger noise. Must be positive.
    """
    image = _gray_uint8(img).astype(np.float64)
    if not peak > 0:
        raise ValueError("peak must be positive")
    noisy = _rng(seed).poisson(image * (peak / 255.0)) * (255.0 / peak)
    return np.clip(np.rint(noisy), 0, 255).astype(np.uint8)


def _check_ksize(ksize: int) -> int:
    """Return ``ksize`` as an int, requiring a positive odd integer."""
    if int(ksize) != ksize or ksize < 1 or ksize % 2 == 0:
        raise ValueError("ksize must be a positive odd integer")
    return int(ksize)


def _window_view(img: np.ndarray, ksize: int) -> np.ndarray:
    """Return a ``(H, W, ksize, ksize)`` read-only view after edge-replication padding.

    The view shares memory with the padded image, so nothing of size ``H * W * ksize**2``
    is allocated until a caller copies it.
    """
    size = _check_ksize(ksize)
    radius = size // 2
    padded = np.pad(img, ((radius, radius), (radius, radius)), mode="edge")
    return sliding_window_view(padded, (size, size))


def median_filter_numpy(img: np.ndarray, ksize: int = 3) -> np.ndarray:
    """Median filter implemented with NumPy; border pixels are replicated.

    The windows stay ``uint8`` (no float64 copy), so the temporary array holds
    ``H * W * ksize**2`` bytes. ``ksize**2`` is odd, so the median is an exact member
    of the window and the result equals ``cv2.medianBlur``.
    """
    image = _gray_uint8(img)
    windows = _window_view(image, ksize)
    return np.median(windows, axis=(-2, -1)).astype(np.uint8)


def min_filter_numpy(img: np.ndarray, ksize: int = 3) -> np.ndarray:
    """Minimum filter implemented with NumPy and replicate borders."""
    image = _gray_uint8(img)
    return _window_view(image, ksize).min(axis=(-2, -1))


def max_filter_numpy(img: np.ndarray, ksize: int = 3) -> np.ndarray:
    """Maximum filter implemented with NumPy and replicate borders."""
    image = _gray_uint8(img)
    return _window_view(image, ksize).max(axis=(-2, -1))


def _mean_filter(image: np.ndarray, ksize: int) -> np.ndarray:
    """Box mean through the shared ``correlate2d`` (reflect101 border), float64."""
    size = _check_ksize(ksize)
    return correlate2d(image, np.ones((size, size)) / (size * size))


def _alpha_trimmed_mean(image: np.ndarray, ksize: int, d: int) -> np.ndarray:
    """Mean of each window after dropping its ``d / 2`` lowest and ``d / 2`` highest values.

    The sort and the mean run on ``uint8`` windows (mean accumulated in float64), so no
    float64 copy of the ``H * W * ksize**2`` window stack is made.
    """
    windows = _window_view(image, ksize)
    height, width = windows.shape[:2]
    count = windows.shape[2] * windows.shape[3]
    if d != int(d) or d < 0 or d >= count or d % 2:
        raise ValueError("alpha-trimmed d must be an even integer in [0, ksize**2)")
    half = int(d) // 2
    ordered = np.sort(windows.reshape(height, width, count), axis=-1)
    return ordered[..., half:count - half].mean(axis=-1, dtype=np.float64)


def denoise(
    gray: np.ndarray, method: str, ksize: int = 3, **params: float
) -> np.ndarray:
    """Apply a spatial restoration filter and return grayscale ``uint8`` [0, 255].

    Args:
        gray: 2-D grayscale image.
        method: one of ``arithmetic`` (alias ``mean``), ``geometric``, ``median``,
            ``max``, ``min``, ``midpoint`` or ``alpha_trimmed``.
        ksize: positive odd window side.
        **params: method-specific options; anything a method does not use is rejected
            with ``TypeError`` instead of being ignored.

            * ``geometric``: ``epsilon`` (default 1.0). The filter computes
              ``exp(mean(log(I + epsilon))) - epsilon``, i.e. the geometric mean of
              the *shifted* values. The shift keeps ``log`` finite on black pixels; the
              plain geometric mean is exactly 0 for any window that holds one pepper
              (0) pixel, whereas with the shift a single 0 only lowers the result. A
              flat window keeps its value for every ``epsilon``. Smaller ``epsilon``
              approaches the textbook filter (and its sensitivity to pepper noise);
              larger ``epsilon`` approaches the arithmetic mean.
            * ``alpha_trimmed``: ``d`` (default 2), an even integer in
              ``[0, ksize**2)``. The ``d / 2`` lowest and ``d / 2`` highest window
              values are dropped before averaging, so ``d = 0`` is the mean and
              ``d = ksize**2 - 1`` is the median.

    Border handling: ``arithmetic`` and ``geometric`` use ``src.ops.correlate2d`` with
    ``reflect101`` (the shared op, so the border matches ``cv2.blur``); the
    order-statistic filters replicate the edge (matching ``cv2.medianBlur``).
    """
    name = method.lower().replace("-", "_")
    if name == "mean":
        name = "arithmetic"
    if name not in DENOISE_METHODS:
        raise ValueError(f"Unknown denoising method: {method}")
    unexpected = set(params) - _METHOD_PARAMS.get(name, set())
    if unexpected:
        raise TypeError(
            f"denoise({name!r}) got unexpected keyword argument(s) "
            f"{sorted(unexpected)}; it accepts {sorted(_METHOD_PARAMS.get(name, set()))}"
        )
    _check_ksize(ksize)
    image = _gray_uint8(gray)

    if name == "median":
        return median_filter_numpy(image, ksize)
    if name == "min":
        return min_filter_numpy(image, ksize)
    if name == "max":
        return max_filter_numpy(image, ksize)
    if name == "midpoint":
        low = min_filter_numpy(image, ksize).astype(np.float64)
        high = max_filter_numpy(image, ksize).astype(np.float64)
        result = (low + high) / 2.0
    elif name == "alpha_trimmed":
        result = _alpha_trimmed_mean(image, ksize, params.get("d", 2))
    elif name == "arithmetic":
        result = _mean_filter(image, ksize)
    else:  # geometric
        eps = float(params.get("epsilon", 1.0))
        if eps <= 0:
            raise ValueError("epsilon must be positive")
        result = np.exp(_mean_filter(np.log(image.astype(np.float64) + eps), ksize)) - eps
    return np.clip(np.rint(result), 0, 255).astype(np.uint8)

"""Fourier transforms, centred spectra, and classical frequency filters."""
from __future__ import annotations

import numpy as np


def _gray_float(img: np.ndarray) -> np.ndarray:
    """Validate a grayscale image and convert it to float64."""
    image = np.asarray(img)
    if image.ndim != 2:
        raise ValueError(f"Expected a 2-D grayscale image, got {image.shape}")
    if not np.issubdtype(image.dtype, np.number) or not np.isfinite(image).all():
        raise TypeError("Image must contain finite numeric values")
    return image.astype(np.float64)


def dft(img: np.ndarray) -> np.ndarray:
    """Return the unshifted 2-D discrete Fourier transform as complex128."""
    return np.fft.fft2(_gray_float(img))


def centred_spectrum(img_or_transform: np.ndarray) -> np.ndarray:
    """Return centred log-magnitude spectrum ``log(1 + abs(fftshift(F)))``."""
    values = np.asarray(img_or_transform)
    transform = dft(values) if not np.iscomplexobj(values) else values
    if transform.ndim != 2:
        raise ValueError("Fourier transform must be 2-D")
    return np.log1p(np.abs(np.fft.fftshift(transform)))


def inverse_dft(transform: np.ndarray, output_uint8: bool = False) -> np.ndarray:
    """Invert a 2-D DFT; optionally round and clip to uint8 [0, 255]."""
    values = np.asarray(transform)
    if values.ndim != 2 or not np.iscomplexobj(values):
        raise ValueError("transform must be a 2-D complex array")
    image = np.fft.ifft2(values).real
    if output_uint8:
        return np.clip(np.rint(image), 0, 255).astype(np.uint8)
    return image


def frequency_mask(
    shape: tuple[int, int], cutoff: float, filter_type: str = "gaussian",
    pass_type: str = "low", order: int = 2,
) -> np.ndarray:
    """Build an ideal, Butterworth, or Gaussian low/high-pass mask.

    ``cutoff`` is measured in cycles per image (DFT-bin radius), and must be
    positive. High-pass masks are one minus their low-pass counterparts.
    """
    if len(shape) != 2 or min(shape) <= 0:
        raise ValueError("shape must contain two positive dimensions")
    if cutoff <= 0:
        raise ValueError("cutoff must be positive")
    if int(order) != order or order < 1:
        raise ValueError("order must be a positive integer")
    if pass_type not in {"low", "high"}:
        raise ValueError("pass_type must be 'low' or 'high'")
    rows, cols = shape
    y, x = np.ogrid[:rows, :cols]
    distance = np.sqrt((y - rows // 2) ** 2 + (x - cols // 2) ** 2)
    name = filter_type.lower()
    if name == "ideal":
        low = (distance <= cutoff).astype(np.float64)
    elif name == "butterworth":
        low = 1.0 / (1.0 + (distance / cutoff) ** (2 * int(order)))
    elif name == "gaussian":
        low = np.exp(-(distance ** 2) / (2.0 * cutoff ** 2))
    else:
        raise ValueError(f"Unknown frequency filter: {filter_type}")
    return low if pass_type == "low" else 1.0 - low


def apply_frequency_filter(
    img: np.ndarray, filter_type: str = "gaussian", cutoff: float = 20.0,
    pass_type: str = "low", order: int = 2,
) -> np.ndarray:
    """Filter an image in the frequency domain and return float64 spatial output."""
    image = _gray_float(img)
    transform = np.fft.fftshift(np.fft.fft2(image))
    mask = frequency_mask(image.shape, cutoff, filter_type, pass_type, order)
    restored = np.fft.ifft2(np.fft.ifftshift(transform * mask)).real
    return restored


def low_pass(
    img: np.ndarray, filter_type: str = "gaussian", cutoff: float = 20.0,
    order: int = 2,
) -> np.ndarray:
    """Convenience wrapper for a low-pass frequency filter."""
    return apply_frequency_filter(img, filter_type, cutoff, "low", order)


def high_pass(
    img: np.ndarray, filter_type: str = "gaussian", cutoff: float = 20.0,
    order: int = 2,
) -> np.ndarray:
    """Convenience wrapper for a high-pass frequency filter."""
    return apply_frequency_filter(img, filter_type, cutoff, "high", order)

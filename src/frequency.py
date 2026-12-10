"""Fourier transforms, centred spectra, and classical frequency filters.

Owner: Restoration and Frequency Engineer.

Frequencies are **normalised** to cycles per pixel (``np.fft.fftfreq``), not measured in
DFT bins. A bin is ``1 / rows`` cycles/pixel vertically but ``1 / cols`` horizontally, so a
cutoff given in bins would blur a non-square image more along one axis than the other.
With cycles/pixel a circular mask is isotropic in the image plane, and one cutoff value
means the same smoothing for any image size. Nyquist is 0.5 cycles/pixel on each axis.

A spatial Gaussian of standard deviation ``sigma`` pixels corresponds to a frequency
Gaussian with ``cutoff = 1 / (2 * pi * sigma)`` cycles/pixel; see
:func:`spatial_sigma_to_cutoff`.
"""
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


def spatial_sigma_to_cutoff(sigma: float) -> float:
    """Return the frequency-Gaussian cutoff (cycles/pixel) matching a spatial Gaussian.

    The Fourier transform of ``exp(-x^2 / (2 sigma^2))`` is proportional to
    ``exp(-2 pi^2 sigma^2 f^2) = exp(-f^2 / (2 D0^2))``, so ``D0 = 1 / (2 pi sigma)``.
    Use the result as ``cutoff`` for ``filter_type="gaussian"`` to compare a spatial and
    a frequency-domain Gaussian of the same smoothing strength. For ``sigma = 1.2`` it is
    about 0.133 cycles/pixel (100 DFT bins on 756 rows, 134 on 1008 columns).
    """
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    return 1.0 / (2.0 * np.pi * float(sigma))


def frequency_mask(
    shape: tuple[int, int], cutoff: float, filter_type: str = "gaussian",
    pass_type: str = "low", order: int = 2,
) -> np.ndarray:
    """Build a centred ideal, Butterworth, or Gaussian low/high-pass mask.

    The mask is laid out like ``np.fft.fftshift(np.fft.fft2(image))`` (zero frequency at
    index ``(rows // 2, cols // 2)``). Distance from the centre is the radial frequency
    ``sqrt(fy^2 + fx^2)`` in cycles/pixel, with ``fy`` and ``fx`` from ``np.fft.fftfreq``,
    so the mask is circular in the image plane even for non-square shapes.

    Args:
        shape: ``(rows, cols)`` of the image.
        cutoff: cutoff frequency ``D0`` in cycles/pixel, must be positive. For the ideal
            filter it is the passband radius (inclusive, up to rounding error); for
            Butterworth the radius where the response is 0.5; for the Gaussian the
            standard deviation, where the response is ``exp(-1/2) = 0.607``.
        filter_type: ``"ideal"``, ``"butterworth"`` or ``"gaussian"``.
        pass_type: ``"low"`` or ``"high"``; high-pass is one minus the low-pass mask.
        order: Butterworth order (positive integer); ignored by the other types.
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
    fy = np.fft.fftshift(np.fft.fftfreq(rows))[:, None]
    fx = np.fft.fftshift(np.fft.fftfreq(cols))[None, :]
    distance = np.hypot(fy, fx)
    name = filter_type.lower()
    if name == "ideal":
        # The relative tolerance makes a bin exactly on the cutoff count as inside, even
        # though k / n is not exactly representable in floating point.
        low = (distance <= cutoff * (1.0 + 1e-9)).astype(np.float64)
    elif name == "butterworth":
        low = 1.0 / (1.0 + (distance / cutoff) ** (2 * int(order)))
    elif name == "gaussian":
        low = np.exp(-(distance ** 2) / (2.0 * cutoff ** 2))
    else:
        raise ValueError(f"Unknown frequency filter: {filter_type}")
    return low if pass_type == "low" else 1.0 - low


def apply_frequency_filter(
    img: np.ndarray, filter_type: str = "gaussian", cutoff: float = 0.1,
    pass_type: str = "low", order: int = 2, pad: bool = True,
) -> np.ndarray:
    """Filter an image in the frequency domain and return float64 spatial output.

    ``cutoff`` is in cycles/pixel (see :func:`frequency_mask`), so it means the same
    smoothing whatever the padded size. The output is not rounded or clipped.

    Filtering by DFT multiplication is circular: without padding, content near one edge
    leaks to the opposite edge. With ``pad=True`` (default) the image is first padded to
    twice its size (``P = 2M``, ``Q = 2N``) with ``np.pad(mode="reflect")``, which is the
    ``reflect101`` border of ``src.ops``, filtered, and cropped back. The wrap-around then
    lands in mirrored content, and the border matches the spatial filters.
    """
    image = _gray_float(img)
    rows, cols = image.shape
    if pad:
        if min(rows, cols) < 2:
            raise ValueError("pad=True needs an image of at least 2 x 2 pixels")
        top, left = rows // 2, cols // 2
        work = np.pad(image, ((top, rows - top), (left, cols - left)), mode="reflect")
    else:
        work = image
    transform = np.fft.fftshift(np.fft.fft2(work))
    mask = frequency_mask(work.shape, cutoff, filter_type, pass_type, order)
    restored = np.fft.ifft2(np.fft.ifftshift(transform * mask)).real
    if pad:
        restored = restored[top:top + rows, left:left + cols]
    return restored


def low_pass(
    img: np.ndarray, filter_type: str = "gaussian", cutoff: float = 0.1,
    order: int = 2,
) -> np.ndarray:
    """Convenience wrapper for a low-pass frequency filter (cutoff in cycles/pixel)."""
    return apply_frequency_filter(img, filter_type, cutoff, "low", order)


def high_pass(
    img: np.ndarray, filter_type: str = "gaussian", cutoff: float = 0.1,
    order: int = 2,
) -> np.ndarray:
    """Convenience wrapper for a high-pass frequency filter (cutoff in cycles/pixel)."""
    return apply_frequency_filter(img, filter_type, cutoff, "high", order)

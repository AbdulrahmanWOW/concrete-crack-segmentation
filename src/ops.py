"""Shared NumPy building blocks for spatial filtering.

Owner: Tech Lead. The enhancement and restoration filters build on these functions.

- ``correlate2d``: sliding-window sum of products, equal to ``cv2.filter2D``.
- ``conv2d``: true convolution (kernel rotated by 180 degrees), as in the textbook.
- ``gaussian_kernel``: normalised 2-D Gaussian, equal to the outer product of
  ``cv2.getGaussianKernel`` with itself.

Border modes (the same names are used everywhere in ``src``):

=============  ========================  ==========================
``border``     NumPy ``np.pad`` mode     OpenCV border type
=============  ========================  ==========================
``reflect101`` ``"reflect"``             ``cv2.BORDER_REFLECT_101``
``replicate``  ``"edge"``                ``cv2.BORDER_REPLICATE``
``constant``   ``"constant"`` (zeros)    ``cv2.BORDER_CONSTANT``
=============  ========================  ==========================

``reflect101`` is the default because it is OpenCV's default (``BORDER_DEFAULT``): it
does not add the dark frame that zero padding gives, and unlike ``replicate`` it does
not repeat the edge pixel, so a smoothed border stays close to the image content.
"""

from __future__ import annotations

import numpy as np

BORDER_MODES = {
    "reflect101": "reflect",
    "replicate": "edge",
    "constant": "constant",
}


def _check_kernel(kernel: np.ndarray) -> np.ndarray:
    """Return the kernel as float64 and require a 2-D kernel with odd sides."""
    weights = np.asarray(kernel, dtype=np.float64)
    if weights.ndim != 2:
        raise ValueError(f"kernel must be 2-D, got {weights.ndim}-D")
    if weights.shape[0] % 2 == 0 or weights.shape[1] % 2 == 0:
        raise ValueError(f"kernel sides must be odd so it has a centre, got {weights.shape}")
    return weights


def correlate2d(img: np.ndarray, kernel: np.ndarray, border: str = "reflect101") -> np.ndarray:
    """Return the correlation of a gray image with a kernel.

    ``out[y, x] = sum_{i, j} kernel[i, j] * img[y + i - a, x + j - b]`` where
    ``(a, b)`` is the kernel centre. This is what ``cv2.filter2D`` computes.

    Args:
        img: 2-D gray image of any numeric dtype (e.g. ``uint8`` 0-255 or float64);
            it is converted to float64 first.
        kernel: 2-D kernel with odd height and width; the anchor is its centre.
        border: ``"reflect101"`` (default), ``"replicate"`` or ``"constant"`` (zeros).

    Returns:
        float64 array with the shape of ``img``. Values are not clipped or rounded, so
        the range depends on the kernel (e.g. 0-255 for a normalised smoothing kernel on
        a ``uint8`` image, negative values for a derivative kernel).
    """
    image = np.asarray(img, dtype=np.float64)
    if image.ndim != 2:
        raise ValueError(f"img must be a 2-D gray image, got {image.ndim}-D")
    if border not in BORDER_MODES:
        raise ValueError(f"border must be one of {sorted(BORDER_MODES)}, got {border!r}")
    weights = _check_kernel(kernel)

    half_h, half_w = weights.shape[0] // 2, weights.shape[1] // 2
    padded = np.pad(image, ((half_h, half_h), (half_w, half_w)), mode=BORDER_MODES[border])
    height, width = image.shape
    out = np.zeros_like(image)
    # Add one shifted copy of the image per kernel weight: kh * kw array operations
    # instead of a Python loop over every pixel.
    for i in range(weights.shape[0]):
        for j in range(weights.shape[1]):
            if weights[i, j] != 0.0:
                out += weights[i, j] * padded[i:i + height, j:j + width]
    return out


def conv2d(img: np.ndarray, kernel: np.ndarray, border: str = "reflect101") -> np.ndarray:
    """Return the convolution of a gray image with a kernel.

    ``out[y, x] = sum_{i, j} kernel[i, j] * img[y - i + a, x - j + b]``, i.e. correlation
    with the kernel rotated by 180 degrees. It equals
    ``cv2.filter2D(img, -1, cv2.flip(kernel, -1), borderType=...)``. For symmetric
    kernels (box, Gaussian, Laplacian) convolution and correlation give the same result;
    for derivative kernels such as Sobel the sign of the response flips.

    Args:
        img: 2-D gray image of any numeric dtype; converted to float64 first.
        kernel: 2-D kernel with odd height and width; the anchor is its centre.
        border: ``"reflect101"`` (default), ``"replicate"`` or ``"constant"`` (zeros).

    Returns:
        float64 array with the shape of ``img``, not clipped or rounded.
    """
    return correlate2d(img, _check_kernel(kernel)[::-1, ::-1], border=border)


def gaussian_kernel(size: int, sigma: float) -> np.ndarray:
    """Return a normalised ``size x size`` Gaussian kernel.

    ``G(x, y) = exp(-(x^2 + y^2) / (2 sigma^2))`` for ``x, y`` in
    ``-(size // 2) .. size // 2``, divided by its sum so the weights add up to 1 and a
    flat image keeps its gray level. It is built as the outer product of the 1-D kernel
    with itself, so it equals ``np.outer(g, g)`` with ``g = cv2.getGaussianKernel(size,
    sigma)``.

    Args:
        size: odd positive kernel side. About ``6 * sigma`` rounded up to an odd number
            keeps almost all of the Gaussian's weight (+-3 sigma).
        sigma: standard deviation in pixels, must be positive. (OpenCV derives sigma
            from the size when ``sigma <= 0``; here it must be given explicitly so the
            choice is visible in the config.)

    Returns:
        float64 array of shape ``(size, size)``, values in (0, 1], summing to 1.
    """
    if int(size) != size or size < 1 or size % 2 == 0:
        raise ValueError(f"size must be an odd positive integer, got {size}")
    if sigma <= 0:
        raise ValueError(f"sigma must be positive, got {sigma}")
    half = int(size) // 2
    x = np.arange(-half, half + 1, dtype=np.float64)
    g = np.exp(-(x * x) / (2.0 * sigma * sigma))
    g /= g.sum()
    return np.outer(g, g)

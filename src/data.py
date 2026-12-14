"""Image loading, reproducible data splits, and controlled degradation."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np
import yaml


Pair = tuple[str, str]
IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff"}


def _to_uint8(image: np.ndarray) -> np.ndarray:
    """Convert an image to uint8 without silently wrapping its values."""
    if image.dtype == np.uint8:
        return image
    if np.issubdtype(image.dtype, np.integer):
        if np.issubdtype(image.dtype, np.signedinteger) and image.min() < 0:
            raise ValueError("Image contains negative intensity values")
        if image.size and image.max() <= 255:
            return image.astype(np.uint8)
        max_value = np.iinfo(image.dtype).max
        if max_value <= 255:
            return image.astype(np.uint8)
        return np.rint(image.astype(np.float64) * (255.0 / max_value)).astype(
            np.uint8
        )
    if np.issubdtype(image.dtype, np.floating):
        values = image.astype(np.float64)
        if not np.isfinite(values).all():
            raise ValueError("Image contains NaN or infinite values")
        if values.size and values.min() >= 0 and values.max() <= 1:
            values *= 255.0
        if values.size and (values.min() < 0 or values.max() > 255):
            raise ValueError("Floating-point image values must be in [0, 1] or [0, 255]")
        return np.rint(values).astype(np.uint8)
    raise TypeError(f"Unsupported image dtype: {image.dtype}")


def _read(
    path: str | Path,
    flags: int = cv2.IMREAD_UNCHANGED,
) -> np.ndarray:
    """Read an image and raise a useful error when the path cannot be decoded."""
    image = cv2.imread(str(path), flags)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return image


def _resize(
    image: np.ndarray,
    size: tuple[int, int] | None,
    method: int,
    scale: float = 1.0,
) -> np.ndarray:
    """Resize to a fixed (width, height) or by a preserved-aspect scale factor."""
    if size is None and scale == 1.0:
        return image
    if size is not None and scale != 1.0:
        raise ValueError("Pass either size or scale, not both")
    if size is None:
        if scale <= 0:
            raise ValueError("Resize scale must be positive")
        height = max(1, round(image.shape[0] * scale))
        width = max(1, round(image.shape[1] * scale))
    else:
        width, height = size
    if width <= 0 or height <= 0:
        raise ValueError("Resize width and height must be positive")
    return cv2.resize(image, (width, height), interpolation=method)


def load_image(
    path: str | Path,
    size: tuple[int, int] | None = None,
    scale: float = 1.0,
) -> np.ndarray:
    """Load grayscale uint8 [0, 255], resizing with INTER_AREA."""
    # Unlike IMREAD_UNCHANGED, these flags honor JPEG EXIF orientation while
    # retaining the source bit depth. Several source photos rely on EXIF rotate.
    image = _to_uint8(
        _read(path, cv2.IMREAD_ANYCOLOR | cv2.IMREAD_ANYDEPTH)
    )
    if image.ndim == 2:
        gray = image
    elif image.ndim == 3 and image.shape[2] == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    elif image.ndim == 3 and image.shape[2] == 4:
        gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    else:
        raise ValueError(f"Expected grayscale, BGR, or BGRA image; got {image.shape}")
    return np.ascontiguousarray(_resize(gray, size, cv2.INTER_AREA, scale))


def load_mask(
    path: str | Path,
    size: tuple[int, int] | None = None,
    scale: float = 1.0,
) -> np.ndarray:
    """Load binary uint8 {0, 1}, resizing with INTER_NEAREST."""
    mask = _to_uint8(_read(path))
    if mask.ndim == 3 and mask.shape[2] == 3:
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
    elif mask.ndim == 3 and mask.shape[2] == 4:
        mask = cv2.cvtColor(mask, cv2.COLOR_BGRA2GRAY)
    elif mask.ndim != 2:
        raise ValueError(f"Expected grayscale, BGR, or BGRA mask; got {mask.shape}")
    mask = _resize(mask, size, cv2.INTER_NEAREST, scale)
    return np.ascontiguousarray((mask > 127).astype(np.uint8))


# ITU-R BT.601 luma weights (Y = 0.299 R + 0.587 G + 0.114 B), the ones cv2.cvtColor
# uses. For uint8 input OpenCV works in 15-bit fixed point: each weight times 2^15,
# rounded so the three add up to exactly 2^15 = 32768 (a white pixel stays 255).
_GRAY_SHIFT = 15
_GRAY_WEIGHTS_FIXED = (3735, 19235, 9798)  # B, G, R
_GRAY_WEIGHTS_FLOAT = (0.114, 0.587, 0.299)  # B, G, R


def bgr_to_gray(image: np.ndarray) -> np.ndarray:
    """Convert a BGR image to gray with the BT.601 weights, in NumPy.

    ``Y = 0.299 R + 0.587 G + 0.114 B``. Equal to ``cv2.cvtColor(image,
    cv2.COLOR_BGR2GRAY)``: for ``uint8`` input bit for bit, because it uses OpenCV's
    15-bit fixed-point weights ``(3735 B + 19235 G + 9798 R + 2^14) >> 15``, where adding
    ``2^14`` (half of ``2^15``) before the shift rounds to the nearest integer; for
    floating-point input up to rounding error.

    Args:
        image: ``H x W x 3`` array in OpenCV's B, G, R channel order, ``uint8`` 0-255 or
            float32/float64 in any range. A pixel-wise operation, so there is no border.

    Returns:
        ``H x W`` array with the input dtype: ``uint8`` 0-255, or float with the input's
        range.
    """
    array = np.asarray(image)
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError(f"Expected an H x W x 3 BGR image, got shape {array.shape}")
    if array.dtype == np.uint8:
        channels = array.astype(np.int32)
        blue, green, red = (channels[..., index] for index in range(3))
        weight_b, weight_g, weight_r = _GRAY_WEIGHTS_FIXED
        total = weight_b * blue + weight_g * green + weight_r * red
        rounded = (total + (1 << (_GRAY_SHIFT - 1))) >> _GRAY_SHIFT
        return rounded.astype(np.uint8)
    if np.issubdtype(array.dtype, np.floating):
        weight_b, weight_g, weight_r = _GRAY_WEIGHTS_FLOAT
        gray = (weight_b * array[..., 0] + weight_g * array[..., 1]
                + weight_r * array[..., 2])
        return gray.astype(array.dtype)
    raise TypeError(f"Expected uint8 or floating-point input, got {array.dtype}")


def area_downscale(image: np.ndarray, factor: int) -> np.ndarray:
    """Shrink a gray image by an integer factor by averaging ``factor x factor`` blocks.

    Each output pixel is the mean of one non-overlapping ``factor x factor`` block, which
    is what ``cv2.resize(..., interpolation=cv2.INTER_AREA)`` computes for an integer
    factor. Averaging keeps the mean gray level and acts as a box low-pass filter before
    sampling, so it aliases less than taking every ``factor``-th pixel. When a side is
    not a multiple of ``factor`` the last ``side % factor`` rows or columns are dropped
    (no padding, so no border mode), and the result equals ``cv2.resize`` on the cropped
    image.

    Args:
        image: 2-D gray image, ``uint8`` 0-255 or floating point.
        factor: integer reduction factor, at least 1.

    Returns:
        Array of shape ``(H // factor, W // factor)``. ``uint8`` input gives ``uint8``
        0-255, rounded to nearest the way OpenCV does: an exact half goes up for
        ``factor == 2`` (OpenCV's fast path ``(sum + 2) >> 2``) and to the even value for
        other factors (a block mean of 2.5 gives 2, 3.5 gives 4). Floating-point input
        keeps its dtype and is not rounded.
    """
    array = np.asarray(image)
    if array.ndim != 2:
        raise ValueError(f"Expected a 2-D gray image, got shape {array.shape}")
    if int(factor) != factor or factor < 1:
        raise ValueError(f"factor must be a positive integer, got {factor}")
    factor = int(factor)
    height, width = array.shape[0] // factor, array.shape[1] // factor
    if height == 0 or width == 0:
        raise ValueError(f"factor {factor} is larger than the image {array.shape}")
    cropped = array[:height * factor, :width * factor]
    # Split each axis into (blocks, factor) and average over the two factor axes.
    blocks = cropped.reshape(height, factor, width, factor)
    if array.dtype == np.uint8:
        sums = blocks.sum(axis=(1, 3), dtype=np.int64)
        area = factor * factor
        quotient, remainder = np.divmod(sums, area)
        exact_half = 2 * remainder == area
        if factor == 2:
            round_up = (2 * remainder > area) | exact_half
        else:
            round_up = (2 * remainder > area) | (exact_half & (quotient % 2 == 1))
        return (quotient + round_up).astype(np.uint8)
    if np.issubdtype(array.dtype, np.floating):
        return blocks.mean(axis=(1, 3), dtype=np.float64).astype(array.dtype)
    raise TypeError(f"Expected uint8 or floating-point input, got {array.dtype}")


# Controlled degradation levels (spec 3.2). The real photos have a flat-patch noise of
# about 1.2 gray levels (notebooks/01b_noise_spectrum.ipynb), so these are all added
# noise. Gaussian, speckle and Poisson are set to the same noise std at mid-gray
# (I = 128): about 5 (mild), 15 (moderate) and 25 (heavy, PSNR near 20 dB) gray levels,
# the levels of the restoration study, so robustness numbers compare across noise types.
#   speckle: std = 128 * sqrt(var)        -> var  = (std / 128) ** 2
#   poisson: std = sqrt(128 * 255 / peak) -> peak = 128 * 255 / std ** 2
# Salt-and-pepper has no std; its fractions are the restoration study's 1 / 5 / 10 %,
# where 10 % is already beyond what a 3x3 mean filter can recover.
DEGRADATION_LEVELS: dict[str, dict[str, float]] = {
    "gaussian": {"low": 5.0, "medium": 15.0, "high": 25.0},          # sigma
    "salt_and_pepper": {"low": 0.01, "medium": 0.05, "high": 0.10},  # amount
    "speckle": {"low": 0.0015, "medium": 0.014, "high": 0.038},      # var
    "poisson": {"low": 1300.0, "medium": 145.0, "high": 52.0},       # peak
}


def degrade(gray: np.ndarray, noise: str, level: str, seed: int) -> np.ndarray:
    """Return ``gray`` with one controlled, reproducible noise type added.

    The noise models are the ones in ``src.restoration`` (imported here, not at module
    level, because ``src.restoration`` itself imports ``src.data``).

    Args:
        gray: 2-D ``uint8`` gray image, 0-255.
        noise: ``"gaussian"``, ``"salt_and_pepper"``, ``"speckle"`` or ``"poisson"``.
        level: ``"low"``, ``"medium"`` or ``"high"``; the parameter for each noise type
            is in ``DEGRADATION_LEVELS`` with the reason for it.
        seed: seed of an isolated random generator. The same seed gives the same
            output; the global NumPy random state is not touched.

    Returns:
        ``uint8`` image of the same shape, 0-255 (noise is clipped to the valid range).
    """
    from src import restoration

    if noise not in DEGRADATION_LEVELS:
        raise ValueError(f"Unknown noise {noise!r}; use one of {sorted(DEGRADATION_LEVELS)}")
    levels = DEGRADATION_LEVELS[noise]
    if level not in levels:
        raise ValueError(f"Unknown level {level!r}; use one of {list(levels)}")
    if isinstance(seed, bool) or int(seed) != seed:
        raise ValueError("seed must be an integer")
    image = np.asarray(gray)
    if image.ndim != 2 or image.dtype != np.uint8:
        raise ValueError("degrade expects a 2-D uint8 gray image")
    value, seed = levels[level], int(seed)
    if noise == "gaussian":
        return restoration.add_gaussian(image, sigma=value, seed=seed)
    if noise == "salt_and_pepper":
        return restoration.add_salt_pepper(image, amount=value, seed=seed)
    if noise == "speckle":
        return restoration.add_speckle(image, var=value, seed=seed)
    return restoration.add_poisson(image, seed=seed, peak=value)


def _normalised_stem(path: Path) -> str:
    """Normalize common ground-truth suffixes before image-mask matching."""
    stem = path.stem.casefold()
    for suffix in ("_groundtruth", "_ground_truth", "_mask", "_masks", "_gt", "_alpha"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    return stem


def discover_pairs(image_dir: str | Path, mask_dir: str | Path) -> list[Pair]:
    """Find image/mask pairs by filename stem and report missing or duplicate files."""
    image_root = Path(image_dir).resolve()
    mask_root = Path(mask_dir).resolve()
    if not image_root.is_dir() or not mask_root.is_dir():
        raise FileNotFoundError("Both image and mask directories must exist")

    def index_files(root: Path) -> dict[str, Path]:
        indexed: dict[str, Path] = {}
        for path in sorted(root.rglob("*")):
            if not path.is_file() or path.suffix.casefold() not in IMAGE_EXTENSIONS:
                continue
            key = _normalised_stem(path)
            if key in indexed:
                raise ValueError(f"Duplicate normalized filename {key!r} in {root}")
            indexed[key] = path
        return indexed

    images = index_files(image_root)
    masks = index_files(mask_root)
    missing_masks = sorted(set(images) - set(masks))
    missing_images = sorted(set(masks) - set(images))
    if missing_masks or missing_images:
        raise ValueError(
            "Image/mask files do not match. "
            f"Images without masks: {missing_masks[:10]}; "
            f"masks without images: {missing_images[:10]}"
        )
    if not images:
        raise ValueError("No supported image files were found")
    return [(str(images[key]), str(masks[key])) for key in sorted(images)]


def make_split(
    pairs: Sequence[Pair],
    output_dir: str | Path,
    seed: int = 42,
    test_frac: float = 0.30,
) -> tuple[list[Pair], list[Pair]]:
    """Write a deterministic, frozen development/test split as tab-separated paths."""
    if len(pairs) < 2:
        raise ValueError("At least two image-mask pairs are required to split")
    if not 0 < test_frac < 1:
        raise ValueError("test_frac must be strictly between 0 and 1")
    ordered = sorted((str(Path(image)), str(Path(mask))) for image, mask in pairs)
    if len({image for image, _ in ordered}) != len(ordered):
        raise ValueError("Image paths must be unique")
    n_test = min(len(ordered) - 1, max(1, round(len(ordered) * test_frac)))
    rng = np.random.default_rng(seed)
    test_indices = set(rng.permutation(len(ordered))[:n_test].tolist())
    dev = [pair for index, pair in enumerate(ordered) if index not in test_indices]
    test = [pair for index, pair in enumerate(ordered) if index in test_indices]

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    _write_split(destination / "dev.txt", dev)
    _write_split(destination / "test.txt", test)
    return dev, test


def _write_split(path: Path, pairs: Iterable[Pair]) -> None:
    """Write a split with paths relative to the current working directory when possible."""
    rows = []
    for image, mask in pairs:
        image_path = Path(image)
        mask_path = Path(mask)
        try:
            image_value = image_path.resolve().relative_to(Path.cwd().resolve())
        except ValueError:
            image_value = image_path
        try:
            mask_value = mask_path.resolve().relative_to(Path.cwd().resolve())
        except ValueError:
            mask_value = mask_path
        rows.append(f"{image_value.as_posix()}\t{mask_value.as_posix()}")
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def read_split(path: str | Path, data_root: str | Path = ".") -> list[Pair]:
    """Read a split manifest, resolving relative paths against ``data_root``."""
    root = Path(data_root)
    pairs: list[Pair] = []
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        fields = line.split("\t")
        if len(fields) != 2:
            raise ValueError(f"Expected two tab-separated paths on line {line_number}")
        image, mask = (Path(value) for value in fields)
        pairs.append((str(image if image.is_absolute() else root / image),
                      str(mask if mask.is_absolute() else root / mask)))
    if not pairs:
        raise ValueError(f"Split manifest is empty: {path}")
    return pairs


def main() -> None:
    """Create frozen development/test manifests from image and mask folders."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--images", type=Path)
    parser.add_argument("--masks", type=Path)
    parser.add_argument("--split-dir", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--test-frac", type=float)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    data_config = config["data"]
    split_config = config["split"]
    images = args.images or Path(data_config["raw_images"])
    masks = args.masks or Path(data_config["raw_masks"])
    split_dir = args.split_dir or Path(data_config["splits_dir"])
    seed = split_config["seed"] if args.seed is None else args.seed
    test_frac = (
        split_config["test_fraction"] if args.test_frac is None else args.test_frac
    )
    pairs = discover_pairs(images, masks)
    dev, test = make_split(pairs, split_dir, seed, test_frac)
    print(f"Wrote {len(dev)} development and {len(test)} test pairs to {split_dir}")


if __name__ == "__main__":
    main()

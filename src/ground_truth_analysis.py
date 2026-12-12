"""Ground-truth overlays and intensity analysis for the concrete crack dataset."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

from src.data import load_image, load_mask, read_split


Pair = tuple[str, str]


def sample_pairs(
    split_path: str | Path,
    count: int = 20,
    seed: int = 281,
    data_root: str | Path = ".",
) -> list[Pair]:
    """Select a reproducible sample from a split manifest."""
    if count < 1:
        raise ValueError("count must be positive")
    pairs = read_split(split_path, data_root)
    if len(pairs) < count:
        raise ValueError(f"Need at least {count} development pairs; found {len(pairs)}")
    rng = np.random.default_rng(seed)
    indices = np.sort(rng.choice(len(pairs), size=count, replace=False))
    return [pairs[int(index)] for index in indices]


def _scaled_size(size: tuple[int, int], scale: float) -> tuple[int, int]:
    """Scale a (width, height) pair, retaining at least one pixel per axis."""
    if scale <= 0:
        raise ValueError("Resize scale must be positive")
    return (max(1, round(size[0] * scale)), max(1, round(size[1] * scale)))


def pair_arrays(
    image_path: str | Path,
    mask_path: str | Path,
    scale: float = 0.25,
) -> tuple[np.ndarray, np.ndarray]:
    """Load a grayscale photo and aligned boolean mask using the shared loaders."""
    image = load_image(image_path, scale=scale)
    mask = load_mask(mask_path, scale=scale).astype(bool)
    if image.shape != mask.shape:
        raise ValueError(
            f"Image/mask shape mismatch for {image_path}: {image.shape} != {mask.shape}"
        )
    return image, mask


def save_review_jpeg(path: Path, figure: np.ndarray, max_side: int = 1200) -> None:
    """Write an RGB review figure as a compact JPEG while preserving its aspect ratio."""
    height, width = figure.shape[:2]
    scale = min(1.0, max_side / max(height, width))
    size = _scaled_size((width, height), scale)
    reduced = cv2.resize(figure, size, interpolation=cv2.INTER_AREA)
    bgr = cv2.cvtColor(reduced, cv2.COLOR_RGB2BGR)
    if not cv2.imwrite(str(path), bgr, [cv2.IMWRITE_JPEG_QUALITY, 88]):
        raise OSError(f"Could not write review JPEG: {path}")


def _thin(binary: np.ndarray) -> np.ndarray:
    """Thin a binary mask to a one-pixel centerline using Zhang-Suen steps."""
    skeleton = np.asarray(binary, dtype=bool).copy()
    changed = True
    while changed:
        changed = False
        padded = np.pad(skeleton, 1)
        neighbors = (
            padded[:-2, 1:-1],
            padded[:-2, 2:],
            padded[1:-1, 2:],
            padded[2:, 2:],
            padded[2:, 1:-1],
            padded[2:, :-2],
            padded[1:-1, :-2],
            padded[:-2, :-2],
        )
        neighbor_count = sum(item.astype(np.uint8) for item in neighbors)
        transitions = sum(
            ~neighbors[index] & neighbors[(index + 1) % 8]
            for index in range(8)
        )
        for step in (0, 1):
            remove = (
                skeleton
                & (neighbor_count >= 2)
                & (neighbor_count <= 6)
                & (transitions == 1)
            )
            if step == 0:
                remove &= ~(neighbors[0] & neighbors[2] & neighbors[4])
                remove &= ~(neighbors[2] & neighbors[4] & neighbors[6])
            else:
                remove &= ~(neighbors[0] & neighbors[2] & neighbors[6])
                remove &= ~(neighbors[0] & neighbors[4] & neighbors[6])
            if remove.any():
                skeleton[remove] = False
                changed = True
            if step == 0:
                padded = np.pad(skeleton, 1)
                neighbors = (
                    padded[:-2, 1:-1], padded[:-2, 2:], padded[1:-1, 2:],
                    padded[2:, 2:], padded[2:, 1:-1], padded[2:, :-2],
                    padded[1:-1, :-2], padded[:-2, :-2],
                )
                neighbor_count = sum(item.astype(np.uint8) for item in neighbors)
                transitions = sum(
                    ~neighbors[index] & neighbors[(index + 1) % 8]
                    for index in range(8)
                )
    return skeleton


def crack_widths(mask: np.ndarray) -> np.ndarray:
    """Estimate local crack width in working-scale pixels."""
    binary = np.asarray(mask, dtype=bool)
    if binary.ndim != 2:
        raise ValueError("mask must be a two-dimensional array")
    if not binary.any():
        return np.empty(0, dtype=np.float32)
    # Distance is measured between pixel centers. Subtract one pixel from
    # the diameter to place both boundaries halfway to background centers.
    distance = distance_transform_edt(np.pad(binary, 1))[1:-1, 1:-1]
    return (2.0 * distance[_thin(binary)] - 1.0).astype(np.float32)


def pair_statistics(
    image: np.ndarray,
    mask: np.ndarray,
    image_id: str,
) -> dict[str, float | int | str]:
    """Return crack fraction and an approximate width range for one pair."""
    if image.shape != mask.shape:
        raise ValueError("image and mask must have identical shapes")
    widths = crack_widths(mask)
    return {
        "image_id": image_id,
        "height": int(image.shape[0]),
        "width": int(image.shape[1]),
        "crack_pixel_fraction": float(mask.mean()),
        "crack_width_min_px": float(widths.min()) if widths.size else 0.0,
        "crack_width_median_px": float(np.median(widths)) if widths.size else 0.0,
        "crack_width_max_px": float(widths.max()) if widths.size else 0.0,
    }


def overlay_mask(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Return an RGB visualization with reference crack pixels in red."""
    if image.shape != mask.shape:
        raise ValueError("image and mask must have identical shapes")
    rgb = np.repeat(image[:, :, None], 3, axis=2)
    rgb[mask.astype(bool)] = (255, 40, 40)
    return rgb


def intensity_samples(
    image: np.ndarray,
    mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return grayscale intensities for crack and background pixels."""
    if image.shape != mask.shape:
        raise ValueError("image and mask must have identical shapes")
    return image[mask.astype(bool)], image[~mask.astype(bool)]


def summarize_sample(
    pairs: Sequence[Pair], scale: float = 0.25,
) -> list[dict[str, float | int | str]]:
    """Load and summarize all selected image/mask pairs."""
    rows = []
    for image_path, mask_path in pairs:
        image, mask = pair_arrays(image_path, mask_path, scale=scale)
        rows.append(pair_statistics(image, mask, Path(image_path).name))
    return rows

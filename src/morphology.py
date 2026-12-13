"""Morphology and measurement for binary concrete-crack masks.

NumPy erosion pads with 1 (neutral for erosion); dilation pads with 0
(neutral for dilation). These match OpenCV's explicit constant border values.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import yaml

from src.data import load_image, load_mask, read_split
from src.metrics import dice, iou

# Resolved from this file, so measure() works from any working directory.
DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"


def _binary(mask: np.ndarray) -> np.ndarray:
    """Validate a nonempty 2-D mask and return contiguous uint8 values 0/1."""
    array = np.asarray(mask)
    if array.ndim != 2 or array.size == 0 or not np.isfinite(array).all():
        raise ValueError("mask must be a nonempty finite 2-D array")
    return np.ascontiguousarray(array > 0, dtype=np.uint8)


def _valid_size(size: int) -> int:
    """Require a positive odd kernel size."""
    if isinstance(size, bool) or int(size) != size or size < 1 or size % 2 == 0:
        raise ValueError("se_size must be a positive odd integer")
    return int(size)


def structuring_element(shape: str, size: int, angle: float = 0) -> np.ndarray:
    """Create rect, ellipse, cross or oriented line kernel.

    Sizes 3, 5 and 7 compare local to broader neighbourhoods. The line
    angle is in degrees counter-clockwise from horizontal.
    """
    size = _valid_size(size)
    kinds = {"rect": cv2.MORPH_RECT, "ellipse": cv2.MORPH_ELLIPSE,
             "cross": cv2.MORPH_CROSS}
    if shape.lower() in kinds:
        return cv2.getStructuringElement(kinds[shape.lower()], (size, size))
    if shape.lower() != "line" or not np.isfinite(angle):
        raise ValueError("shape must be rect, ellipse, cross or line; angle must be finite")
    radius = size // 2
    theta = np.deg2rad(float(angle))
    # Stretch the end point to the edge of the size x size square, so a line has
    # `size` pixels at every angle (rounding radius*cos(45) would shorten diagonals).
    reach = radius / max(abs(np.cos(theta)), abs(np.sin(theta)))
    dx, dy = int(round(reach * np.cos(theta))), int(round(reach * np.sin(theta)))
    kernel = np.zeros((size, size), dtype=np.uint8)
    cv2.line(kernel, (radius - dx, radius + dy),
             (radius + dx, radius - dy), 1, 1)
    return kernel


def _footprint(kernel: np.ndarray) -> np.ndarray:
    """Validate a nonempty 2-D structuring element."""
    result = _binary(kernel).astype(bool)
    if not result.any():
        raise ValueError("structuring element cannot be empty")
    return result


def binary_erosion_numpy(mask: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Erode with constant outside value 1, matching cv2.erode borderValue=1."""
    image, footprint = _binary(mask), _footprint(kernel)
    py, px = footprint.shape[0] // 2, footprint.shape[1] // 2
    padded = np.pad(image, ((py, py), (px, px)), constant_values=1)
    windows = np.lib.stride_tricks.sliding_window_view(padded, footprint.shape)
    return np.all(windows[..., footprint], axis=-1).astype(np.uint8)


def binary_dilation_numpy(mask: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Dilate with constant outside value 0, matching cv2.dilate borderValue=0."""
    image, footprint = _binary(mask), _footprint(kernel)
    py, px = footprint.shape[0] // 2, footprint.shape[1] // 2
    padded = np.pad(image, ((py, py), (px, px)), constant_values=0)
    windows = np.lib.stride_tricks.sliding_window_view(padded, footprint.shape)
    return np.any(windows[..., footprint], axis=-1).astype(np.uint8)


def fill_holes_numpy(mask: np.ndarray) -> np.ndarray:
    """Fill holes by NumPy morphological reconstruction from border background."""
    image = _binary(mask)
    background = image == 0
    reachable = np.zeros_like(image, dtype=np.uint8)
    reachable[0, :] = background[0, :]
    reachable[-1, :] = background[-1, :]
    reachable[:, 0] = background[:, 0]
    reachable[:, -1] = background[:, -1]
    cross = structuring_element("cross", 3)
    while True:
        expanded = binary_dilation_numpy(reachable, cross) & background
        if np.array_equal(expanded, reachable):
            break
        reachable = expanded
    return (~reachable.astype(bool)).astype(np.uint8)


def remove_small_objects_numpy(mask: np.ndarray, min_size: int = 8) -> np.ndarray:
    """Remove 8-connected foreground components smaller than min_size pixels.

    Components are labelled with cv2.connectedComponentsWithStats (the same
    labelling as measure); the size filter itself is a NumPy lookup.
    """
    image = _binary(mask)
    if isinstance(min_size, bool) or int(min_size) != min_size or min_size < 1:
        raise ValueError("min_size must be a positive integer")
    count, labels, stats, _ = cv2.connectedComponentsWithStats(image, connectivity=8)
    if count <= 1:
        return image
    keep = stats[:, cv2.CC_STAT_AREA] >= int(min_size)
    keep[0] = False
    return keep[labels].astype(np.uint8)


def refine(mask: np.ndarray, ops, se_shape: str = "ellipse",
           se_size: int = 3, angle: float = 0) -> np.ndarray:
    """Apply ordered morphology and cleanup; return same-shape uint8 mask.

    ops accepts names or dictionaries, e.g. [{"op": "remove_small_objects",
    "min_size": 8}, "fill_holes"]. Supported operations are erode, dilate,
    opening, closing, fill_holes and remove_small_objects.
    """
    result = _binary(mask)
    kernel = structuring_element(se_shape, se_size, angle=angle)
    operations = [ops] if isinstance(ops, str) else list(ops)
    for item in operations:
        options = dict(item) if isinstance(item, dict) else {}
        name = str(options.pop("op", "") if isinstance(item, dict) else item).lower()
        if name in {"erode", "erosion"}:
            result = cv2.erode(result, kernel, borderType=cv2.BORDER_CONSTANT,
                               borderValue=1)
        elif name in {"dilate", "dilation"}:
            result = cv2.dilate(result, kernel, borderType=cv2.BORDER_CONSTANT,
                                borderValue=0)
        elif name in {"open", "opening"}:
            # OpenCV's default border is neutral for each step separately.
            result = cv2.morphologyEx(result, cv2.MORPH_OPEN, kernel)
        elif name in {"close", "closing"}:
            result = cv2.morphologyEx(result, cv2.MORPH_CLOSE, kernel)
        elif name == "fill_holes":
            if options:
                raise ValueError("fill_holes does not accept options")
            result = fill_holes_numpy(result)
        elif name == "remove_small_objects":
            result = remove_small_objects_numpy(result, options.pop("min_size", 8))
            if options:
                raise ValueError(f"Unknown options: {sorted(options)}")
        else:
            raise ValueError(f"Unknown morphology operation: {name!r}")
    return _binary(result)


def measure(mask: np.ndarray, inspect_threshold: float | None = None,
            config_path: str | Path = DEFAULT_CONFIG) -> dict:
    """Measure 8-connected cracks, area percent, bounding boxes and decision.

    Bounding boxes are (x, y, width, height). The default 0.5 percent
    decision threshold is the project value in configs/default.yaml.
    """
    image = _binary(mask)
    if inspect_threshold is None:
        config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
        inspect_threshold = config["decision"][
            "inspect_if_crack_area_percent_above"
        ]
    if not np.isfinite(inspect_threshold) or not 0 <= inspect_threshold <= 100:
        raise ValueError("inspect_threshold must be between 0 and 100")
    count, _, stats, centroids = cv2.connectedComponentsWithStats(
        image, connectivity=8
    )
    components = []
    for label in range(1, count):
        x, y, width, height, area = map(int, stats[label])
        components.append({
            "label": label, "area_pixels": area,
            "bbox": (x, y, width, height),
            "centroid": (float(centroids[label, 0]), float(centroids[label, 1])),
        })
    area_percent = float(image.mean() * 100.0)
    return {
        "crack_count": len(components),
        "crack_area_percent": area_percent,
        "bounding_boxes": [part["bbox"] for part in components],
        "components": components,
        "decision": "inspect" if area_percent > inspect_threshold else "no action",
    }


def _study_settings(shapes, sizes, line_angles):
    """Return (shape, size, angle) triples; only line kernels vary the angle."""
    return [
        (shape, _valid_size(size), angle)
        for shape in shapes for size in sizes
        for angle in (line_angles if shape == "line" else (0,))
    ]


def morphology_study_per_image(
    pipeline_fn: Callable[[np.ndarray], np.ndarray],
    pairs: list[tuple[str, str]],
    *, scale: float = 0.25,
    shapes: tuple[str, ...] = ("rect", "ellipse", "cross", "line"),
    sizes: tuple[int, ...] = (3, 5, 7),
    line_angles: tuple[float, ...] = (0, 45, 90, 135),
) -> list[dict]:
    """Return one row per image and setting: IoU/Dice before and after opening.

    Kept separate from the summary so a long run can be split into chunks of
    pairs and the rows joined afterwards; the result is the same.
    """
    settings = _study_settings(shapes, sizes, line_angles)
    rows = []
    for image_path, mask_path in pairs:
        gray = load_image(image_path, scale=scale)
        truth = load_mask(mask_path, scale=scale)
        if gray.shape != truth.shape:
            raise ValueError(f"Image/mask shape mismatch: {image_path}")
        prediction = _binary(pipeline_fn(gray))
        if prediction.shape != truth.shape:
            raise ValueError(f"Pipeline output shape mismatch: {image_path}")
        iou_before = iou(prediction, truth)
        for shape, size, angle in settings:
            start = time.perf_counter()
            refined = refine(prediction, "opening", shape, size, angle=angle)
            elapsed = time.perf_counter() - start
            rows.append({
                "image": Path(image_path).name, "shape": shape, "size": size,
                "angle": angle, "iou_before": iou_before,
                "iou_after": iou(refined, truth), "dice_after": dice(refined, truth),
                "time_seconds": elapsed,
            })
    return rows


def summarise_morphology_study(rows: list[dict], *, scale: float = 0.25,
                               author: str = "Rahma22-AI",
                               log_path: str | Path = "experiments/log.csv") -> list[dict]:
    """Average per-image rows per setting and log each setting with log_run."""
    from src.evaluate import log_run
    settings = list(dict.fromkeys((r["shape"], r["size"], r["angle"]) for r in rows))
    results = []
    for shape, size, angle in settings:
        key = (shape, size, angle)
        group = [r for r in rows if (r["shape"], r["size"], r["angle"]) == key]
        after = np.array([r["iou_after"] for r in group])
        result = {
            "shape": shape, "size": size, "angle": angle, "n_images": len(group),
            "mean_iou_before": float(np.mean([r["iou_before"] for r in group])),
            "mean_iou_after": float(after.mean()),
            "std_iou_after": float(after.std()),
            "mean_dice_after": float(np.mean([r["dice_after"] for r in group])),
            "mean_time_seconds": float(np.mean([r["time_seconds"] for r in group])),
        }
        log_run(
            pipeline="Pipeline C", stage="morphology_study",
            method=f"opening_{shape}_{size}_{angle}",
            params=f"shape={shape};size={size};angle={angle};scale={scale}",
            seed=42, time_s=result["mean_time_seconds"],
            split="dev", author=author,
            metrics={"iou_before": result["mean_iou_before"],
                     "iou_after": result["mean_iou_after"],
                     "dice_after": result["mean_dice_after"]},
            log_path=log_path,
        )
        results.append(result)
    return results


def structuring_element_study(
    pipeline_fn: Callable[[np.ndarray], np.ndarray],
    split: str | Path = "data/splits/dev.txt",
    *, scale: float = 0.25,
    shapes: tuple[str, ...] = ("rect", "ellipse", "cross", "line"),
    sizes: tuple[int, ...] = (3, 5, 7),
    line_angles: tuple[float, ...] = (0, 45, 90, 135),
    author: str = "Rahma22-AI",
    log_path: str | Path = "experiments/log.csv",
    results_path: str | Path = "experiments/results/morphology_study_dev.csv",
) -> list[dict]:
    """Compare IoU before/after opening for every shape x size (x angle) on dev only.

    The test split is explicitly rejected. Each setting is logged with
    src.evaluate.log_run and the summary is written to ``results_path``.
    """
    if str(split).lower() == "test" or str(split).lower().endswith("test.txt"):
        raise ValueError("The morphology study must use the dev split only")
    pairs = read_split(split) if isinstance(split, (str, Path)) else list(split)
    if not pairs:
        raise ValueError("Development split is empty")
    rows = morphology_study_per_image(pipeline_fn, pairs, scale=scale, shapes=shapes,
                                      sizes=sizes, line_angles=line_angles)
    results = summarise_morphology_study(rows, scale=scale, author=author,
                                         log_path=log_path)
    write_study_csv(results, results_path)
    return results


def write_study_csv(rows: list[dict], path: str | Path) -> None:
    """Write study rows to CSV, creating the folder if needed."""
    import csv
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

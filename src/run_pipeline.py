"""Single entry point: run the final pipeline on one raw image (#52, spec 3.7).

Owner: Morphology and Evaluation Engineer.

The photo is loaded with :mod:`src.data` (grayscale, EXIF orientation honoured), brought
to the working resolution, and passed through ``configs/final.yaml``. The result holds
the crack mask, the image after every stage, the measurement of the mask
(:func:`src.morphology.measure`: crack count, area %, bounding boxes, decision) and the
time of every step.

Working resolution: the pipeline was tuned on 4032-pixel photos at 1/4 scale
(``working_scale`` in the config). A photo whose long side is at least 3000 px gets that
scale, so a dataset photo is processed exactly as in the evaluation. A smaller photo is
resized so that its long side is 1008 px (the dataset's working size), never enlarged
by more than that; the 151-px threshold window then covers the same share of the image.

    python -m src.run_pipeline path/to/image.jpg
    python -m src.run_pipeline path/to/image.jpg --mask mask.png --overlay overlay.png
    python -m src.run_pipeline --benchmark          # time every dev image from its file
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from src.data import load_image, read_split
from src.morphology import measure
from src.pipeline import StageOutput, load_config, pipeline_from_config

ROOT = Path(__file__).resolve().parents[1]
FINAL_CONFIG = ROOT / "configs" / "final.yaml"
LARGE_PHOTO_PX = 3000  # long side from which the config's working scale is used
WORKING_LONG_SIDE = 1008  # long side of a 4032-px dataset photo at 1/4 scale


@dataclass
class RunResult:
    """Everything the pipeline produced for one photo.

    ``mask`` is ``uint8`` 0/1 at the working resolution, like ``gray``. ``stages`` holds
    the input and the image after every configured stage. ``seconds`` maps ``load``,
    each stage key (``0_denoise`` ...), ``measure`` and ``total`` to seconds. Bounding
    boxes are ``(x, y, width, height)`` at the working resolution.
    """

    path: str
    scale: float
    gray: np.ndarray
    mask: np.ndarray
    stages: list[StageOutput]
    crack_count: int
    crack_area_percent: float
    bounding_boxes: list[tuple[int, int, int, int]]
    decision: str
    seconds: dict[str, float]

    def summary(self) -> dict[str, object]:
        """The measurement and timing as plain JSON-ready values (no images)."""
        return {
            "image": self.path,
            "working_size": [int(self.gray.shape[1]), int(self.gray.shape[0])],
            "scale": self.scale,
            "crack_count": self.crack_count,
            "crack_area_percent": round(self.crack_area_percent, 4),
            "decision": self.decision,
            "bounding_boxes": [list(box) for box in self.bounding_boxes],
            "seconds": {key: round(value, 4) for key, value in self.seconds.items()},
        }


def working_scale(shape: tuple[int, ...], config_scale: float) -> float:
    """Scale that brings a photo of ``shape`` (rows, cols) to the working resolution."""
    long_side = max(shape[:2])
    if long_side <= 0:
        raise ValueError("image has no pixels")
    if long_side >= LARGE_PHOTO_PX:
        return float(config_scale)
    return min(1.0, WORKING_LONG_SIDE / long_side)


def _resize_area(gray: np.ndarray, scale: float) -> np.ndarray:
    """Resize like ``src.data.load_image(..., scale=scale)`` (INTER_AREA, rounded size)."""
    if scale == 1.0:
        return gray
    height = max(1, round(gray.shape[0] * scale))
    width = max(1, round(gray.shape[1] * scale))
    return cv2.resize(gray, (width, height), interpolation=cv2.INTER_AREA)


def run_pipeline(
    path: str | Path,
    config_path: str | Path = FINAL_CONFIG,
    scale: float | None = None,
) -> RunResult:
    """Run the configured pipeline on one raw image file.

    Args:
        path: a photo in any format OpenCV reads (JPEG, PNG, ...).
        config_path: pipeline configuration; the frozen final pipeline by default.
        scale: resize factor before the pipeline; by default :func:`working_scale`.
    """
    config = load_config(config_path)
    defaults = config["defaults"]
    threshold = float(defaults["decision"]["inspect_if_crack_area_percent_above"])

    start = time.perf_counter()
    full = load_image(path)
    if scale is None:
        scale = working_scale(full.shape, float(defaults["data"]["working_scale"]))
    if scale <= 0:
        raise ValueError("scale must be positive")
    gray = _resize_area(full, scale)
    seconds = {"load": time.perf_counter() - start}

    pipeline = pipeline_from_config(config_path, keep_intermediates=True)
    mask = pipeline(gray)
    for step in pipeline.intermediates[1:]:
        seconds[step.key] = step.seconds

    start = time.perf_counter()
    measured = measure(mask, inspect_threshold=threshold)
    seconds["measure"] = time.perf_counter() - start
    seconds["total"] = float(sum(seconds.values()))
    return RunResult(
        path=str(path), scale=float(scale), gray=gray, mask=mask,
        stages=list(pipeline.intermediates),
        crack_count=int(measured["crack_count"]),
        crack_area_percent=float(measured["crack_area_percent"]),
        bounding_boxes=[tuple(int(v) for v in box) for box in measured["bounding_boxes"]],
        decision=str(measured["decision"]), seconds=seconds,
    )


def load_rgb(path: str | Path, shape: tuple[int, int]) -> np.ndarray:
    """The photo in RGB at ``shape`` (rows, cols), for display only (EXIF honoured)."""
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    if image.shape[:2] != tuple(shape):
        image = cv2.resize(image, (shape[1], shape[0]), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def overlay(rgb: np.ndarray, mask: np.ndarray,
            boxes: list[tuple[int, int, int, int]] | None = None) -> np.ndarray:
    """RGB image with crack pixels in red and, optionally, yellow bounding boxes."""
    if rgb.shape[:2] != mask.shape:
        raise ValueError("image and mask must have the same size")
    out = rgb.copy()
    crack = mask.astype(bool)
    out[crack] = (0.35 * out[crack] + 0.65 * np.array([230, 30, 30])).astype(np.uint8)
    for x, y, width, height in boxes or []:
        cv2.rectangle(out, (x, y), (x + width - 1, y + height - 1), (255, 210, 0), 1)
    return out


def benchmark(
    split: str = "dev",
    config_path: str | Path = FINAL_CONFIG,
    output: str | Path | None = None,
    *,
    manifest: str | Path | None = None,
    log: bool = True,
    author: str | None = None,
):
    """Time :func:`run_pipeline` on every image of the development split.

    Each image is read from its file, so the time includes decoding and resizing. Writes
    one row per image (``image``, every key of :attr:`RunResult.seconds`) and logs the
    mean times with ``log_run``. Only the development split is timed: the test split is
    kept for the single final evaluation.
    """
    import pandas as pd

    if split != "dev":
        raise ValueError("timing runs on the development split only")
    config = load_config(config_path)
    defaults = config["defaults"]
    if manifest is None:
        manifest = ROOT / defaults["data"]["splits_dir"] / "dev.txt"
    rows = []
    for image_path, _ in read_split(manifest, data_root=ROOT):
        result = run_pipeline(image_path, config_path)
        rows.append({"image": Path(image_path).stem, **result.seconds})
    table = pd.DataFrame(rows)
    output = Path(output) if output else (
        ROOT / defaults["experiments"]["results_dir"] / "run_pipeline_timing_dev.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output, index=False)
    if log:
        log_benchmark(table, config_path, author=author)
    return table


def log_benchmark(table, config_path: str | Path = FINAL_CONFIG, *,
                  author: str | None = None, log_path: str | Path | None = None) -> str:
    """Log the mean time of every step of a :func:`benchmark` table with ``log_run``."""
    from src.evaluate import log_run

    config = load_config(config_path)
    defaults = config["defaults"]
    means = table.drop(columns="image").mean()
    return log_run(
        pipeline=config["name"], stage="run_pipeline", method="load -> stages -> measure",
        params={"config": Path(config_path).name, "images": len(table)},
        seed=defaults["split"]["seed"], time_s=float(means["total"]), split="dev",
        metrics={f"time_{key}_s": float(value) for key, value in means.items()},
        author=author,
        log_path=log_path or ROOT / defaults["experiments"]["log_file"],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("image", nargs="?", type=Path, help="raw photo to analyse")
    parser.add_argument("--config", type=Path, default=FINAL_CONFIG)
    parser.add_argument("--scale", type=float, help="resize factor (default: automatic)")
    parser.add_argument("--mask", type=Path, help="save the 0/255 mask as an image")
    parser.add_argument("--overlay", type=Path, help="save the mask overlay (RGB)")
    parser.add_argument("--benchmark", action="store_true",
                        help="time every development image instead of one photo")
    args = parser.parse_args()
    if args.benchmark:
        table = benchmark(config_path=args.config)
        print(table.drop(columns="image").mean().round(4).to_string())
        return
    if args.image is None:
        parser.error("give an image path, or --benchmark")
    result = run_pipeline(args.image, args.config, args.scale)
    if args.mask:
        cv2.imwrite(str(args.mask), result.mask * 255)
    if args.overlay:
        picture = overlay(load_rgb(args.image, result.mask.shape), result.mask,
                          result.bounding_boxes)
        cv2.imwrite(str(args.overlay), cv2.cvtColor(picture, cv2.COLOR_RGB2BGR))
    print(json.dumps(result.summary(), indent=2))


if __name__ == "__main__":
    main()

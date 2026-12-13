"""Development study that chooses the settings of Pipelines A and B.

Owner: Tech Lead (integration).

The stage studies (#20, #21, #22) each tuned one stage on its own. Chained stages
interact: smoothing before a threshold changes which threshold is best. This study scores
small grids of *whole* pipelines on every development pair, logs each candidate with
``src.evaluate.log_run`` and writes ``experiments/results/pipelines/study_summary.csv``.

Pipeline A grid: Gaussian 3x3 enhancement (sigma 0.5 / 0.8 / 1.2; 0.8 is OpenCV's default
for a 3x3 kernel and the setting recommended in #20) followed by a global threshold
(117 / 127 / 137, bracketing the baseline 127).

Pipeline B grid: 3x3 median noise removal (#21), with and without the Gaussian 3x3
enhancement, followed by an adaptive mean threshold. Block sizes 31 / 51 / 71 / 101 / 151
and 201 / 301 extend the segmentation study, whose best block size (31) was its largest;
C = 20 / 25 / 30 / 40 / 50 bracket its best C = 40 and the lower C that the median and
Gaussian smoothing favour (a first 3 x 3 grid peaked at its own edge, block 71 and C = 30,
so the grid was widened before logging).

Usage::

    python -m src.pipeline_study --author YOUR_GITHUB_USERNAME
"""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import yaml

from src.data import load_image, load_mask, read_split
from src.evaluate import log_run
from src.metrics import dice, iou
from src.pipeline import Stage, resolve_stage


def _key(stage: Stage) -> tuple:
    return stage.name, stage.method, tuple(sorted(stage.params.items()))


def candidates() -> list[tuple[str, list[Stage]]]:
    """Return the (pipeline name, stages) grid scored by the study."""
    grid: list[tuple[str, list[Stage]]] = []
    for sigma in (0.5, 0.8, 1.2):
        for threshold in (117, 127, 137):
            grid.append(("pipeline_a", [
                Stage("enhance", "gaussian", {"kernel_size": 3, "sigma": sigma}),
                Stage("segment", "global", {"threshold": threshold}),
            ]))
    median = Stage("denoise", "median", {"ksize": 3})
    gaussian = Stage("enhance", "gaussian", {"kernel_size": 3, "sigma": 0.8})
    for prefix in ([median], [median, gaussian]):
        for block_size in (31, 51, 71, 101, 151, 201, 301):
            for c in (20, 25, 30, 40, 50):
                grid.append(("pipeline_b", prefix + [
                    Stage("segment", "adaptive_mean", {"block_size": block_size, "c": c}),
                ]))
    return grid


def score_grid(
    pairs: list[tuple[str, str]],
    grid: list[tuple[str, list[Stage]]],
    scale: float,
) -> list[dict[str, object]]:
    """Score every candidate on every pair, computing shared stage prefixes once.

    A candidate's time is the sum of its own stage times, measured when each stage output
    was first computed for an image, so sharing does not hide any of its cost.
    """
    functions = {name: resolve_stage(name) for name in ("enhance", "denoise", "segment")}
    totals = [{"iou": [], "dice": [], "time": []} for _ in grid]
    for image_path, mask_path in pairs:
        gray = load_image(image_path, scale=scale)
        truth = load_mask(mask_path, scale=scale)
        cache: dict[tuple, tuple[np.ndarray, float]] = {(): (gray, 0.0)}
        for (_, stages), total in zip(grid, totals):
            key: tuple = ()
            for stage in stages:
                parent = key
                key = parent + (_key(stage),)
                if key not in cache:
                    image, seconds = cache[parent]
                    start = time.perf_counter()
                    output = functions[stage.name](image, stage.method, **stage.params)
                    cache[key] = (output, seconds + time.perf_counter() - start)
            prediction, seconds = cache[key]
            total["iou"].append(iou(prediction, truth))
            total["dice"].append(dice(prediction, truth))
            total["time"].append(seconds)
    rows = []
    for (name, stages), total in zip(grid, totals):
        rows.append({
            "pipeline": name,
            "stages": " -> ".join(stage.label for stage in stages),
            "images": len(total["iou"]),
            "mean_iou": float(np.mean(total["iou"])),
            "std_iou": float(np.std(total["iou"])),
            "mean_dice": float(np.mean(total["dice"])),
            "time_per_image_s": float(np.mean(total["time"])),
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"),
                        help="shared settings (scale, split, log and results paths)")
    parser.add_argument("--author", help="experiment author (defaults to the local user)")
    args = parser.parse_args()

    defaults = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    scale = float(defaults["data"]["working_scale"])
    pairs = read_split(Path(defaults["data"]["splits_dir"]) / "dev.txt")
    grid = candidates()
    start = time.perf_counter()
    rows = score_grid(pairs, grid, scale)
    print(f"Scored {len(grid)} candidates on {len(pairs)} dev pairs "
          f"in {time.perf_counter() - start:.0f} s")

    for row, (_, stages) in zip(rows, grid):
        log_run(
            pipeline=str(row["pipeline"]), stage="pipeline_study",
            method=" -> ".join(stage.name for stage in stages),
            params=f"{row['stages']}; scale={scale:g}", seed=defaults["split"]["seed"],
            time_s=float(row["time_per_image_s"]) * len(pairs), split="dev",
            metrics={key: float(row[key]) for key in ("mean_iou", "mean_dice",
                                                      "time_per_image_s")},
            author=args.author, log_path=defaults["experiments"]["log_file"],
        )
    rows.sort(key=lambda row: (row["pipeline"], -row["mean_iou"]))
    output = Path(defaults["experiments"]["results_dir"]) / "pipelines" / "study_summary.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(f"{row['pipeline']}  {row['mean_iou']:.4f}  {row['stages']}")


if __name__ == "__main__":
    main()

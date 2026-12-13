"""Development study that chooses the settings of Pipelines A, B and C.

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

Pipeline C grid: Pipeline B as configured in ``configs/pipeline_b.yaml``, then ``refine``
(#23). The morphology study of #23 found that every *opening* lowers IoU, so the grid
tests what can help instead: closing (none / ellipse 3 / 5 / 7) to reconnect broken
crack pieces, then small-object removal (none / 32 / 64 / 128 / 256 pixels, i.e. specks up
to about a 16 x 16 patch at 1/4 scale) for the adaptive-threshold speckle. ``refine`` with
no operations is Pipeline B itself, the reference to beat. Hole filling is scored once, on
its own: on Pipeline B masks it adds 0-3 pixels per image (thin cracks rarely enclose
background) but the NumPy reconstruction takes 2-3.5 s per image, so it is not combined
with the other options.

Usage::

    python -m src.pipeline_study --author YOUR_GITHUB_USERNAME
    python -m src.pipeline_study --pipelines pipeline_c   # only the C grid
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
from src.pipeline import CONFIG_DIR, Stage, load_config, resolve_stage, stages_from_config

PIPELINES = ("pipeline_a", "pipeline_b", "pipeline_c")


def _key(stage: Stage) -> tuple:
    return stage.name, stage.method, repr(sorted(stage.params.items()))


def _refine_grid() -> list[dict]:
    grid = []
    for close in (None, 3, 5, 7):
        for min_size in (None, 32, 64, 128, 256):
            ops: list = ["closing"] if close else []
            if min_size:
                ops.append({"op": "remove_small_objects", "min_size": min_size})
            grid.append({"ops": ops, "se_shape": "ellipse", "se_size": close or 3})
    grid.append({"ops": ["fill_holes"], "se_shape": "ellipse", "se_size": 3})
    return grid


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
    pipeline_b = stages_from_config(load_config(CONFIG_DIR / "pipeline_b.yaml"))
    for params in _refine_grid():
        grid.append(("pipeline_c", pipeline_b + [Stage("refine", None, params)]))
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
    names = {stage.name for _, stages in grid for stage in stages}
    functions = {name: resolve_stage(name) for name in names}
    totals = [{"iou": [], "dice": [], "time": [], "area": []} for _ in grid]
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
                    function = functions[stage.name]
                    output = (function(image, **stage.params) if stage.method is None
                              else function(image, stage.method, **stage.params))
                    cache[key] = (output, seconds + time.perf_counter() - start)
            prediction, seconds = cache[key]
            total["iou"].append(iou(prediction, truth))
            total["dice"].append(dice(prediction, truth))
            total["time"].append(seconds)
            total["area"].append(float(prediction.mean() * 100.0))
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
            "mean_area_percent": float(np.mean(total["area"])),
            "min_area_percent": float(np.min(total["area"])),
            "empty_masks": int(np.sum(np.asarray(total["area"]) == 0)),
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"),
                        help="shared settings (scale, split, log and results paths)")
    parser.add_argument("--author", help="experiment author (defaults to the local user)")
    parser.add_argument("--pipelines", nargs="+", choices=PIPELINES, default=list(PIPELINES),
                        help="score only these grids (the summary keeps the others' rows)")
    args = parser.parse_args()

    defaults = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    scale = float(defaults["data"]["working_scale"])
    pairs = read_split(Path(defaults["data"]["splits_dir"]) / "dev.txt")
    grid = [item for item in candidates() if item[0] in args.pipelines]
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
    output = Path(defaults["experiments"]["results_dir"]) / "pipelines" / "study_summary.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        with output.open(newline="", encoding="utf-8") as stream:
            rows += [row for row in csv.DictReader(stream)
                     if row["pipeline"] not in args.pipelines]
    fields = list(dict.fromkeys(key for row in rows for key in row))
    rows.sort(key=lambda row: (row["pipeline"], -float(row["mean_iou"])))
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, restval="")
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(f"{row['pipeline']}  {float(row['mean_iou']):.4f}  {row['stages']}")


if __name__ == "__main__":
    main()

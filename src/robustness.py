"""Noise robustness: a pipeline at 3 noise levels x 3 seeds, mean +- std (spec 3.5, #44).

Owner: Tech Lead.

Each development image is degraded with ``src.data.degrade`` (Gaussian, salt-and-pepper,
speckle and Poisson; levels low / medium / high, defined in ``DEGRADATION_LEVELS``) and
then run through each pipeline. The clean image is scored too, as the reference. Seeds
0, 1 and 2 are the "3 random seeds" of the spec. Each image gets its own noise stream:
the seed for an image is mixed from the run seed and the image name, so the noise is
reproducible for every image and not the same pattern on all of them.

Pipelines that share their first stages (C is B followed by ``refine``) reuse the shared
part, so scoring C next to B costs only its refine stage. Images are processed in
parallel worker processes; the result does not depend on the number of workers.

Outputs, under ``experiments/results/``:

- ``robustness_<split>_per_image.csv``: one row per image, pipeline, noise, level, seed;
- ``robustness_<split>_runs.csv``: one row per pipeline, noise, level and seed (the mean
  over images), each also logged with ``src.evaluate.log_run``;
- ``robustness_<split>.csv``: one row per pipeline, noise and level: the mean of the
  three seed means and their standard deviation, and the drop from the clean image.

Usage::

    python -m src.robustness --workers 8   # B, C and final (the default configs), on dev
    python -m src.robustness --configs configs/final.yaml --split test --final   # once, #50
"""
from __future__ import annotations

import argparse
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import DEGRADATION_LEVELS, degrade, load_image, load_mask, read_split
from src.evaluate import log_run
from src.metrics import dice, iou
from src.pipeline import Stage, load_config, resolve_stage, stages_from_config

NOISES = tuple(sorted(DEGRADATION_LEVELS))
LEVELS = ("low", "medium", "high")
SEEDS = (0, 1, 2)
CLEAN = ("none", "none")


def image_seed(seed: int, image: str) -> int:
    """Seed for one image: mixes the run seed with the image name (stable across runs)."""
    sequence = np.random.SeedSequence([int(seed), zlib.crc32(image.encode("utf-8"))])
    return int(sequence.generate_state(1)[0])


def conditions(noises=NOISES, levels=LEVELS, seeds=SEEDS) -> list[tuple[str, str, int]]:
    """``(noise, level, seed)`` triples to score, starting with the clean reference."""
    grid = [(CLEAN[0], CLEAN[1], -1)]
    grid += [(noise, level, seed) for noise in noises for level in levels for seed in seeds]
    return grid


def _key(stage: Stage) -> tuple:
    return stage.name, stage.method, repr(sorted(stage.params.items()))


def _run_chain(gray: np.ndarray, pipelines: dict[str, list[Stage]]) -> dict:
    """Run every pipeline on ``gray``, sharing common stage prefixes.

    Returns ``{name: (mask, seconds)}``, where seconds is the time of all of that
    pipeline's stages (shared ones included), as if it had run alone.
    """
    cache: dict[tuple, tuple[np.ndarray, float]] = {(): (gray, 0.0)}
    out = {}
    for name, stages in pipelines.items():
        key: tuple = ()
        for stage in stages:
            parent, key = key, key + (_key(stage),)
            if key not in cache:
                image, seconds = cache[parent]
                function = resolve_stage(stage.name)
                start = time.perf_counter()
                if stage.method is None:
                    result = function(image, **stage.params)
                else:
                    result = function(image, stage.method, **stage.params)
                cache[key] = (result, seconds + time.perf_counter() - start)
        out[name] = cache[key]
    return out


def score_image(
    pair: tuple[str, str],
    pipelines: dict[str, list[Stage]],
    grid: list[tuple[str, str, int]],
    scale: float,
) -> list[dict]:
    """Score one image under every condition of ``grid`` for every pipeline."""
    image_path, mask_path = pair
    gray = load_image(image_path, scale=scale)
    truth = load_mask(mask_path, scale=scale)
    if gray.shape != truth.shape:
        raise ValueError(f"Image and mask shapes differ for {image_path}")
    stem = Path(image_path).stem
    rows = []
    for noise, level, seed in grid:
        noisy = gray if noise == CLEAN[0] else degrade(gray, noise, level,
                                                       image_seed(seed, stem))
        for name, (mask, seconds) in _run_chain(noisy, pipelines).items():
            rows.append({
                "image": stem, "pipeline": name, "noise": noise, "level": level,
                "seed": seed, "iou": iou(mask, truth), "dice": dice(mask, truth),
                "time_s": seconds,
            })
    return rows


def _score_image_args(args):
    return score_image(*args)


def summarise(per_image: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-seed means (runs) and mean +- std over seeds per pipeline, noise and level.

    ``std_iou_seeds`` is the spread of the three seed means: how much the result depends
    on the noise draw. Each seed mean averages every image, so it is small.
    ``std_iou_images`` is the spread across images (population std, averaged over the
    seeds), comparable with the clean pipeline's std in the results table.
    """
    keys = ["pipeline", "noise", "level", "seed"]
    runs = (per_image.groupby(keys, sort=False)
            .agg(images=("iou", "size"), mean_iou=("iou", "mean"),
                 std_iou_images=("iou", lambda values: values.std(ddof=0)),
                 mean_dice=("dice", "mean"), time_per_image_s=("time_s", "mean"))
            .reset_index())
    summary = (runs.groupby(["pipeline", "noise", "level"], sort=False)
               .agg(seeds=("seed", "size"), mean_iou=("mean_iou", "mean"),
                    std_iou_seeds=("mean_iou", lambda values: values.std(ddof=0)),
                    std_iou_images=("std_iou_images", "mean"),
                    mean_dice=("mean_dice", "mean"),
                    std_dice_seeds=("mean_dice", lambda values: values.std(ddof=0)),
                    time_per_image_s=("time_per_image_s", "mean"))
               .reset_index())
    clean = summary[summary["noise"] == CLEAN[0]].set_index("pipeline")["mean_iou"]
    summary["drop_vs_clean"] = clean.reindex(summary["pipeline"]).to_numpy() \
        - summary["mean_iou"]
    summary["parameter"] = [
        "" if noise == CLEAN[0] else DEGRADATION_LEVELS[noise][level]
        for noise, level in zip(summary["noise"], summary["level"])
    ]
    return runs, summary


def run(
    config_paths: list[str | Path],
    split: str = "dev",
    *,
    final: bool = False,
    noises=NOISES,
    levels=LEVELS,
    seeds=SEEDS,
    workers: int = 1,
    limit: int | None = None,
    author: str | None = None,
    log: bool = True,
    results_dir: str | Path | None = None,
) -> pd.DataFrame:
    """Score the pipelines under every noise condition and write the three CSVs.

    Args:
        config_paths: pipeline configs (``configs/pipeline_<x>.yaml`` or the final one).
        split: ``"dev"``, or ``"test"`` with ``final=True`` (the one final evaluation).
        noises, levels, seeds: the grid; the defaults are the spec's 3 levels x 3 seeds
            for all four noise types.
        workers: parallel worker processes (1 runs in this process).
        limit: score only the first ``limit`` images (quick checks; not logged).
        author: experiment author for ``log_run``.
        log: log one run per pipeline, noise, level and seed.
        results_dir: output folder (default: ``experiments.results_dir`` of the config).

    Returns:
        The summary table (``robustness_<split>.csv``).
    """
    if split not in {"dev", "test"}:
        raise ValueError("split must be 'dev' or 'test'")
    if split == "test" and not final:
        raise ValueError("the test split is used once, for the final evaluation: "
                         "pass final=True")
    configs = [load_config(path) for path in config_paths]
    pipelines = {config["name"]: stages_from_config(config) for config in configs}
    defaults = configs[0]["defaults"]
    scale = float(defaults["data"]["working_scale"])
    pairs = read_split(Path(defaults["data"]["splits_dir"]) / f"{split}.txt")
    if limit is not None:
        pairs, log = pairs[:limit], False
    grid = conditions(noises, levels, seeds)

    start = time.perf_counter()
    jobs = [(pair, pipelines, grid, scale) for pair in pairs]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            chunks = list(pool.map(_score_image_args, jobs, chunksize=4))
    else:
        chunks = [_score_image_args(job) for job in jobs]
    wall = time.perf_counter() - start
    per_image = pd.DataFrame([row for chunk in chunks for row in chunk])
    runs, summary = summarise(per_image)

    out = Path(results_dir or defaults["experiments"]["results_dir"])
    out.mkdir(parents=True, exist_ok=True)
    suffix = split if limit is None else f"{split}_first{limit}"
    per_image.to_csv(out / f"robustness_{suffix}_per_image.csv", index=False)
    runs.to_csv(out / f"robustness_{suffix}_runs.csv", index=False)
    summary.to_csv(out / f"robustness_{suffix}.csv", index=False)

    if log:
        for row in runs.itertuples(index=False):
            parameter = ("" if row.noise == CLEAN[0]
                         else DEGRADATION_LEVELS[row.noise][row.level])
            log_run(
                pipeline=row.pipeline, stage="robustness", method=f"{row.noise}_{row.level}",
                params={"noise": row.noise, "level": row.level, "parameter": parameter,
                        "scale": scale, "seed_mixing": "SeedSequence(seed, crc32(image))"},
                seed=None if row.seed < 0 else int(row.seed),
                time_s=float(row.time_per_image_s * row.images), split=split,
                metrics={"mean_iou": row.mean_iou, "std_iou": row.std_iou_images,
                         "mean_dice": row.mean_dice},
                author=author, log_path=defaults["experiments"]["log_file"],
            )
    print(f"{len(pairs)} images x {len(grid)} conditions x {len(pipelines)} pipelines "
          f"in {wall:.0f} s")
    return summary


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--configs", nargs="+", type=Path,
                        default=[Path("configs/pipeline_b.yaml"),
                                 Path("configs/pipeline_c.yaml"),
                                 Path("configs/final.yaml")])
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--final", action="store_true",
                        help="required for --split test (the one final evaluation)")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit", type=int, help="first N images only, not logged")
    parser.add_argument("--author", help="experiment author (defaults to the local user)")
    args = parser.parse_args()
    if args.split == "test" and not args.final:
        parser.error("the test split is used once, for the final evaluation: add --final")
    summary = run(args.configs, args.split, final=args.final, workers=args.workers,
                  limit=args.limit, author=args.author)
    with pd.option_context("display.width", 140, "display.precision", 4):
        print(summary.drop(columns=["time_per_image_s"]).to_string(index=False))


if __name__ == "__main__":
    main()

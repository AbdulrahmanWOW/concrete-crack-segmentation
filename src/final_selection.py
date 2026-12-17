"""Choose the final pipeline: candidate changes to Pipeline C, scored on dev (#44).

Pipeline C is the best of A, B and C on dev (0.6006 IoU). The M4 ablations on Pipeline B
pointed to two possible gains that had not been tried inside C:

- ``mean_3``: a 3x3 mean filter instead of the 3x3 median (#47: +0.019 IoU in B);
- ``gauss7_s16``: a stronger blur, Gaussian 7x7 with sigma 1.6, the spatial equivalent of
  the best frequency cutoff D0 = 0.0995 cycles/px (#47: +0.013 IoU in B), at a
  fraction of the cost of a DFT.

Each is applied to C alone, then both together. Decision rule, fixed before the runs: a
change is adopted only if its mean paired IoU gain over C on clean dev images is more
than 2 standard errors and it does not make the pipeline collapse under the noise grid
of ``src.robustness``.

Only the development split is read. Run from the repository root::

    python -m src.final_selection --workers 4
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import read_split
from src.evaluate import log_run
from src.pipeline import Stage, load_config, stages_from_config
from src.robustness import CLEAN, score_image

REFERENCE = Path("configs/pipeline_c.yaml")
OUTPUT = Path("experiments/results/final_selection")
CHANGES: dict[str, tuple[Stage, ...]] = {
    "c_reference": (),
    "mean_3": (Stage("denoise", "arithmetic", {"ksize": 3}),),
    "gauss7_s16": (Stage("enhance", "gaussian", {"kernel_size": 7, "sigma": 1.6}),),
    "mean_3_gauss7_s16": (
        Stage("denoise", "arithmetic", {"ksize": 3}),
        Stage("enhance", "gaussian", {"kernel_size": 7, "sigma": 1.6}),
    ),
}


def candidates(config: dict) -> dict[str, list[Stage]]:
    """Return ``{name: stages}``: Pipeline C with each change's stages swapped in."""
    reference = stages_from_config(config)
    names = [stage.name for stage in reference]
    result = {}
    for name, changes in CHANGES.items():
        stages = list(reference)
        for change in changes:
            if names.count(change.name) != 1:
                raise ValueError(f"reference needs exactly one {change.name!r} stage")
            stages[names.index(change.name)] = change
        result[name] = stages
    return result


def _score(args) -> list[dict]:
    pair, pipelines, scale = args
    return score_image(pair, pipelines, [(CLEAN[0], CLEAN[1], -1)], scale)


def summarise(per_image: pd.DataFrame, reference: str = "c_reference") -> pd.DataFrame:
    """One row per candidate, with its paired IoU difference to ``reference``."""
    table = per_image.pivot(index="image", columns="pipeline", values="iou")
    rows = []
    for name, group in per_image.groupby("pipeline", sort=False):
        delta = table[name] - table[reference]
        se = float(delta.std(ddof=1) / np.sqrt(len(delta)))
        rows.append({
            "setting": name, "images": len(group),
            "mean_iou": float(group["iou"].mean()),
            "std_iou": float(group["iou"].std(ddof=0)),
            "mean_dice": float(group["dice"].mean()),
            "time_per_image_s": float(group["time_s"].mean()),
            "delta_iou": float(delta.mean()), "se_delta": se,
            "z": float(delta.mean() / se) if se > 0 else 0.0,
            "wins": int((delta > 0).sum()), "losses": int((delta < 0).sum()),
            "worst_delta": float(delta.min()),
        })
    return pd.DataFrame(rows)


def run(config_path: str | Path = REFERENCE, output: str | Path = OUTPUT, *,
        workers: int = 1, limit: int | None = None,
        author: str | None = None) -> pd.DataFrame:
    """Score every candidate on the clean dev images, write CSVs and log each run."""
    config = load_config(config_path)
    defaults = config["defaults"]
    scale = float(defaults["data"]["working_scale"])
    pairs = read_split(Path(defaults["data"]["splits_dir"]) / "dev.txt")
    log = limit is None
    if limit is not None:
        pairs = pairs[:limit]
    pipelines = candidates(config)
    jobs = [(pair, pipelines, scale) for pair in pairs]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            chunks = list(pool.map(_score, jobs, chunksize=4))
    else:
        chunks = [_score(job) for job in jobs]
    per_image = pd.DataFrame([row for chunk in chunks for row in chunk])
    summary = summarise(per_image)

    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    columns = ["image", "iou", "dice", "time_s"]
    for name, group in per_image.groupby("pipeline", sort=False):
        group[columns].sort_values("image").to_csv(out / f"{name}_per_image.csv",
                                                   index=False)
    summary.to_csv(out / "summary.csv", index=False)
    if log:
        for row in summary.itertuples(index=False):
            log_run(
                pipeline="pipeline_c", stage="final_selection", method=row.setting,
                params=json.dumps({
                    "reference": Path(config_path).as_posix(), "scale": scale,
                    "stages": [stage.label for stage in pipelines[row.setting]],
                }),
                seed=None, time_s=row.time_per_image_s * row.images, split="dev",
                metrics={"mean_iou": row.mean_iou, "std_iou": row.std_iou,
                         "mean_dice": row.mean_dice, "delta_iou": row.delta_iou},
                author=author, log_path=defaults["experiments"]["log_file"],
            )
    return summary


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=REFERENCE)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit", type=int, help="first N dev images only (not logged)")
    parser.add_argument("--author", default=None)
    args = parser.parse_args()
    summary = run(args.config, workers=args.workers, limit=args.limit, author=args.author)
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()

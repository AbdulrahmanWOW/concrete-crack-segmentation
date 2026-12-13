"""In-pipeline segmentation ablations on the frozen development split (#48).

Owner: Nour Eldeen Mohamed (@nouramma), Segmentation Engineer.

Starts from ``configs/pipeline_b.yaml`` (3x3 median denoising followed by 3x3
Gaussian enhancement with sigma=0.8) and replaces only the ``segment`` stage so
every threshold and edge detector sees the exact same preprocessed image:

1. Threshold ablation: ``global`` (127), ``otsu``, ``adaptive_mean`` (151, 30),
   and ``adaptive_gaussian`` (151, 30, plus 31, 30 from the standalone study).
2. Edge-detector ablation (Sobel vs LoG): ``sobel`` at thresholds 10, 20, 40 and
   ``log`` (ksize=5, sigma=1.0) at thresholds 2, 5, 10 (each bracketing its
   in-pipeline peak), plus optional 5x5 elliptical ``closing`` on each detector
   to test whether joining double-edge ridges recovers the crack interior.

Only ``dev.txt`` is ever read; any ``test`` split path is rejected.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import load_image, load_mask, read_split
from src.evaluate import log_run
from src.metrics import dice, iou
from src.pipeline import Stage, load_config, resolve_stage, stages_from_config

DEFAULT_CONFIG = Path("configs/pipeline_b.yaml")
DEFAULT_OUTPUT = Path("experiments/results/segmentation_ablation")


def _stage_key(stage: Stage) -> tuple[str, str | None, str]:
    return stage.name, stage.method, repr(sorted(stage.params.items()))


def candidates(config: dict) -> list[tuple[str, str, list[Stage]]]:
    """Return ``(study, setting_name, stages)`` variants around a reference config.

    Replaces only the single ``segment`` stage of ``config`` (and appends one
    optional ``refine`` closing stage for the two ``*_closed`` edge variants).
    """
    reference = stages_from_config(config)
    seg_indices = [idx for idx, stage in enumerate(reference) if stage.name == "segment"]
    if len(seg_indices) != 1:
        raise ValueError("Reference config must contain exactly one 'segment' stage")
    seg_idx = seg_indices[0]
    prefix = reference[:seg_idx]
    suffix = reference[seg_idx + 1:]

    threshold_variants = [
        ("global_127", Stage("segment", "global", {"threshold": 127})),
        ("otsu", Stage("segment", "otsu")),
        ("adaptive_mean_151_30", Stage("segment", "adaptive_mean",
                                       {"block_size": 151, "c": 30})),
        ("adaptive_gaussian_151_30", Stage("segment", "adaptive_gaussian",
                                           {"block_size": 151, "c": 30})),
        ("adaptive_gaussian_31_30", Stage("segment", "adaptive_gaussian",
                                          {"block_size": 31, "c": 30})),
    ]
    edge_variants: list[tuple[str, list[Stage]]] = []
    for threshold in (10, 20, 40):
        edge_variants.append((
            f"sobel_{threshold}",
            [Stage("segment", "sobel", {"threshold": threshold})],
        ))
    for threshold in (2, 5, 10):
        edge_variants.append((
            f"log_{threshold}",
            [Stage("segment", "log", {"ksize": 5, "sigma": 1.0, "threshold": threshold})],
        ))
    closing = Stage("refine", None, {"ops": ["closing"], "se_shape": "ellipse", "se_size": 5})
    edge_variants.append((
        "sobel_20_closed",
        [Stage("segment", "sobel", {"threshold": 20}), closing],
    ))
    edge_variants.append((
        "sobel_40_closed",
        [Stage("segment", "sobel", {"threshold": 40}), closing],
    ))
    edge_variants.append((
        "log_5_closed",
        [Stage("segment", "log", {"ksize": 5, "sigma": 1.0, "threshold": 5}), closing],
    ))

    grid: list[tuple[str, str, list[Stage]]] = []
    for name, seg_stage in threshold_variants:
        grid.append(("threshold_method", name, prefix + [seg_stage] + suffix))
    for name, tail in edge_variants:
        grid.append(("sobel_vs_log", name, prefix + tail + suffix))
    return grid


def _ensure_dev_manifest(manifest: Path) -> Path:
    """Reject any non-development split manifest."""
    if manifest.stem.lower() != "dev":
        raise ValueError(f"Segmentation ablations are dev-only; refusing {manifest}")
    return manifest


def score_candidates(
    pairs: list[tuple[str, str]],
    grid: list[tuple[str, str, list[Stage]]],
    scale: float,
) -> tuple[dict[str, pd.DataFrame], list[dict[str, object]]]:
    """Score every candidate on ``pairs``, caching shared preprocessing per image."""
    if not pairs:
        raise ValueError("Evaluation split is empty")
    stage_names = {stage.name for _, _, stages in grid for stage in stages}
    functions = {name: resolve_stage(name) for name in stage_names}
    records: dict[str, list[dict[str, object]]] = {name: [] for _, name, _ in grid}

    for image_path, mask_path in pairs:
        gray = load_image(image_path, scale=scale)
        truth = load_mask(mask_path, scale=scale)
        if gray.shape != truth.shape:
            raise ValueError(
                f"Image and mask shapes differ for {image_path}: "
                f"{gray.shape} != {truth.shape}"
            )
        cache: dict[tuple, tuple[np.ndarray, float]] = {(): (gray, 0.0)}
        stem = Path(image_path).stem
        for _, name, stages in grid:
            key: tuple = ()
            for stage in stages:
                parent = key
                key = parent + (_stage_key(stage),)
                if key not in cache:
                    current, elapsed_before = cache[parent]
                    start = time.perf_counter()
                    fn = functions[stage.name]
                    out = (fn(current, **stage.params) if stage.method is None
                           else fn(current, stage.method, **stage.params))
                    cache[key] = (out, elapsed_before + (time.perf_counter() - start))
            prediction, elapsed = cache[key]
            binary = (prediction > 0).astype(np.uint8)
            records[name].append({
                "image": stem,
                "iou": iou(binary, truth),
                "dice": dice(binary, truth),
                "crack_area_percent": float(binary.mean() * 100.0),
                "time_s": float(elapsed),
            })

    tables: dict[str, pd.DataFrame] = {}
    summaries: list[dict[str, object]] = []
    columns = ["image", "iou", "dice", "crack_area_percent", "time_s"]
    for study, name, stages in grid:
        table = pd.DataFrame(records[name], columns=columns)
        tables[name] = table
        areas = table["crack_area_percent"].to_numpy()
        summaries.append({
            "study": study,
            "setting": name,
            "stages": " -> ".join(stage.label for stage in stages),
            "images": len(table),
            "mean_iou": float(table["iou"].mean()),
            "std_iou": float(table["iou"].std(ddof=0)),
            "mean_dice": float(table["dice"].mean()),
            "time_per_image_s": float(table["time_s"].mean()),
            "mean_area_percent": float(areas.mean()),
            "empty_masks": int(np.sum(areas == 0.0)),
        })
    return tables, summaries


def run(
    config_path: str | Path = DEFAULT_CONFIG,
    output: str | Path = DEFAULT_OUTPUT,
    *,
    author: str = "nouramma",
    manifest: str | Path | None = None,
    log_path: str | Path | None = None,
) -> pd.DataFrame:
    """Run all segmentation ablations on dev, log every run, and write CSVs."""
    config_file = Path(config_path)
    config = load_config(config_file)
    defaults = config["defaults"]
    dev_manifest = _ensure_dev_manifest(
        Path(manifest) if manifest is not None
        else Path(defaults["data"]["splits_dir"]) / "dev.txt"
    )
    scale = float(defaults["data"]["working_scale"])
    seed = int(defaults["split"]["seed"])
    target_log = Path(log_path) if log_path is not None else Path(
        defaults["experiments"]["log_file"]
    )
    out_dir = Path(output)
    out_dir.mkdir(parents=True, exist_ok=True)

    pairs = read_split(dev_manifest)
    grid = candidates(config)
    tables, summaries = score_candidates(pairs, grid, scale)

    rows = []
    for row, (_, name, stages) in zip(summaries, grid):
        table = tables[name]
        metrics = {
            "mean_iou": float(row["mean_iou"]),
            "std_iou": float(row["std_iou"]),
            "mean_dice": float(row["mean_dice"]),
            "time_per_image_s": float(row["time_per_image_s"]),
            "mean_area_percent": float(row["mean_area_percent"]),
        }
        params = json.dumps({
            "reference": config_file.as_posix(),
            "scale": scale,
            "stages": [stage.label for stage in stages],
            "study": row["study"],
        }, sort_keys=True)
        run_id = log_run(
            pipeline=config["name"],
            stage="segmentation_ablation",
            method=name,
            params=params,
            seed=seed,
            time_s=float(table["time_s"].sum()),
            split="dev",
            metrics=metrics,
            author=author,
            log_path=target_log,
        )
        per_image = table.copy()
        per_image["run_id"] = run_id
        per_image.to_csv(out_dir / f"{name}_per_image.csv", index=False)
        rows.append({"run_id": run_id, **row})

    summary_df = pd.DataFrame(rows)
    summary_df.to_csv(out_dir / "summary.csv", index=False)
    return summary_df


def main() -> None:
    """CLI entry point for the in-pipeline segmentation ablation study."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--author", default="nouramma")
    args = parser.parse_args()
    summary = run(args.config, args.output, author=args.author)
    for row in summary.to_dict(orient="records"):
        print(
            f"{row['study']:16s}  {row['setting']:25s}  "
            f"IoU {row['mean_iou']:.4f} +- {row['std_iou']:.4f}  "
            f"Dice {row['mean_dice']:.4f}  {row['time_per_image_s']:.4f} s/img"
        )


if __name__ == "__main__":
    main()

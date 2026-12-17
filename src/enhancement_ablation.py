"""Pipeline-B enhancement ablation and stage-by-stage diagnostic figures (#46).

The five ablations all start from ``configs/pipeline_b.yaml``.  They preserve its
3x3 median denoiser and adaptive-mean segmentation stage, changing only the
enhancement stage: none, the configured 3x3 Gaussian (sigma 0.8), histogram
equalization, robust contrast stretching, or gamma 0.7.  The study is dev-only.

``save_stage_by_stage_figures`` recreates the selection measurements in notebook
01a: it chooses a typical image nearest the median feature profile, the lowest
standard-deviation image, and the image with the largest blurred-illumination span.
It renders every ``keep_intermediates`` stage of Pipelines A, B, and C, with the
histogram immediately before and after each pipeline's enhancement stage.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np
import pandas as pd

from src.data import load_image, load_mask, read_split
from src.evaluate import log_run
from src.metrics import dice, iou
from src.pipeline import Pipeline, Stage, load_config, pipeline_from_config, resolve_stage
from src.pipeline import stages_from_config


DEFAULT_CONFIG = Path("configs/pipeline_b.yaml")
DEFAULT_OUTPUT = Path("experiments/results/enhancement_ablation")
DEFAULT_FIGURES = Path("report/figures")
GAMMA = 0.7


def _ensure_dev_manifest(manifest: Path) -> Path:
    """Reject a non-development manifest so no selection occurs on the test set."""
    if manifest.stem.lower() != "dev":
        raise ValueError(f"Enhancement ablation is dev-only; refusing {manifest}")
    return manifest


def _enhancement_index(stages: list[Stage]) -> int:
    """Return the one enhancement-stage index in a Pipeline-B stage sequence."""
    indices = [index for index, stage in enumerate(stages) if stage.name == "enhance"]
    if len(indices) != 1:
        raise ValueError("Reference config must contain exactly one 'enhance' stage")
    return indices[0]


def candidates(config: dict) -> list[tuple[str, list[Stage]]]:
    """Build five one-factor enhancement variants from the Pipeline-B reference.

    Gamma 0.7 is the modest shadow-lifting value already justified in the enhancement
    study.  Contrast stretching keeps its 2nd/98th-percentile defaults, avoiding a
    separately tuned parameter.  The configured Gaussian is included as the reference.
    """
    reference = stages_from_config(config)
    index = _enhancement_index(reference)
    prefix, suffix = reference[:index], reference[index + 1:]
    variants: tuple[tuple[str, Stage | None], ...] = (
        ("none", None),
        ("gaussian_3_sigma_0_8", reference[index]),
        ("histogram_equalization", Stage("enhance", "histogram_equalization")),
        ("contrast_stretch", Stage("enhance", "contrast_stretch")),
        ("gamma_0_7", Stage("enhance", "gamma", {"gamma": GAMMA})),
    )
    return [(name, prefix + ([] if stage is None else [stage]) + suffix)
            for name, stage in variants]


def _run_stages(
    gray: np.ndarray, stages: list[Stage], functions: dict[str, object]
) -> tuple[np.ndarray, float]:
    """Execute stages once, returning the binary prediction and pipeline-only time."""
    image = gray
    start = time.perf_counter()
    for stage in stages:
        function = functions[stage.name]
        image = (function(image, **stage.params) if stage.method is None
                 else function(image, stage.method, **stage.params))
    return (image > 0).astype(np.uint8), time.perf_counter() - start


def score_candidates(
    pairs: list[tuple[str, str]], variants: list[tuple[str, list[Stage]]], scale: float
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Score variants, retaining only one loaded image/mask pair at a time."""
    if not pairs:
        raise ValueError("Evaluation split is empty")
    names = {stage.name for _, stages in variants for stage in stages}
    functions = {name: resolve_stage(name) for name in names}
    records: dict[str, list[dict[str, object]]] = {name: [] for name, _ in variants}
    for image_path, mask_path in pairs:
        gray = load_image(image_path, scale=scale)
        truth = load_mask(mask_path, scale=scale)
        if gray.shape != truth.shape:
            raise ValueError(f"Image and mask shapes differ for {image_path}")
        for name, stages in variants:
            prediction, elapsed = _run_stages(gray, stages, functions)
            records[name].append({
                "image": Path(image_path).stem,
                "iou": iou(prediction, truth),
                "dice": dice(prediction, truth),
                "crack_area_percent": float(prediction.mean() * 100.0),
                "time_s": elapsed,
            })
    tables = {name: pd.DataFrame(rows) for name, rows in records.items()}
    rows = []
    for name, stages in variants:
        table = tables[name]
        rows.append({
            "setting": name,
            "stages": " -> ".join(stage.label for stage in stages),
            "images": len(table),
            "mean_iou": float(table["iou"].mean()),
            "std_iou": float(table["iou"].std(ddof=0)),
            "mean_dice": float(table["dice"].mean()),
            "time_per_image_s": float(table["time_s"].mean()),
            "mean_area_percent": float(table["crack_area_percent"].mean()),
        })
    return tables, pd.DataFrame(rows)


def run(
    config_path: str | Path = DEFAULT_CONFIG,
    output: str | Path = DEFAULT_OUTPUT,
    *,
    author: str = "Fares-Abdullatif",
    manifest: str | Path | None = None,
    log_path: str | Path | None = None,
) -> pd.DataFrame:
    """Run, log, and save the five dev-only Pipeline-B enhancement ablations."""
    config_file = Path(config_path)
    config = load_config(config_file)
    defaults = config["defaults"]
    dev_manifest = _ensure_dev_manifest(
        Path(manifest) if manifest is not None
        else Path(defaults["data"]["splits_dir"]) / "dev.txt"
    )
    scale = float(defaults["data"]["working_scale"])
    variants = candidates(config)
    tables, summary = score_candidates(read_split(dev_manifest), variants, scale)
    target_log = Path(log_path) if log_path is not None else Path(
        defaults["experiments"]["log_file"]
    )
    out_dir = Path(output)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_ids = []
    for row, (name, stages) in zip(summary.to_dict("records"), variants):
        table = tables[name]
        run_id = log_run(
            pipeline=config["name"],
            stage="enhancement_ablation_pipeline",
            method=name,
            params=json.dumps({
                "reference": config_file.as_posix(), "scale": scale,
                "stages": [stage.label for stage in stages],
            }, sort_keys=True),
            seed=int(defaults["split"]["seed"]),
            time_s=float(table["time_s"].sum()), split="dev",
            metrics={key: float(row[key]) for key in (
                "mean_iou", "std_iou", "mean_dice", "time_per_image_s",
                "mean_area_percent",
            )},
            author=author, log_path=target_log,
        )
        per_image = table.copy()
        per_image["run_id"] = run_id
        per_image.to_csv(out_dir / f"{name}_per_image.csv", index=False)
        run_ids.append(run_id)
    summary.insert(0, "run_id", run_ids)
    summary.to_csv(out_dir / "summary.csv", index=False)
    return summary


def _image_statistics(
    pairs: list[tuple[str, str]], scale: float
) -> pd.DataFrame:
    """Recreate notebook 01a selection features on dev images at the working scale."""
    rows = []
    for image_path, mask_path in pairs:
        image = load_image(image_path, scale=scale)
        mask = load_mask(mask_path, scale=scale).astype(bool)
        background = image[~mask]
        crack = image[mask]
        field = cv2.GaussianBlur(image, (0, 0), sigmaX=20, sigmaY=20)
        rows.append({
            "image": Path(image_path).stem,
            "mean": float(image.mean()), "std": float(image.std()),
            "crack_fraction_pct": float(mask.mean() * 100.0),
            "contrast_cnr": float((background.mean() - crack.mean()) / background.std()),
            "illumination_span": float(field.max() - field.min()),
            "path": Path(image_path).as_posix(),
        })
    return pd.DataFrame(rows)


def choose_examples(
    manifest: str | Path, scale: float
) -> list[tuple[str, str, str]]:
    """Select typical, low-contrast, and unevenly lit examples from notebook-01 metrics."""
    stats = _image_statistics(read_split(_ensure_dev_manifest(Path(manifest))), scale)
    columns = ["mean", "std", "crack_fraction_pct", "contrast_cnr", "illumination_span"]
    z = (stats[columns] - stats[columns].median()) / stats[columns].std(ddof=0)
    typical = stats.loc[z.abs().mean(axis=1).idxmin()]
    low_contrast = stats.loc[stats["std"].idxmin()]
    uneven = stats.loc[stats["illumination_span"].idxmax()]
    return [
        ("typical", str(typical["image"]), str(typical["path"])),
        ("low contrast", str(low_contrast["image"]), str(low_contrast["path"])),
        ("unevenly lit", str(uneven["image"]), str(uneven["path"])),
    ]


def _enhancement_pair(pipeline: Pipeline) -> tuple[np.ndarray, np.ndarray]:
    """Return the images immediately before and after the enhancement stage."""
    keys = [step.key for step in pipeline.intermediates]
    index = next(index for index, key in enumerate(keys) if key.endswith("_enhance"))
    return pipeline.intermediates[index - 1].image, pipeline.intermediates[index].image


def _display_vmax(image: np.ndarray) -> int:
    """Use the binary 0/1 range for masks and the 8-bit range for gray images."""
    return 1 if image.size and image.max() <= 1 else 255


def _stage_title(key: str, label: str) -> str:
    """Shorten a configured label enough to keep the stage figure readable."""
    if key == "input":
        return "input"
    return label.split(" (", maxsplit=1)[0].replace("_", " ")


def save_stage_by_stage_figures(
    config_path: str | Path = DEFAULT_CONFIG,
    output: str | Path = DEFAULT_FIGURES,
    *,
    manifest: str | Path | None = None,
) -> list[Path]:
    """Save A/B/C stage figures for the three notebook-01 dev examples.

    Each figure has one row per pipeline: the input followed by every retained stage
    output and an overlaid histogram immediately before/after enhancement. It uses
    ``keep_intermediates=True`` rather than recreating stages outside the pipeline.
    """
    import matplotlib.pyplot as plt

    config = load_config(config_path)
    defaults = config["defaults"]
    dev_manifest = _ensure_dev_manifest(
        Path(manifest) if manifest is not None
        else Path(defaults["data"]["splits_dir"]) / "dev.txt"
    )
    scale = float(defaults["data"]["working_scale"])
    examples = choose_examples(dev_manifest, scale)
    out_dir = Path(output)
    out_dir.mkdir(parents=True, exist_ok=True)
    config_dir = Path(config_path).parent
    saved = []
    for category, stem, image_path in examples:
        gray = load_image(image_path, scale=scale)
        pipelines = [
            pipeline_from_config(
                config_dir / f"pipeline_{letter}.yaml", keep_intermediates=True
            )
            for letter in "abc"
        ]
        for pipeline in pipelines:
            pipeline(gray)
        columns = max(len(pipeline.intermediates) for pipeline in pipelines) + 1
        figure, axes = plt.subplots(3, columns, figsize=(3.2 * columns, 9),
                                    constrained_layout=True)
        for row, pipeline in enumerate(pipelines):
            for column, step in enumerate(pipeline.intermediates):
                axis = axes[row, column]
                axis.imshow(step.image, cmap="gray", vmin=0, vmax=_display_vmax(step.image))
                axis.set_title(_stage_title(step.key, step.label), fontsize=9)
                axis.axis("off")
            for column in range(len(pipeline.intermediates), columns - 1):
                axes[row, column].axis("off")
            histogram = axes[row, -1]
            before, after = _enhancement_pair(pipeline)
            histogram.hist(before.ravel(), bins=128, range=(0, 256), alpha=0.6,
                           label="before enhance")
            histogram.hist(after.ravel(), bins=128, range=(0, 256), alpha=0.6,
                           label="after enhance")
            histogram.set(xlim=(0, 255), title="enhancement histogram")
            histogram.set_ylabel(pipeline.name)
            histogram.legend(fontsize=7)
        figure.suptitle(f"{category.title()} dev image {stem}: Pipeline A/B/C stages")
        destination = out_dir / f"pipeline_stages_{stem}.png"
        figure.savefig(destination, dpi=150)
        plt.close(figure)
        saved.append(destination)
    pd.DataFrame(examples, columns=["category", "image", "path"]).to_csv(
        out_dir / "stage_examples.csv", index=False
    )
    return saved


def main() -> None:
    """Run the enhancement ablation and optionally save the stage diagnostic figures."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--author", default="Fares-Abdullatif")
    parser.add_argument("--figures", action="store_true")
    args = parser.parse_args()
    summary = run(args.config, args.output, author=args.author)
    print(summary[["setting", "mean_iou", "std_iou", "mean_dice", "time_per_image_s"]]
          .to_string(index=False))
    if args.figures:
        for path in save_stage_by_stage_figures(args.config):
            print(f"Saved {path}")


if __name__ == "__main__":
    main()

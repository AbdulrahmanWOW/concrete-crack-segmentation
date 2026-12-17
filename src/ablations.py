"""Collect the M4 ablations into one table: ``experiments/results/ablations.csv`` (#44).

Every row is recomputed from a committed per-image CSV (dev split, 311 images), so all
rows use the same definitions:

- ``mean_iou``, ``mean_dice``: mean over images;
- ``std_iou``: standard deviation of IoU across images (ddof=0);
- ``time_per_image_s``: mean wall time from the run that wrote the file. Times compare
  settings *within* one ablation (same run, same machine), not across ablations;
- ``delta_iou``: mean paired difference to the ablation's reference setting, with
  ``se_delta`` its standard error and ``wins`` / ``losses`` the images where the
  setting is better / worse than the reference.

Each ablation changes one factor of Pipeline B or C. Its reference row must equal the
committed ``pipelines/pipeline_<b|c>_dev_per_image.csv`` image by image; :func:`build`
checks this, so all studies are known to start from the same pipeline.

Run from the repository root::

    python -m src.ablations
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

RESULTS_DIR = Path(__file__).resolve().parents[1] / "experiments" / "results"
OUTPUT = "ablations.csv"
REFERENCE_FILES = {
    "pipeline_b": "pipelines/pipeline_b_dev_per_image.csv",
    "pipeline_c": "pipelines/pipeline_c_dev_per_image.csv",
}
COLUMNS = [
    "ablation", "question", "issue", "reference_pipeline", "setting", "is_reference",
    "images", "mean_iou", "std_iou", "mean_dice", "time_per_image_s", "delta_iou",
    "se_delta", "wins", "losses", "source",
]


@dataclass(frozen=True)
class Setting:
    """One row of an ablation: a label, its per-image CSV and an optional row filter."""

    label: str
    source: str
    where: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class Ablation:
    """One question, answered by changing one factor of ``reference_pipeline``."""

    name: str
    question: str
    issue: str
    reference_pipeline: str
    reference: Setting
    others: tuple[Setting, ...]


def _per_setting(folder: str, labels: dict[str, str]) -> tuple[Setting, ...]:
    return tuple(Setting(label, f"{folder}/{stem}_per_image.csv")
                 for stem, label in labels.items())


_ENH = "enhancement_ablation"
_FREQ = "restoration_frequency_ablation"
_DENOISE = f"{_FREQ}/denoise_noise_per_image.csv"
_SEG = "segmentation_ablation"

ABLATIONS: tuple[Ablation, ...] = (
    Ablation(
        "enhancement", "Does an enhancement step before the threshold help?", "#46",
        "pipeline_b",
        Setting("gaussian 3x3, sigma 0.8", f"{_ENH}/gaussian_3_sigma_0_8_per_image.csv"),
        _per_setting(_ENH, {
            "none": "no enhancement",
            "gamma_0_7": "gamma 0.7",
            "contrast_stretch": "contrast stretch",
            "histogram_equalization": "histogram equalization",
        }),
    ),
    Ablation(
        "smoothing_domain", "Spatial or frequency-domain smoothing?", "#47", "pipeline_b",
        Setting("spatial Gaussian 3x3, sigma 0.8",
                f"{_FREQ}/spatial_vs_freq_spatial_gaussian_3x3_per_image.csv"),
        tuple(Setting(label, f"{_FREQ}/spatial_vs_freq_{stem}_per_image.csv")
              for stem, label in {
            "freq_gaussian_d0_1x": "Gaussian LPF D0 0.199 (matches sigma 0.8)",
            "freq_gaussian_d0_0_5x": "Gaussian LPF D0 0.099",
            "freq_gaussian_d0_2x": "Gaussian LPF D0 0.398",
            "freq_ideal_best_d0": "ideal LPF D0 0.099",
            "freq_butterworth_best_d0": "Butterworth LPF D0 0.099, order 2",
        }.items()),
    ),
    Ablation(
        "denoise_filter", "Which denoising filter (clean images)?", "#47", "pipeline_b",
        Setting("median 3x3", _DENOISE, (("noise", "none"), ("denoise", "median_3"))),
        tuple(Setting(label, _DENOISE, (("noise", "none"), ("denoise", key)))
              for key, label in {
            "none": "no denoising",
            "mean_3": "mean 3x3",
            "alpha_trimmed_3": "alpha-trimmed mean 3x3, d 2",
        }.items()),
    ),
    Ablation(
        "threshold_method", "Global, Otsu or adaptive threshold?", "#48", "pipeline_b",
        Setting("adaptive mean, block 151, C 30",
                f"{_SEG}/adaptive_mean_151_30_per_image.csv"),
        _per_setting(_SEG, {
            "global_127": "global 127",
            "otsu": "Otsu",
            "adaptive_gaussian_151_30": "adaptive Gaussian, block 151, C 30",
            "adaptive_gaussian_31_30": "adaptive Gaussian, block 31, C 30",
        }),
    ),
    Ablation(
        "edge_detector", "Sobel or LoG edges instead of an intensity threshold?", "#48",
        "pipeline_b",
        Setting("adaptive mean, block 151, C 30",
                f"{_SEG}/adaptive_mean_151_30_per_image.csv"),
        _per_setting(_SEG, {
            "sobel_20": "Sobel 20",
            "sobel_40": "Sobel 40",
            "sobel_40_closed": "Sobel 40 + closing",
            "log_5": "LoG 5",
            "log_5_closed": "LoG 5 + closing",
        }),
    ),
    Ablation(
        "morphology", "Does morphological refinement help?", "#49", "pipeline_c",
        Setting("closing + removal < 32 px", REFERENCE_FILES["pipeline_c"]),
        (Setting("no refinement (Pipeline B)", REFERENCE_FILES["pipeline_b"]),),
    ),
    Ablation(
        "morphology_order", "Opening then closing, or closing then opening?", "#49",
        "pipeline_c",
        Setting("closing only", "morphology_order_closing_only_dev.csv"),
        (
            Setting("opening then closing", "morphology_order_opening_then_closing_dev.csv"),
            Setting("closing then opening", "morphology_order_closing_then_opening_dev.csv"),
        ),
    ),
    Ablation(
        "final_selection", "Do the B ablations' best changes also help inside C?", "#44",
        "pipeline_c",
        Setting("Pipeline C (median 3x3, Gaussian 3x3)",
                "final_selection/c_reference_per_image.csv"),
        (
            Setting("mean 3x3 instead of median (final)",
                    "final_selection/mean_3_per_image.csv"),
            Setting("Gaussian 7x7, sigma 1.6 instead of 3x3",
                    "final_selection/gauss7_s16_per_image.csv"),
            Setting("both changes", "final_selection/mean_3_gauss7_s16_per_image.csv"),
        ),
    ),
)


def read_setting(setting: Setting, results_dir: Path = RESULTS_DIR) -> pd.DataFrame:
    """Return the per-image rows of one setting, indexed by zero-padded image ID."""
    table = pd.read_csv(results_dir / setting.source, dtype={"image": str})
    for column, value in setting.where:
        table = table[table[column] == value]
    if table.empty or table["image"].duplicated().any():
        raise ValueError(f"{setting.source} {dict(setting.where)}: expected one row per image")
    return table.set_index("image")[["iou", "dice", "time_s"]]


def compare(table: pd.DataFrame, reference: pd.DataFrame) -> dict[str, float]:
    """Summarise ``table`` and its paired difference to ``reference`` (same images)."""
    if set(table.index) != set(reference.index):
        raise ValueError("setting and reference cover different images")
    delta = table["iou"] - reference.loc[table.index, "iou"]
    return {
        "images": len(table),
        "mean_iou": float(table["iou"].mean()),
        "std_iou": float(table["iou"].std(ddof=0)),
        "mean_dice": float(table["dice"].mean()),
        "time_per_image_s": float(table["time_s"].mean()),
        "delta_iou": float(delta.mean()),
        "se_delta": float(delta.std(ddof=1) / np.sqrt(len(delta))) if len(delta) > 1 else 0.0,
        "wins": int((delta > 0).sum()),
        "losses": int((delta < 0).sum()),
    }


def build(ablations=ABLATIONS, results_dir: str | Path = RESULTS_DIR,
          atol: float = 1e-9) -> pd.DataFrame:
    """Return the ablation table; raise if a reference differs from its pipeline."""
    results_dir = Path(results_dir)
    rows = []
    for ablation in ablations:
        reference = read_setting(ablation.reference, results_dir)
        pipeline = read_setting(
            Setting(ablation.reference_pipeline, REFERENCE_FILES[ablation.reference_pipeline]),
            results_dir,
        )
        gap = (reference["iou"] - pipeline.loc[reference.index, "iou"]).abs().max()
        if len(reference) != len(pipeline) or gap > atol:
            raise ValueError(f"{ablation.name}: reference differs from "
                             f"{ablation.reference_pipeline} (max |diff| {gap:.3g})")
        for setting in (ablation.reference,) + ablation.others:
            rows.append({
                "ablation": ablation.name, "question": ablation.question,
                "issue": ablation.issue, "reference_pipeline": ablation.reference_pipeline,
                "setting": setting.label, "is_reference": setting is ablation.reference,
                **compare(read_setting(setting, results_dir), reference),
                "source": setting.source,
            })
    return pd.DataFrame(rows, columns=COLUMNS)


def main() -> None:
    """Write ``experiments/results/ablations.csv`` and print it."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()
    table = build(results_dir=args.results_dir)
    table.to_csv(args.results_dir / OUTPUT, index=False)
    with pd.option_context("display.width", 160, "display.max_columns", 20):
        print(table.drop(columns=["question", "source"]).round(4).to_string(index=False))


if __name__ == "__main__":
    main()

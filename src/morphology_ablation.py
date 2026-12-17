"""Development-only morphology order ablation and failure-stage exports.

Run from the repository root:
    python -m src.morphology_ablation --run-ablations --save-failure-examples
This module deliberately has no test-split option.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.data import load_image, load_mask
from src.evaluate import _pairs, evaluate, log_run, select_worst_images
from src.pipeline import Pipeline, Stage, load_config, stages_from_config


AUTHOR = "Rahma22-AI"
CONFIG = Path("configs/pipeline_c.yaml")
RESULTS = Path("experiments/results")
ABLATION_SETTINGS = {
    "opening_then_closing": [
        {"op": "opening"},
        {"op": "closing"},
        {"op": "remove_small_objects", "min_size": 32},
    ],
    "closing_then_opening": [
        {"op": "closing"},
        {"op": "opening"},
        {"op": "remove_small_objects", "min_size": 32},
    ],
    "closing_only": [
        {"op": "closing"},
        {"op": "remove_small_objects", "min_size": 32},
    ],
}


def _pipeline_with_ops(config: dict, setting: str, operations: list[dict]) -> Pipeline:
    """Build Pipeline C with only the order of its refine operations changed."""
    stages = stages_from_config(config)
    updated = []
    found_refine = False
    for stage in stages:
        if stage.name == "refine":
            params = dict(stage.params)
            params["ops"] = operations
            updated.append(Stage(stage.name, stage.method, params))
            found_refine = True
        else:
            updated.append(stage)
    if not found_refine:
        raise ValueError("Pipeline C config must contain a refine stage")
    return Pipeline(f"pipeline_c_{setting}", updated)


def run_order_ablation(author: str = AUTHOR) -> pd.DataFrame:
    """Run the three required morphology orders on dev and log every run."""
    config = load_config(CONFIG)
    scale = float(config["defaults"]["data"]["working_scale"])
    seed = int(config["defaults"]["split"]["seed"])
    log_path = config["defaults"]["experiments"]["log_file"]
    RESULTS.mkdir(parents=True, exist_ok=True)
    rows = []

    for setting, operations in ABLATION_SETTINGS.items():
        pipeline = _pipeline_with_ops(config, setting, operations)
        table, summary = evaluate(pipeline, "dev", scale=scale)
        per_image_path = RESULTS / f"morphology_order_{setting}_dev.csv"
        table.to_csv(per_image_path, index=False)
        mean_dice = float(table["dice"].mean())
        time_per_image = float(table["time_s"].mean())
        metrics = {
            "mean_iou": float(summary["mean"]),
            "std_iou": float(summary["std"]),
            "mean_dice": mean_dice,
            "time_per_image_s": time_per_image,
        }
        elapsed = float(table["time_s"].sum())
        log_run(
            pipeline=pipeline.name,
            stage="morphology_order_ablation",
            method=" -> ".join(item["op"] for item in operations),
            params={
                "reference": "configs/pipeline_c.yaml",
                "se_shape": "ellipse",
                "se_size": 5,
                "small_object_min_size": 32,
                "ops": operations,
            },
            seed=seed,
            time_s=elapsed,
            split="dev",
            metrics=metrics,
            author=author,
            log_path=log_path,
        )
        rows.append({
            "setting": setting,
            "mean_iou": metrics["mean_iou"],
            "std_iou": metrics["std_iou"],
            "mean_dice": mean_dice,
            "time_per_image_s": time_per_image,
            "images": len(table),
        })

    summary_table = pd.DataFrame(rows)
    summary_table.to_csv(
        RESULTS / "morphology_order_ablation_dev_summary.csv", index=False
    )
    return summary_table


def _display_panel(image: np.ndarray, label: str) -> np.ndarray:
    """Convert a stage image to a labelled uint8 grayscale panel."""
    panel = np.asarray(image)
    if panel.dtype != np.uint8:
        panel = np.clip(panel, 0, 255).astype(np.uint8)
    elif panel.size and panel.max() <= 1:
        panel = panel * 255
    panel = panel.copy()
    cv2.putText(
        panel, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX,
        0.65, 255, 2, cv2.LINE_AA,
    )
    return panel


def export_worst_stage_examples(k: int = 5) -> list[Path]:
    """Save input, ground truth and every intermediate stage for A, B and C."""
    if k < 1:
        raise ValueError("k must be positive")
    config_dir = Path("configs")
    saved = []
    pairs = _pairs("dev")
    by_stem = {Path(image_path).stem: (image_path, mask_path)
               for image_path, mask_path in pairs}
    scale = float(load_config(CONFIG)["defaults"]["data"]["working_scale"])

    for letter in ("a", "b", "c"):
        pipeline_name = f"pipeline_{letter}"
        scores_path = RESULTS / "pipelines" / f"{pipeline_name}_dev_per_image.csv"
        worst = select_worst_images(scores_path, k=k)
        for row in worst.to_dict("records"):
            image_id = str(row["image"])
            if image_id not in by_stem:
                raise FileNotFoundError(
                    f"Image {image_id!r} from {scores_path} is absent from dev split"
                )
            image_path, mask_path = by_stem[image_id]
            image = load_image(image_path, scale=scale)
            truth = load_mask(mask_path, scale=scale)
            pipeline = __import__(
                "src.pipeline", fromlist=["pipeline_from_config"]
            ).pipeline_from_config(
                config_dir / f"{pipeline_name}.yaml", keep_intermediates=True
            )
            prediction = pipeline(image)
            panels = [_display_panel(image, "input")]
            panels.append(_display_panel(truth.astype(np.uint8), "ground truth"))
            for stage in pipeline.intermediates[1:]:
                panels.append(_display_panel(stage.image, stage.label))
            panels.append(_display_panel(prediction, "final prediction"))
            height = max(panel.shape[0] for panel in panels)
            normalized = [
                cv2.copyMakeBorder(
                    panel, 0, height - panel.shape[0], 0, 0,
                    cv2.BORDER_CONSTANT, value=0,
                )
                for panel in panels
            ]
            output = cv2.hconcat(normalized)
            destination = (
                RESULTS / "failure_examples_dev" / pipeline_name /
                f"{image_id}_stages.png"
            )
            destination.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(destination), output):
                raise OSError(f"Could not write failure figure: {destination}")
            saved.append(destination)
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Issue #49 development-only morphology analysis."
    )
    parser.add_argument("--run-ablations", action="store_true")
    parser.add_argument("--save-failure-examples", action="store_true")
    parser.add_argument("--author", default=AUTHOR)
    args = parser.parse_args()
    if not args.run_ablations and not args.save_failure_examples:
        parser.error("choose --run-ablations and/or --save-failure-examples")
    if args.run_ablations:
        summary = run_order_ablation(author=args.author)
        print(summary.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    if args.save_failure_examples:
        outputs = export_worst_stage_examples()
        print(f"Saved {len(outputs)} development failure-stage figures.")


if __name__ == "__main__":
    main()

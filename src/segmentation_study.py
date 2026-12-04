"""Compare crack segmentation methods against the frozen development split."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import yaml

from src.data import read_split
from src.evaluate import log_run
from src.ground_truth_analysis import pair_arrays
from src.metrics import iou
from src.segmentation import segment


_DETECTOR_CUTOFFS = {
    "roberts": (10, 20, 40, 60, 80),
    "prewitt": (10, 20, 40, 60, 80),
    "sobel": (10, 20, 40, 60, 80),
    "laplacian": (10, 20, 40),
    "log": (1, 2, 5, 10, 20, 40),
    "line": (5, 10, 20, 40),
}
_SETTINGS = (
    [("detectors", method, {"threshold": cutoff})
     for method, cutoffs in _DETECTOR_CUTOFFS.items() for cutoff in cutoffs]
    + [("thresholds", "global", {"threshold": cutoff}) for cutoff in (96, 127, 160)]
    + [("thresholds", "otsu", {})]
    + [("thresholds", method, {"block_size": size, "c": c})
       for method in ("adaptive_mean", "adaptive_gaussian")
       for size in (15, 31) for c in (5, 10, 15, 20, 25, 30, 40, 50)]
)


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_study(config_path: Path, data_root: Path, author: str | None = None) -> list[dict]:
    """Score and log every setting on dev, producing per-image and summary CSVs."""
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    data = config["data"]
    experiments = config["experiments"]
    scale = data["working_scale"]
    pairs = read_split(Path(data["splits_dir"]) / "dev.txt", data_root=data_root)
    output = Path(experiments["results_dir"]) / "segmentation"
    output.mkdir(parents=True, exist_ok=True)

    per_image = []
    results = [[] for _ in _SETTINGS]
    for image_path, mask_path in pairs:
        gray, truth = pair_arrays(image_path, mask_path, scale=scale)
        for (study, method, params), records in zip(_SETTINGS, results):
            start = time.perf_counter()
            prediction = segment(gray, method, **params)
            elapsed = time.perf_counter() - start
            row = {
                "study": study,
                "method": method,
                "parameters": json.dumps(params, sort_keys=True),
                "split": "dev",
                "image": Path(image_path).name,
                "iou": iou(prediction, truth),
                "processing_time_seconds": elapsed,
            }
            records.append(row)
            per_image.append(row)

    summary = []
    for records in results:
        sample = records[0]
        scores = [row["iou"] for row in records]
        elapsed = sum(row["processing_time_seconds"] for row in records)
        row = {
            **{key: sample[key] for key in ("study", "method", "parameters", "split")},
            "images": len(scores),
            "mean_iou": float(np.mean(scores)),
            "std_iou": float(np.std(scores)),
            "processing_time_seconds": elapsed,
        }
        summary.append(row)
        log_run(
            pipeline=row["study"], stage="segmentation", method=row["method"],
            params=f"scale={scale}; {row['parameters']}",
            seed=config["split"]["seed"], time_s=elapsed, split="dev",
            metrics={"mean_iou": row["mean_iou"]}, author=author,
            log_path=Path(experiments["log_file"]),
        )

    summary.sort(key=lambda row: (row["study"], -row["mean_iou"]))
    _write_csv(output / "summary.csv", summary)
    _write_csv(output / "per_image.csv", per_image)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--data-root", type=Path, default=Path("."))
    parser.add_argument("--author", help="Experiment author (defaults to the local username)")
    args = parser.parse_args()
    for row in run_study(args.config, args.data_root, args.author):
        print(f"{row['study']} {row['method']} {row['parameters']}: {row['mean_iou']:.4f}")


if __name__ == "__main__":
    main()

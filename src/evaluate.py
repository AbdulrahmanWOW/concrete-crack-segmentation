"""Experiment logging and per-image segmentation evaluation."""
from __future__ import annotations

import csv
import getpass
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import pandas as pd

from src.data import load_image, load_mask, read_split
from src.metrics import dice, iou


LOG_COLUMNS = [
    "run_id", "date", "author", "pipeline", "stage", "method", "params",
    "seed", "time_s", "split", "metric_name", "metric_value",
]
LEGACY_COLUMNS = [
    "run_id", "date", "author", "pipeline", "stage", "method", "parameters",
    "random_seed", "processing_time_seconds", "split", "metric_name",
    "metric_value",
]


def log_run(
    *,
    pipeline: str,
    stage: str,
    method: str,
    params: str | dict,
    seed: int | None,
    time_s: float,
    split: str,
    metrics: dict[str, float],
    author: str | None = None,
    log_path: str | Path = "experiments/log.csv",
) -> str:
    """Append one row per metric to experiments/log.csv and return the run ID."""
    if not metrics:
        raise ValueError("At least one metric is required")
    if time_s < 0:
        raise ValueError("time_s cannot be negative")

    path = Path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = LOG_COLUMNS
    if path.exists() and path.stat().st_size:
        with path.open("r", newline="", encoding="utf-8") as stream:
            header = next(csv.reader(stream), [])
        if header == LEGACY_COLUMNS:
            columns = LEGACY_COLUMNS
        elif header != LOG_COLUMNS:
            raise ValueError(f"Unrecognized experiment log header: {header}")

    run_id = uuid.uuid4().hex[:12]
    date = datetime.now(timezone.utc).isoformat(timespec="seconds")
    parameters = params if isinstance(params, str) else repr(params)

    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        if path.stat().st_size == 0:
            writer.writeheader()
        for name, value in metrics.items():
            row = {
                "run_id": run_id,
                "date": date,
                "author": author or getpass.getuser(),
                "pipeline": pipeline,
                "stage": stage,
                "method": method,
                "params": parameters,
                "seed": seed if seed is not None else "",
                "time_s": float(time_s),
                "split": split,
                "metric_name": name,
                "metric_value": float(value),
            }
            if columns == LEGACY_COLUMNS:
                row["parameters"] = row.pop("params")
                row["random_seed"] = row.pop("seed")
                row["processing_time_seconds"] = row.pop("time_s")
            writer.writerow(row)
    return run_id


def _pairs(
    split: str | Path | Iterable[tuple[str, str]],
) -> list[tuple[str, str]]:
    if not isinstance(split, (str, Path)):
        result = [(str(image), str(mask)) for image, mask in split]
        if not result:
            raise ValueError("Evaluation split is empty")
        return result

    manifest = (
        Path("data/splits") / f"{split}.txt"
        if str(split) in {"dev", "test"}
        else Path(split)
    )
    if not manifest.is_file():
        raise FileNotFoundError(f"Split manifest does not exist: {manifest}")
    return read_split(manifest)


def evaluate(
    pipeline_fn: Callable[[np.ndarray], np.ndarray],
    split: str | Path | Iterable[tuple[str, str]],
    *,
    scale: float = 0.25,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Return per-image IoU, Dice, predicted crack area (%) and runtime."""
    rows: list[dict[str, object]] = []
    for image_path, mask_path in _pairs(split):
        image = load_image(image_path, scale=scale)
        truth = load_mask(mask_path, scale=scale)
        if image.shape != truth.shape:
            raise ValueError(
                f"Image and mask shapes differ for {image_path}: "
                f"{image.shape} != {truth.shape}"
            )

        start = time.perf_counter()
        prediction = np.asarray(pipeline_fn(image))
        elapsed = time.perf_counter() - start
        if prediction.shape != truth.shape:
            raise ValueError(
                f"Pipeline output shape differs for {image_path}: "
                f"{prediction.shape} != {truth.shape}"
            )

        prediction = (prediction > 0).astype(np.uint8)
        rows.append({
            "image": Path(image_path).stem,
            "iou": iou(prediction, truth),
            "dice": dice(prediction, truth),
            "crack_area_percent": float(prediction.mean() * 100.0),
            "time_s": float(elapsed),
        })

    table = pd.DataFrame(
        rows,
        columns=["image", "iou", "dice", "crack_area_percent", "time_s"],
    )
    scores = table["iou"]
    best = int(scores.idxmax())
    worst = int(scores.idxmin())
    summary: dict[str, object] = {
        "mean": float(scores.mean()),
        "std": float(scores.std(ddof=0)),
        "best": float(scores.max()),
        "worst": float(scores.min()),
        "best_image": str(table.loc[best, "image"]),
        "worst_image": str(table.loc[worst, "image"]),
    }
    return table, summary

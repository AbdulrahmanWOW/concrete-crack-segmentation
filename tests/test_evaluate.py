"""Tests for experiment logging and per-image evaluation."""

import csv

import cv2
import numpy as np

from src.evaluate import evaluate, log_run


def _pair(folder, name, crack_at):
    image = np.full((8, 8), 220, dtype=np.uint8)
    mask = np.zeros((8, 8), dtype=np.uint8)
    image[crack_at] = 20
    mask[crack_at] = 255
    image_path = folder / f"{name}.png"
    mask_path = folder / f"{name}_mask.png"
    cv2.imwrite(str(image_path), image)
    cv2.imwrite(str(mask_path), mask)
    return str(image_path), str(mask_path)


def test_evaluate_returns_two_per_image_rows_and_summary(tmp_path):
    pairs = [
        _pair(tmp_path, "first", (1, 1)),
        _pair(tmp_path, "second", (2, 2)),
    ]
    table, summary = evaluate(
        lambda image: (image < 100).astype(np.uint8),
        pairs,
        scale=1.0,
    )

    assert list(table.columns) == [
        "image", "iou", "dice", "crack_area_percent", "time_s"
    ]
    assert len(table) == 2
    assert np.allclose(table["iou"], [1.0, 1.0])
    assert np.allclose(table["dice"], [1.0, 1.0])
    assert summary["mean"] == 1.0
    assert summary["std"] == 0.0
    assert summary["best_image"] == "first"
    assert summary["worst_image"] == "first"


def test_log_run_appends_one_row_per_metric(tmp_path):
    path = tmp_path / "experiments" / "log.csv"
    run_id = log_run(
        pipeline="baseline",
        stage="segmentation",
        method="threshold",
        params={"threshold": 100},
        seed=42,
        time_s=0.01,
        split="dev",
        metrics={"iou": 0.8, "dice": 0.88},
        author="test",
        log_path=path,
    )

    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))

    assert len(rows) == 2
    assert {row["run_id"] for row in rows} == {run_id}
    assert {row["metric_name"] for row in rows} == {"iou", "dice"}
    assert rows[0]["pipeline"] == "baseline"
    assert rows[0]["seed"] == "42"
    assert rows[0]["split"] == "dev"

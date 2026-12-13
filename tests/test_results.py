"""Checks for src/results.py on small hand-made per-image tables."""

import pandas as pd
import pytest

from src.results import load_per_image, optional_csv, summary_table, wins_against


def _write(folder, name, ious):
    rows = [{"image": f"{index:03d}", "iou": value, "dice": value, "crack_area_percent": 1.0,
             "time_s": 0.01} for index, value in enumerate(ious)]
    pd.DataFrame(rows).to_csv(folder / name, index=False)


def test_load_summary_and_wins(tmp_path) -> None:
    (tmp_path / "pipelines").mkdir()
    _write(tmp_path / "pipelines", "pipeline_a_dev_per_image.csv", [0.2, 0.6, 0.4])
    _write(tmp_path / "pipelines", "trivial_127_dev_per_image.csv", [0.3, 0.5, 0.4])
    _write(tmp_path / "pipelines", "pipeline_a_test_per_image.csv", [0.9])
    tables = load_per_image("dev", tmp_path)
    assert list(tables) == ["trivial_127", "pipeline_a"]  # baselines first
    assert tables["pipeline_a"]["image"].tolist() == ["000", "001", "002"]  # kept as text

    summary = summary_table(tables).set_index("method")
    # pipeline_a: mean (0.2 + 0.6 + 0.4) / 3 = 0.4, population std sqrt(0.08 / 3)
    assert summary.loc["pipeline_a", "mean_iou"] == pytest.approx(0.4)
    assert summary.loc["pipeline_a", "std_iou"] == pytest.approx((0.08 / 3) ** 0.5)
    assert summary.loc["pipeline_a", "worst_image"] == "000"

    wins = wins_against(tables, "trivial_127").set_index("method")
    assert wins.loc["pipeline_a", ["better", "worse", "equal"]].tolist() == [1, 1, 1]
    assert list(load_per_image("test", tmp_path)) == ["pipeline_a"]
    assert load_per_image("dev", tmp_path / "missing") == {}


def test_legacy_dev_baselines_are_converted(tmp_path) -> None:
    pd.DataFrame([
        {"image": "data/raw/images/011.jpg", "method": "trivial_127", "iou": 0.5, "dice": 0.6,
         "predicted_crack_area_fraction": 0.02, "processing_time_seconds": 0.001},
        {"image": "__summary__", "method": "trivial_127", "iou": 0.5, "dice": "",
         "predicted_crack_area_fraction": "", "processing_time_seconds": ""},
    ]).to_csv(tmp_path / "baseline_per_image.csv", index=False)
    table = load_per_image("dev", tmp_path)["trivial_127"]
    assert table["image"].tolist() == ["011"]
    assert table["crack_area_percent"].tolist() == [pytest.approx(2.0)]


def test_optional_csv(tmp_path) -> None:
    assert optional_csv(tmp_path / "nothing_yet.csv") is None
    pd.DataFrame({"a": [1]}).to_csv(tmp_path / "x.csv", index=False)
    assert optional_csv(tmp_path / "x.csv")["a"].tolist() == [1]

"""Tests for the ablation table builder (src/ablations.py)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.ablations import (ABLATIONS, COLUMNS, RESULTS_DIR, Ablation, Setting, build,
                           compare, read_setting)


def _write(path: Path, ious, dice=None, times=None, images=("001", "002", "010")):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "image": list(images),
        "iou": ious,
        "dice": dice if dice is not None else ious,
        "time_s": times if times is not None else [0.1] * len(ious),
    }).to_csv(path, index=False)


def test_compare_hand_worked():
    ref = pd.DataFrame({"iou": [0.5, 0.6, 0.7], "dice": [0, 0, 0], "time_s": [1, 1, 1]},
                       index=["a", "b", "c"])
    other = pd.DataFrame({"iou": [0.6, 0.6, 0.4], "dice": [0.2, 0.4, 0.6],
                          "time_s": [1, 2, 3]}, index=["a", "b", "c"])
    row = compare(other, ref)
    # deltas +0.1, 0, -0.3: mean -0.0667, sample std 0.2082, SE 0.1202
    assert row["images"] == 3
    assert row["mean_iou"] == pytest.approx(1.6 / 3)
    assert row["std_iou"] == pytest.approx(np.std([0.6, 0.6, 0.4]))
    assert row["mean_dice"] == pytest.approx(0.4)
    assert row["time_per_image_s"] == pytest.approx(2.0)
    assert row["delta_iou"] == pytest.approx(-0.2 / 3)
    assert row["se_delta"] == pytest.approx(np.std([0.1, 0, -0.3], ddof=1) / np.sqrt(3))
    assert (row["wins"], row["losses"]) == (1, 1)


def test_compare_rejects_different_images():
    ref = pd.DataFrame({"iou": [0.5], "dice": [0.5], "time_s": [1]}, index=["a"])
    other = pd.DataFrame({"iou": [0.5], "dice": [0.5], "time_s": [1]}, index=["b"])
    with pytest.raises(ValueError, match="different images"):
        compare(other, ref)


def test_read_setting_keeps_zero_padded_ids_and_filters(tmp_path):
    pd.DataFrame({
        "image": ["001", "001", "010", "010"], "noise": ["none", "gaussian"] * 2,
        "iou": [0.1, 0.2, 0.3, 0.4], "dice": [0.1, 0.2, 0.3, 0.4], "time_s": [1] * 4,
    }).to_csv(tmp_path / "all.csv", index=False)
    table = read_setting(Setting("x", "all.csv", (("noise", "none"),)), tmp_path)
    assert list(table.index) == ["001", "010"]
    assert list(table["iou"]) == [0.1, 0.3]
    with pytest.raises(ValueError, match="one row per image"):
        read_setting(Setting("x", "all.csv"), tmp_path)


def test_build_checks_the_reference_against_the_pipeline(tmp_path):
    _write(tmp_path / "pipelines/pipeline_b_dev_per_image.csv", [0.5, 0.6, 0.7])
    _write(tmp_path / "ref.csv", [0.5, 0.6, 0.7])
    _write(tmp_path / "other.csv", [0.6, 0.6, 0.6])
    ablation = Ablation("demo", "Q?", "#0", "pipeline_b", Setting("ref", "ref.csv"),
                        (Setting("other", "other.csv"),))
    table = build([ablation], tmp_path)
    assert list(table.columns) == COLUMNS
    assert list(table["is_reference"]) == [True, False]
    assert table["delta_iou"].tolist() == pytest.approx([0.0, 0.0])
    assert table.loc[1, ["wins", "losses"]].tolist() == [1, 1]

    _write(tmp_path / "ref.csv", [0.5, 0.6, 0.71])
    with pytest.raises(ValueError, match="reference differs from pipeline_b"):
        build([ablation], tmp_path)


def test_committed_ablations_cover_the_spec():
    names = {ablation.name for ablation in ABLATIONS}
    # spec 3.5: at least four ablations; #44 lists these questions
    assert {"enhancement", "smoothing_domain", "threshold_method", "edge_detector",
            "morphology", "morphology_order"} <= names
    if not (RESULTS_DIR / "pipelines/pipeline_b_dev_per_image.csv").is_file():
        pytest.skip("committed results not present")
    table = build()
    assert (table["images"] == 311).all()
    assert table.groupby("ablation")["is_reference"].sum().eq(1).all()

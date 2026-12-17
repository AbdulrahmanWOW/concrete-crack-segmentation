"""Tests for the final configuration (#44): configs/final.yaml and src/final_selection.py."""

import numpy as np
import pandas as pd
import pytest

from src.final_selection import CHANGES, candidates, summarise
from src.pipeline import CONFIG_DIR, Stage, load_config, pipeline_from_config


def test_final_config_is_pipeline_c_with_a_mean_filter():
    final = load_config(CONFIG_DIR / "final.yaml")
    c = load_config(CONFIG_DIR / "pipeline_c.yaml")
    assert final["name"] == "final"
    names = [stage["stage"] for stage in final["stages"]]
    assert names == ["denoise", "enhance", "segment", "refine"]
    assert all(stage.get("why") for stage in final["stages"])
    assert final["stages"][0]["method"] == "arithmetic"
    assert final["stages"][0]["params"] == {"ksize": 3}
    # Everything after the denoise stage is Pipeline C unchanged.
    strip = [{k: v for k, v in s.items() if k != "why"} for s in final["stages"][1:]]
    assert strip == [{k: v for k, v in s.items() if k != "why"} for s in c["stages"][1:]]
    # The final file states its own scale and decision threshold (spec 3.7).
    assert final["defaults"]["data"]["working_scale"] == 0.25
    assert final["defaults"]["decision"]["inspect_if_crack_area_percent_above"] == 0.05


def test_final_pipeline_runs_and_keeps_stages():
    pipeline = pipeline_from_config(CONFIG_DIR / "final.yaml", keep_intermediates=True)
    gray = np.full((40, 50), 200, dtype=np.uint8)
    gray[:, 24:27] = 40
    mask = pipeline(gray)
    assert mask.shape == gray.shape and set(np.unique(mask)) <= {0, 1}
    assert [step.key for step in pipeline.intermediates] == [
        "input", "0_denoise", "1_enhance", "2_segment", "3_refine"]


def test_config_overrides_shared_settings(tmp_path):
    (tmp_path / "default.yaml").write_text(
        "data: {working_scale: 0.25, splits_dir: s}\ndecision: {t: 1}\n", encoding="utf-8")
    (tmp_path / "x.yaml").write_text(
        "name: x\nstages: []\ndata: {working_scale: 0.5}\n", encoding="utf-8")
    config = load_config(tmp_path / "x.yaml")
    assert config["defaults"]["data"] == {"working_scale": 0.5, "splits_dir": "s"}
    assert config["defaults"]["decision"] == {"t": 1}
    (tmp_path / "y.yaml").write_text(
        "name: y\nstages: []\ndata: {wroking_scale: 0.5}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown setting data.wroking_scale"):
        load_config(tmp_path / "y.yaml")


def test_candidates_change_one_stage_each():
    config = load_config(CONFIG_DIR / "pipeline_c.yaml")
    reference = candidates(config)["c_reference"]
    mean = Stage("denoise", "arithmetic", {"ksize": 3})
    for name, stages in candidates(config).items():
        assert len(stages) == len(reference)
        changed = [i for i, (a, b) in enumerate(zip(stages, reference)) if a != b]
        assert len(changed) == len(CHANGES[name])
    assert candidates(config)["mean_3"][0] == mean


def test_summarise_hand_worked():
    per_image = pd.DataFrame({
        "image": ["a", "b", "c"] * 2,
        "pipeline": ["c_reference"] * 3 + ["x"] * 3,
        "iou": [0.5, 0.5, 0.5, 0.6, 0.7, 0.4],
        "dice": [0.6] * 6, "time_s": [1.0] * 3 + [2.0] * 3,
    })
    row = summarise(per_image).set_index("setting").loc["x"]
    # deltas +0.1, +0.2, -0.1: mean 0.0667, sample std 0.1528, SE 0.0882
    assert row["mean_iou"] == pytest.approx(1.7 / 3)
    assert row["delta_iou"] == pytest.approx(0.2 / 3)
    assert row["se_delta"] == pytest.approx(np.std([0.1, 0.2, -0.1], ddof=1) / np.sqrt(3))
    assert (row["wins"], row["losses"]) == (2, 1)
    assert row["worst_delta"] == pytest.approx(-0.1)
    assert row["time_per_image_s"] == pytest.approx(2.0)

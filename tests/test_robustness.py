"""Tests for the noise-robustness study, on small hand-made inputs (no dataset needed)."""

import numpy as np
import pandas as pd
import pytest

from src.pipeline import CONFIG_DIR, Stage, load_config, stages_from_config
from src.robustness import _run_chain, conditions, image_seed, run, summarise


def test_image_seed_is_stable_and_differs_per_image_and_seed():
    assert image_seed(0, "011") == image_seed(0, "011")
    assert image_seed(0, "011") != image_seed(0, "018")
    assert image_seed(0, "011") != image_seed(1, "011")


def test_conditions_are_clean_reference_plus_3_levels_x_3_seeds_per_noise():
    grid = conditions()
    assert grid[0] == ("none", "none", -1)
    assert len(grid) == 1 + 4 * 3 * 3
    assert {seed for _, _, seed in grid[1:]} == {0, 1, 2}


def test_shared_prefix_runs_once_and_c_equals_b_then_refine():
    config_b = load_config(CONFIG_DIR / "pipeline_b.yaml")
    config_c = load_config(CONFIG_DIR / "pipeline_c.yaml")
    stages_b, stages_c = stages_from_config(config_b), stages_from_config(config_c)
    assert stages_c[:len(stages_b)] == stages_b          # C = B + refine
    gray = np.full((48, 48), 180, dtype=np.uint8)
    gray[:, 20:23] = 40
    out = _run_chain(gray, {"b": stages_b, "c": stages_c})
    from src.pipeline import Pipeline
    assert np.array_equal(out["b"][0], Pipeline("b", stages_b)(gray))
    assert np.array_equal(out["c"][0], Pipeline("c", stages_c)(gray))
    assert out["c"][1] >= out["b"][1]                    # C's time includes B's stages


def test_summarise_mean_and_std_over_seeds_by_hand():
    # One pipeline, 2 images. Clean: IoU 0.6 and 0.8 -> 0.7.
    # Gaussian low, seed 0: 0.5, 0.7 -> 0.6; seed 1: 0.3, 0.5 -> 0.4; seed 2: 0.5, 0.5 -> 0.5.
    # Mean of seed means 0.5; population std sqrt(((0.1)^2 + (0.1)^2 + 0) / 3).
    rows = [("none", "none", -1, 0.6), ("none", "none", -1, 0.8),
            ("gaussian", "low", 0, 0.5), ("gaussian", "low", 0, 0.7),
            ("gaussian", "low", 1, 0.3), ("gaussian", "low", 1, 0.5),
            ("gaussian", "low", 2, 0.5), ("gaussian", "low", 2, 0.5)]
    frame = pd.DataFrame([{"image": f"{index % 2}", "pipeline": "p", "noise": noise,
                           "level": level, "seed": seed, "iou": value, "dice": value,
                           "time_s": 0.1} for index, (noise, level, seed, value)
                          in enumerate(rows)])
    runs, summary = summarise(frame)
    assert len(runs) == 4
    row = summary[summary["noise"] == "gaussian"].iloc[0]
    assert row["mean_iou"] == pytest.approx(0.5)
    assert row["std_iou_seeds"] == pytest.approx((0.02 / 3) ** 0.5)
    assert row["drop_vs_clean"] == pytest.approx(0.2)
    assert row["parameter"] == 5.0


def test_test_split_needs_final():
    with pytest.raises(ValueError, match="final evaluation"):
        run([CONFIG_DIR / "pipeline_b.yaml"], split="test")
    with pytest.raises(ValueError):
        run([CONFIG_DIR / "pipeline_b.yaml"], split="train")


def test_stage_dataclass_is_hashable_key_material():
    # Stages are compared by value, which the prefix cache relies on.
    assert Stage("segment", "global", {"threshold": 127}) == Stage(
        "segment", "global", {"threshold": 127})

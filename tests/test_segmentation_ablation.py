"""Tests for the in-pipeline segmentation ablation runner (#48)."""
from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from src.pipeline import Pipeline, load_config, stages_from_config
from src.segmentation_ablation import candidates, run


def test_only_segment_stage_changes_and_config_is_not_mutated():
    """Every variant keeps Pipeline B's denoise + enhance prefix intact."""
    config = load_config("configs/pipeline_b.yaml")
    original = deepcopy(config)
    reference = stages_from_config(config)
    grid = candidates(config)
    assert config == original
    names = [name for _, name, _ in grid]
    assert len(names) == len(set(names)) == 14
    for study, name, stages in grid:
        assert study in {"threshold_method", "sobel_vs_log"}
        assert stages[:2] == reference[:2]
        if name.endswith("_closed"):
            assert len(stages) == 4
            assert stages[2].name == "segment"
            assert stages[3].name == "refine"
        else:
            assert len(stages) == 3
            assert stages[2].name == "segment"


def test_reference_candidate_matches_pipeline_b():
    """adaptive_mean_151_30 reproduces Pipeline B bit-for-bit."""
    config = load_config("configs/pipeline_b.yaml")
    gray = np.random.default_rng(48).integers(0, 256, (65, 73), dtype=np.uint8)
    expected = Pipeline("pipeline_b", stages_from_config(config))(gray)
    by_name = {name: stages for _, name, stages in candidates(config)}
    actual = Pipeline("adaptive_mean_151_30", by_name["adaptive_mean_151_30"])(gray)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("index", range(14))
def test_candidates_preserve_shape_binary_range_and_input(index):
    """Every candidate outputs a 0/1 uint8 mask without mutating its input."""
    gray = np.full((45, 55), 210, dtype=np.uint8)
    gray[:, 26:29] = 30
    original = gray.copy()
    _, name, stages = candidates(load_config("configs/pipeline_b.yaml"))[index]
    mask = Pipeline(name, stages)(gray)
    assert mask.shape == gray.shape
    assert mask.dtype == np.uint8
    assert set(np.unique(mask)) <= {0, 1}
    np.testing.assert_array_equal(gray, original)


def test_invalid_config_and_test_split_are_rejected(tmp_path: Path):
    """Configs without one segment stage and any test split manifest are refused."""
    with pytest.raises(ValueError, match="exactly one"):
        candidates({"stages": []})
    bad_manifest = tmp_path / "test.txt"
    bad_manifest.write_text("a.jpg\tb.jpg\n", encoding="utf-8")
    with pytest.raises(ValueError, match="dev-only"):
        run("configs/pipeline_b.yaml", tmp_path / "out", manifest=bad_manifest)


def test_run_writes_summary_per_image_and_logs(tmp_path: Path):
    """End-to-end check on a tiny synthetic dev manifest."""
    img_dir = tmp_path / "images"
    msk_dir = tmp_path / "masks"
    img_dir.mkdir()
    msk_dir.mkdir()
    for idx in (1, 2):
        img = np.full((160, 200, 3), 205, dtype=np.uint8)
        img[:, 96:104] = 35
        msk = np.zeros((160, 200), dtype=np.uint8)
        msk[:, 96:104] = 255
        cv2.imwrite(str(img_dir / f"00{idx}.jpg"), img)
        cv2.imwrite(str(msk_dir / f"00{idx}.jpg"), msk)

    manifest = tmp_path / "dev.txt"
    manifest.write_text(
        f"{(img_dir / '001.jpg').as_posix()}\t{(msk_dir / '001.jpg').as_posix()}\n"
        f"{(img_dir / '002.jpg').as_posix()}\t{(msk_dir / '002.jpg').as_posix()}\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "results"
    log_file = tmp_path / "log.csv"
    summary = run(
        "configs/pipeline_b.yaml",
        out_dir,
        author="nouramma",
        manifest=manifest,
        log_path=log_file,
    )
    assert len(summary) == 14
    assert (out_dir / "summary.csv").is_file()
    assert (out_dir / "adaptive_mean_151_30_per_image.csv").is_file()
    logged = pd.read_csv(log_file)
    assert set(logged["author"]) == {"nouramma"}
    assert set(logged["split"]) == {"dev"}
    assert logged["run_id"].nunique() == 14

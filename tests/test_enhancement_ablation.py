"""Tests for the dev-only Pipeline-B enhancement ablation (#46)."""
from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from src.enhancement_ablation import _display_vmax, _enhancement_pair, candidates, run
from src.pipeline import Pipeline, load_config, stages_from_config


def test_candidates_change_only_the_enhancement_stage():
    config = load_config("configs/pipeline_b.yaml")
    original = deepcopy(config)
    reference = stages_from_config(config)
    variants = dict(candidates(config))

    assert config == original
    assert list(variants) == [
        "none", "gaussian_3_sigma_0_8", "histogram_equalization",
        "contrast_stretch", "gamma_0_7",
    ]
    assert variants["none"] == [reference[0], reference[2]]
    assert variants["gaussian_3_sigma_0_8"] == reference
    for name in ("histogram_equalization", "contrast_stretch", "gamma_0_7"):
        assert variants[name][0] == reference[0]
        assert variants[name][2] == reference[2]

    image = np.random.default_rng(46).integers(0, 256, (67, 91), dtype=np.uint8)
    expected = Pipeline("pipeline_b", reference)(image)
    actual = Pipeline("reference", variants["gaussian_3_sigma_0_8"])(image)
    np.testing.assert_array_equal(actual, expected)


def test_ablation_rejects_test_manifest(tmp_path: Path):
    manifest = tmp_path / "test.txt"
    manifest.write_text("a.jpg\tb.png\n", encoding="utf-8")
    with pytest.raises(ValueError, match="dev-only"):
        run(manifest=manifest, output=tmp_path)


def test_stage_figure_helpers_keep_binary_masks_visible_and_isolate_enhancement():
    pipeline = Pipeline("b", stages_from_config(load_config("configs/pipeline_b.yaml")),
                        keep_intermediates=True)
    image = np.full((48, 48), 200, dtype=np.uint8)
    image[20:28, 20:28] = 30
    pipeline(image)

    before, after = _enhancement_pair(pipeline)

    np.testing.assert_array_equal(before, pipeline.intermediates[1].image)
    np.testing.assert_array_equal(after, pipeline.intermediates[2].image)
    assert _display_vmax(pipeline.intermediates[-1].image) == 1
    assert _display_vmax(before) == 255


def test_synthetic_run_writes_per_image_summary_and_dev_logs(tmp_path: Path):
    images, masks = tmp_path / "images", tmp_path / "masks"
    images.mkdir()
    masks.mkdir()
    for index in range(2):
        image = np.full((180, 210, 3), 200, dtype=np.uint8)
        image[:, 101:107] = 35
        mask = np.zeros((180, 210), dtype=np.uint8)
        mask[:, 101:107] = 255
        cv2.imwrite(str(images / f"{index:03d}.jpg"), image)
        cv2.imwrite(str(masks / f"{index:03d}.png"), mask)
    manifest = tmp_path / "dev.txt"
    manifest.write_text("\n".join(
        f"{(images / f'{index:03d}.jpg').as_posix()}\t"
        f"{(masks / f'{index:03d}.png').as_posix()}" for index in range(2)
    ) + "\n", encoding="utf-8")
    output, log = tmp_path / "results", tmp_path / "log.csv"

    summary = run(output=output, manifest=manifest, log_path=log, author="Fares-Abdullatif")

    assert len(summary) == 5
    assert (output / "summary.csv").is_file()
    assert all((output / f"{setting}_per_image.csv").is_file()
               for setting in summary["setting"])
    logged = pd.read_csv(log)
    assert set(logged["author"]) == {"Fares-Abdullatif"}
    assert set(logged["split"]) == {"dev"}
    assert logged["run_id"].nunique() == 5

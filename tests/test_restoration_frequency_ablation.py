"""Tests for Pipeline B frequency smoothing and noisy-input denoise ablations (#47)."""
from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from src.frequency import spatial_sigma_to_cutoff
from src.pipeline import Pipeline, load_config, stages_from_config
from src.restoration_frequency_ablation import (
    _run_stage,
    denoise_candidates,
    gaussian_frequency_candidates,
    ringing_candidates,
    run_denoise_noise_ablation,
    run_spatial_vs_frequency,
    save_denoise_comparison_figure,
    save_spectrum_and_ringing_figure,
)


def _run_stage_list(gray: np.ndarray, stages) -> np.ndarray:
    current = gray
    for stage in stages:
        current = _run_stage(current, stage)
    return current


def test_frequency_candidates_keep_denoise_and_segment_fixed():
    config = load_config("configs/pipeline_b.yaml")
    original = deepcopy(config)
    reference = stages_from_config(config)
    d0_match, gauss = gaussian_frequency_candidates(config)
    assert config == original
    assert d0_match == pytest.approx(spatial_sigma_to_cutoff(0.8))
    assert len(gauss) == 4
    assert gauss[0]["setting"] == "spatial_gaussian_3x3"
    cutoffs = [c["cutoff_cycles_per_px"] for c in gauss[1:]]
    assert cutoffs == pytest.approx([0.5 * d0_match, d0_match, 2.0 * d0_match])
    for candidate in gauss:
        stages = candidate["stages"]
        assert len(stages) == 3
        assert stages[0] == reference[0]
        assert stages[2] == reference[2]

    ring = ringing_candidates(config, d0_match)
    assert [c["setting"] for c in ring] == [
        "freq_ideal_best_d0", "freq_butterworth_best_d0"
    ]
    for candidate in ring:
        stages = candidate["stages"]
        assert stages[0] == reference[0]
        assert stages[2] == reference[2]


def test_denoise_candidates_and_reference_match_pipeline_b():
    config = load_config("configs/pipeline_b.yaml")
    reference = stages_from_config(config)
    variants = denoise_candidates(config)
    assert [name for name, _ in variants] == [
        "none", "mean_3", "median_3", "alpha_trimmed_3"
    ]
    by_name = dict(variants)
    assert by_name["none"] == reference[1:]
    for name in ("mean_3", "median_3", "alpha_trimmed_3"):
        assert by_name[name][1:] == reference[1:]

    gray = np.random.default_rng(47).integers(0, 256, (65, 73), dtype=np.uint8)
    expected = Pipeline("pipeline_b", reference)(gray)
    _, gauss = gaussian_frequency_candidates(config)
    np.testing.assert_array_equal(_run_stage_list(gray, gauss[0]["stages"]), expected)
    np.testing.assert_array_equal(_run_stage_list(gray, by_name["median_3"]), expected)


def test_invalid_config_and_test_split_are_rejected(tmp_path: Path):
    with pytest.raises(ValueError, match="exactly one"):
        gaussian_frequency_candidates({"stages": []})
    with pytest.raises(ValueError, match="exactly one"):
        denoise_candidates({"stages": []})
    bad_manifest = tmp_path / "test.txt"
    bad_manifest.write_text("a.jpg\tb.jpg\n", encoding="utf-8")
    with pytest.raises(ValueError, match="dev-only"):
        run_spatial_vs_frequency("configs/pipeline_b.yaml", tmp_path, manifest=bad_manifest)
    with pytest.raises(ValueError, match="dev-only"):
        run_denoise_noise_ablation("configs/pipeline_b.yaml", tmp_path, manifest=bad_manifest)


def test_end_to_end_synthetic_runs_write_csvs_logs_and_figures(tmp_path: Path):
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

    freq_df = run_spatial_vs_frequency(
        "configs/pipeline_b.yaml",
        out_dir,
        author="fatemahfathy",
        manifest=manifest,
        log_path=log_file,
    )
    assert len(freq_df) == 6
    assert freq_df["is_best_d0"].sum() == 1
    assert (out_dir / "spatial_vs_frequency_summary.csv").is_file()
    assert (out_dir / "spatial_vs_freq_spatial_gaussian_3x3_per_image.csv").is_file()

    den_df = run_denoise_noise_ablation(
        "configs/pipeline_b.yaml",
        out_dir,
        author="fatemahfathy",
        manifest=manifest,
        log_path=log_file,
    )
    # (1 clean + 2 noises * 3 levels) * 4 denoise choices = 28 runs
    assert len(den_df) == 28
    assert (out_dir / "denoise_noise_summary.csv").is_file()
    assert (out_dir / "denoise_noise_per_image.csv").is_file()

    logged = pd.read_csv(log_file)
    assert set(logged["author"]) == {"fatemahfathy"}
    assert set(logged["split"]) == {"dev"}
    assert logged["run_id"].nunique() == 6 + 28

    best_cutoff = float(freq_df[freq_df["is_best_d0"]]["cutoff_cycles_per_px"].iloc[0])
    fig1 = save_spectrum_and_ringing_figure(
        "configs/pipeline_b.yaml",
        best_cutoff=best_cutoff,
        output_path=tmp_path / "spec.png",
        manifest=manifest,
        image_stem="001",
    )
    fig2 = save_denoise_comparison_figure(den_df, output_path=tmp_path / "den.png")
    assert fig1.is_file() and fig1.stat().st_size > 1000
    assert fig2.is_file() and fig2.stat().st_size > 1000

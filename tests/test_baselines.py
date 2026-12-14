"""Checks for the baseline evaluation and the dev-set resolution/gray-level study."""

import cv2
import numpy as np
import pytest

from src.baselines import dev_resolution_gray_level_study, evaluate_baselines


def _write_pair(folder, name, image_shape, mask_shape):
    """Write a dark diagonal-crack image and its mask as lossless PNG files."""
    image = np.full(image_shape, 200, dtype=np.uint8)
    mask = np.zeros(mask_shape, dtype=np.uint8)
    for index in range(min(mask_shape)):
        mask[index, index] = 255
    for index in range(min(image_shape)):
        image[index, index] = 30
    image_path = folder / f"{name}_image.png"
    mask_path = folder / f"{name}_mask.png"
    cv2.imwrite(str(image_path), image)
    cv2.imwrite(str(mask_path), mask)
    return str(image_path), str(mask_path)


def test_evaluate_baselines_rejects_mask_with_a_different_shape(tmp_path) -> None:
    # The mask is the image rotated by 90 degrees (32 x 48 instead of 48 x 32). The old
    # code resized it to fit; now the pair must be reported instead.
    pair = _write_pair(tmp_path, "rotated", (48, 32), (32, 48))
    with pytest.raises(ValueError, match="shapes differ"):
        evaluate_baselines([pair], tmp_path / "out.csv")


def test_evaluate_baselines_scores_a_matching_pair(tmp_path) -> None:
    pair = _write_pair(tmp_path, "ok", (48, 48), (48, 48))
    rows = evaluate_baselines([pair], tmp_path / "out.csv")
    trivial = [row for row in rows if row["method"] == "trivial_127"][0]
    # Only the dark diagonal is below 127, and it is exactly the mask: IoU 1.
    assert trivial["iou"] == 1.0
    assert (tmp_path / "out.csv").is_file()


def test_dev_study_summaries(tmp_path) -> None:
    pairs = [_write_pair(tmp_path, f"p{index}", (64, 64), (64, 64)) for index in range(2)]
    per_image, summary = dev_resolution_gray_level_study(
        pairs, factors=(1, 2), gray_levels=(256, 4)
    )
    assert len(per_image) == 2 * (2 + 2)
    by_setting = {(row["study"], row["setting"]): row for row in summary}
    full = by_setting[("resolution_dev", "1/1")]
    # At full scale nothing is lost: the mask survives exactly and the dark diagonal
    # is found exactly.
    assert full["mean_mask_iou"] == 1.0
    assert full["mean_iou"] == 1.0
    assert full["n_images"] == 2
    # A one-pixel diagonal does not survive shrinking by 2 with nearest sampling intact.
    assert by_setting[("resolution_dev", "1/2")]["mean_mask_iou"] < 1.0
    assert by_setting[("gray_levels_dev", 256)]["mean_psnr_db"] == float("inf")
    assert [name for name, _ in full["log_metrics"]] == ["mean_iou", "mean_mask_iou"]


def test_evaluate_split_refuses_test_without_final() -> None:
    from src.baselines import evaluate_split
    with pytest.raises(ValueError, match="final evaluation"):
        evaluate_split("test")


def test_cli_refuses_test_without_final(monkeypatch, capsys) -> None:
    import sys

    from src import baselines
    monkeypatch.setattr(sys, "argv", ["baselines", "--evaluate", "test"])
    with pytest.raises(SystemExit) as stop:
        baselines.main()
    assert stop.value.code == 2
    assert "add --final" in capsys.readouterr().err


def test_evaluate_split_writes_pipeline_format(tmp_path, monkeypatch) -> None:
    from pathlib import Path

    import yaml

    from src.baselines import evaluate_split
    pairs = [_write_pair(tmp_path, f"p{index}", (48, 48), (48, 48)) for index in range(2)]
    manifest = tmp_path / "dev.txt"
    manifest.write_text("".join(f"{image}\t{mask}\n" for image, mask in pairs))
    config = yaml.safe_load(Path("configs/default.yaml").read_text(encoding="utf-8"))
    config["data"]["working_scale"] = 1.0
    config["experiments"]["results_dir"] = str(tmp_path / "results")
    config["experiments"]["log_file"] = str(tmp_path / "log.csv")
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config))
    results = evaluate_split("dev", config_path=config_path, manifest=manifest)
    table = results["trivial_127"]["table"]
    assert list(table.columns) == ["image", "iou", "dice", "crack_area_percent",
                                   "time_s", "decision"]
    assert results["trivial_127"]["mean_iou"] == 1.0
    assert (tmp_path / "results" / "pipelines" / "otsu_open_3x3_dev_per_image.csv").is_file()
    assert (tmp_path / "log.csv").is_file()

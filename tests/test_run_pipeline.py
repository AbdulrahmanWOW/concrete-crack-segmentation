"""Tests for src/run_pipeline.py and the demo handler in app/app.py (#52)."""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from src.data import load_image
from src.pipeline import pipeline_from_config
from src.run_pipeline import (FINAL_CONFIG, benchmark, load_rgb, log_benchmark, main,
                              overlay, run_pipeline, working_scale)


def _photo(path: Path, size: tuple[int, int] = (400, 300)) -> Path:
    """A light gray photo (BGR JPEG) with one dark vertical crack in the middle."""
    width, height = size
    image = np.full((height, width, 3), 190, dtype=np.uint8)
    image[:, width // 2 - 2:width // 2 + 2] = 40
    cv2.imwrite(str(path), image)
    return path


def test_working_scale_keeps_the_config_scale_for_dataset_size_photos():
    assert working_scale((3024, 4032), 0.25) == 0.25
    assert working_scale((3264, 2448), 0.25) == 0.25
    assert working_scale((2061, 2748), 0.25) == pytest.approx(1008 / 2748)
    assert working_scale((300, 400), 0.25) == 1.0  # never enlarged
    with pytest.raises(ValueError):
        working_scale((0, 0), 0.25)


def test_run_pipeline_matches_the_configured_pipeline(tmp_path):
    path = _photo(tmp_path / "crack.jpg")
    result = run_pipeline(path)

    gray = load_image(path)  # 400 px long side: no resize
    expected = pipeline_from_config(FINAL_CONFIG)(gray)
    assert result.scale == 1.0
    assert np.array_equal(result.gray, gray)
    assert np.array_equal(result.mask, expected)
    assert set(np.unique(result.mask)) <= {0, 1}
    assert [step.key for step in result.stages] == [
        "input", "0_denoise", "1_enhance", "2_segment", "3_refine"]
    assert result.crack_count >= 1
    assert result.decision == "inspect"
    assert result.crack_area_percent == pytest.approx(result.mask.mean() * 100)
    assert set(result.seconds) == {"load", "0_denoise", "1_enhance", "2_segment",
                                   "3_refine", "measure", "total"}
    parts = sum(v for k, v in result.seconds.items() if k != "total")
    assert result.seconds["total"] == pytest.approx(parts)


def test_explicit_scale_resizes_like_load_image(tmp_path):
    path = _photo(tmp_path / "crack.jpg", size=(401, 301))
    result = run_pipeline(path, scale=0.5)
    assert np.array_equal(result.gray, load_image(path, scale=0.5))


def test_overlay_marks_cracks_and_keeps_the_rest(tmp_path):
    path = _photo(tmp_path / "crack.jpg")
    rgb = load_rgb(path, (300, 400))
    assert rgb.shape == (300, 400, 3)
    mask = np.zeros((300, 400), dtype=np.uint8)
    mask[10:20, 10:20] = 1
    picture = overlay(rgb, mask, [(10, 10, 10, 10)])
    assert picture[15, 15, 0] > picture[15, 15, 1]  # red where the crack is
    assert np.array_equal(picture[200:, 200:], rgb[200:, 200:])
    with pytest.raises(ValueError):
        overlay(rgb, mask[:10])


def test_summary_is_json_ready(tmp_path):
    summary = run_pipeline(_photo(tmp_path / "crack.jpg")).summary()
    assert summary["working_size"] == [400, 300]
    assert summary["decision"] == "inspect"
    assert all(isinstance(box, list) for box in summary["bounding_boxes"])


def test_cli_writes_mask_and_overlay(tmp_path, monkeypatch, capsys):
    path = _photo(tmp_path / "crack.jpg")
    monkeypatch.setattr("sys.argv", ["run_pipeline", str(path), "--mask",
                                     str(tmp_path / "m.png"), "--overlay",
                                     str(tmp_path / "o.png")])
    main()
    assert '"decision": "inspect"' in capsys.readouterr().out
    assert set(np.unique(cv2.imread(str(tmp_path / "m.png"), 0))) <= {0, 255}
    assert cv2.imread(str(tmp_path / "o.png")).shape == (300, 400, 3)


def test_benchmark_is_dev_only_and_writes_the_timing(tmp_path):
    with pytest.raises(ValueError, match="development split"):
        benchmark("test")
    manifest = tmp_path / "dev.txt"
    photo = _photo(tmp_path / "crack.jpg")
    manifest.write_text(f"{photo.as_posix()}\t{photo.as_posix()}\n", encoding="utf-8")
    log = tmp_path / "log.csv"
    table = benchmark(output=tmp_path / "timing.csv", manifest=manifest, log=False)
    assert list(table["image"]) == ["crack"]
    assert (tmp_path / "timing.csv").is_file()
    assert not log.exists()
    log_benchmark(table, log_path=log, author="tester")
    logged = pd.read_csv(log)
    assert set(logged["split"]) == {"dev"}
    assert "time_total_s" in set(logged["metric_name"])


def test_demo_handler_returns_every_output(tmp_path):
    app = pytest.importorskip("app.app")
    picture, gallery, text, timing = app.analyse(str(_photo(tmp_path / "crack.jpg")))
    assert picture.shape == (300, 400, 3)
    assert len(gallery) == 5
    assert gallery[-1][0].max() == 255  # refined mask shown as 0/255
    assert "Inspect" in text
    assert isinstance(timing, pd.DataFrame) and "total" in set(timing["step"])


def test_demo_examples_exist_and_run():
    app = pytest.importorskip("app.app")
    for name in app.EXAMPLE_FILES:
        path = app.EXAMPLES / name
        assert path.is_file(), name
    picture, gallery, text, _ = app.analyse(str(app.EXAMPLES / "test_328_failure.jpg"))
    assert picture.shape == (612, 816, 3)
    assert "No action" in text

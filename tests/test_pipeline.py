"""Tests for the configurable pipelines, with stand-in stages and the real configs."""

import numpy as np
import pytest

from src.pipeline import (
    CONFIG_DIR,
    Pipeline,
    Stage,
    _diagram_param,
    load_config,
    pipeline_a,
    pipeline_b,
    pipeline_c,
    pipeline_from_config,
    save_block_diagram,
    stages_from_config,
)
from src.pipeline_study import candidates


def _invert(gray, method, **params):
    return (255 - gray).astype(np.uint8)


def _threshold(gray, method, threshold=127):
    return (gray <= threshold).astype(np.uint8)


def _drop_isolated(mask, **params):
    # Stand-in refine without a method: keep only pixels with a crack neighbour.
    padded = np.pad(mask, 1)
    neighbours = sum(np.roll(np.roll(padded, dy, 0), dx, 1)
                     for dy in (-1, 0, 1) for dx in (-1, 0, 1)) - padded
    return (mask & (neighbours[1:-1, 1:-1] > 0)).astype(np.uint8)


FAKES = {"enhance": _invert, "denoise": _invert, "segment": _threshold,
         "refine": _drop_isolated}
IMAGE = np.array([[10, 200, 200], [10, 200, 30], [200, 200, 200]], dtype=np.uint8)


def test_stand_in_chain_passes_each_output_to_the_next_stage():
    # invert -> [[245, 55, 55], [245, 55, 225], [55, 55, 55]]
    # threshold 127 marks the 55s -> [[0, 1, 1], [0, 1, 0], [1, 1, 1]]
    # refine drops nothing here: every 1 has a 1 next to it.
    chain = Pipeline("demo", [
        Stage("enhance", "negative"),
        Stage("segment", "global", {"threshold": 127}),
        Stage("refine", None, {"ops": ["close"]}),
    ], functions=FAKES)
    mask = chain(IMAGE)
    assert mask.dtype == np.uint8
    assert np.array_equal(mask, [[0, 1, 1], [0, 1, 0], [1, 1, 1]])
    chain(IMAGE)
    assert set(chain.stage_seconds()) == {"0_enhance", "1_segment", "2_refine"}
    assert all(len(values) == 2 for values in chain.timings.values())


def test_intermediates_hold_the_image_after_every_stage():
    # Same hand-worked chain as above: input -> invert -> threshold -> refine.
    stages = [Stage("enhance", "negative"), Stage("segment", "global", {"threshold": 127}),
              Stage("refine", None, {"ops": ["close"]})]
    chain = Pipeline("demo", stages, functions=FAKES, keep_intermediates=True)
    mask = chain(IMAGE)
    steps = chain.intermediates
    assert [step.key for step in steps] == ["input", "0_enhance", "1_segment", "2_refine"]
    assert [step.label for step in steps[1:]] == [stage.label for stage in stages]
    assert np.array_equal(steps[0].image, IMAGE)
    assert np.array_equal(steps[1].image, [[245, 55, 55], [245, 55, 225], [55, 55, 55]])
    assert np.array_equal(steps[2].image, [[0, 1, 1], [0, 1, 0], [1, 1, 1]])
    assert steps[-1].image is mask
    assert steps[0].seconds == 0 and all(step.seconds >= 0 for step in steps)
    # A second call replaces the list instead of growing it.
    chain(IMAGE)
    assert len(chain.intermediates) == 4


def test_intermediates_are_off_by_default():
    chain = Pipeline("demo", [Stage("segment", "global")], functions=FAKES)
    chain(IMAGE)
    assert chain.intermediates == []


def test_real_pipeline_c_keeps_every_stage():
    pipeline = pipeline_from_config(CONFIG_DIR / "pipeline_c.yaml", keep_intermediates=True)
    gray = np.full((64, 64), 180, dtype=np.uint8)
    gray[:, 30:33] = 40
    mask = pipeline(gray)
    steps = pipeline.intermediates
    assert [step.key for step in steps] == [
        "input", "0_denoise", "1_enhance", "2_segment", "3_refine"]
    assert all(step.image.shape == gray.shape and step.image.dtype == np.uint8
               for step in steps)
    assert steps[2].image.max() > 1 and steps[3].image.max() == 1   # gray, then mask
    assert np.array_equal(steps[-1].image, mask)


@pytest.mark.parametrize("names", [
    ["enhance"],                                   # no segment
    ["segment", "segment"],                        # two segments
    ["segment", "enhance"],                        # gray stage after segment
    ["refine", "segment"],                         # mask stage before segment
    ["blur", "segment"],                           # unknown stage
])
def test_stage_order_is_checked(names):
    with pytest.raises(ValueError):
        Pipeline("bad", [Stage(name, "x") for name in names], functions=FAKES)


def test_wrong_stage_outputs_are_caught():
    as_float = {**FAKES, "enhance": lambda gray, method: gray.astype(np.float64)}
    with pytest.raises(TypeError, match="uint8"):
        Pipeline("p", [Stage("enhance", "x"), Stage("segment", "g")], as_float)(IMAGE)
    as_255 = {**FAKES, "segment": lambda gray, method: (gray > 0).astype(np.uint8) * 255}
    with pytest.raises(ValueError, match="0/1"):
        Pipeline("p", [Stage("segment", "g")], as_255)(IMAGE)
    cropped = {**FAKES, "denoise": lambda gray, method: gray[1:, 1:]}
    with pytest.raises(TypeError, match="shape"):
        Pipeline("p", [Stage("denoise", "x"), Stage("segment", "g")], cropped)(IMAGE)
    with pytest.raises(ValueError, match="2-D"):
        Pipeline("p", [Stage("segment", "g")], FAKES)(np.zeros((3, 3, 3), np.uint8))


@pytest.mark.parametrize("letter", ["a", "b", "c"])
def test_configs_are_valid_and_every_stage_is_justified(letter):
    config = load_config(CONFIG_DIR / f"pipeline_{letter}.yaml")
    assert config["name"] == f"pipeline_{letter}"
    assert config["defaults"]["data"]["working_scale"] == 0.25
    stages = stages_from_config(config)
    Pipeline(config["name"], stages, functions=FAKES)   # order check only
    assert all(entry.get("why") for entry in config["stages"])


def test_unknown_config_keys_are_rejected():
    with pytest.raises(ValueError, match="Unknown keys"):
        stages_from_config({"stages": [{"stage": "segment", "metod": "global"}]})


def test_real_pipelines_return_binary_masks_of_the_same_shape():
    rng = np.random.default_rng(24)
    gray = rng.integers(150, 230, size=(80, 120)).astype(np.uint8)
    # A dark horizontal crack 3 px wide, like the 2-5 px cracks at 1/4 scale. (A 1 px line
    # would vanish in Pipeline B: a 3x3 median of 3 dark and 6 bright pixels is bright.)
    gray[39:42, 10:110] = 30
    for run in (pipeline_a, pipeline_b, pipeline_c):
        mask = run(gray)
        assert mask.shape == gray.shape and mask.dtype == np.uint8
        assert set(np.unique(mask)) <= {0, 1}
        assert mask[40, 20:100].mean() > 0.9       # the crack is found
        assert mask.mean() < 0.2                   # the background mostly is not


def test_pipeline_c_removes_isolated_specks_that_b_keeps():
    # A 4x4 = 16 px speck survives the 3x3 median of B but is below C's 32 px limit.
    gray = np.full((80, 120), 200, dtype=np.uint8)
    gray[39:42, 10:110] = 30
    gray[10:14, 10:14] = 30
    assert pipeline_b(gray)[10:14, 10:14].any()
    assert not pipeline_c(gray)[10:14, 10:14].any()
    assert pipeline_c(gray)[40, 20:100].all()


def test_block_diagram_needs_only_the_configured_stages(tmp_path):
    config = load_config(CONFIG_DIR / "pipeline_c.yaml")
    path = save_block_diagram(config["name"], stages_from_config(config),
                              tmp_path / "c.png", scale=0.25)
    assert path.is_file() and path.stat().st_size > 1000


def test_block_diagram_puts_each_refine_op_on_its_own_line():
    ops = ["closing", {"op": "remove_small_objects", "min_size": 32}]
    assert _diagram_param("ops", ops) == "closing\nremove_small_objects\n  min_size=32"
    assert _diagram_param("se_size", 5) == "se_size=5"


def test_study_grid_brackets_the_chosen_settings():
    labels = [" -> ".join(stage.label for stage in stages) for _, stages in candidates()]
    for chosen in (load_config(CONFIG_DIR / f"pipeline_{x}.yaml") for x in "ab"):
        label = " -> ".join(stage.label for stage in stages_from_config(chosen))
        assert label in labels


def _synthetic_split(tmp_path):
    """Two 80x100 images with a dark vertical bar (and its mask), plus configs."""
    import cv2
    import yaml

    rows = []
    for name, columns in (("001", [slice(40, 44)]), ("002", [slice(20, 24), slice(70, 74)])):
        image = np.full((80, 100, 3), 200, dtype=np.uint8)
        mask = np.zeros((80, 100), dtype=np.uint8)
        for cols in columns:
            image[:, cols] = 40
            mask[:, cols] = 255
        cv2.imwrite(str(tmp_path / f"{name}.png"), image)
        cv2.imwrite(str(tmp_path / f"{name}_mask.png"), mask)
        rows.append(f"{(tmp_path / f'{name}.png').as_posix()}\t"
                    f"{(tmp_path / f'{name}_mask.png').as_posix()}")
    (tmp_path / "splits").mkdir()
    (tmp_path / "splits" / "dev.txt").write_text("\n".join(rows) + "\n", encoding="utf-8")
    shared = yaml.safe_load((CONFIG_DIR / "default.yaml").read_text(encoding="utf-8"))
    shared["data"]["splits_dir"] = (tmp_path / "splits").as_posix()
    shared["data"]["working_scale"] = 1.0
    shared["experiments"] = {"log_file": (tmp_path / "log.csv").as_posix(),
                             "figures_dir": (tmp_path / "figures").as_posix(),
                             "results_dir": (tmp_path / "results").as_posix()}
    configs = tmp_path / "configs"
    configs.mkdir()
    (configs / "default.yaml").write_text(yaml.safe_dump(shared), encoding="utf-8")
    final = yaml.safe_load((CONFIG_DIR / "final.yaml").read_text(encoding="utf-8"))
    final["data"] = {"working_scale": 1.0}
    (configs / "final.yaml").write_text(yaml.safe_dump(final), encoding="utf-8")
    return configs / "final.yaml"


def test_run_writes_the_measured_per_image_table_and_summary(tmp_path):
    import json

    import pandas as pd

    from src.pipeline import run

    config = _synthetic_split(tmp_path)
    result = run(config, "dev", author="tester")
    table = pd.read_csv(tmp_path / "results/pipelines/final_dev_per_image.csv",
                        dtype={"image": str})
    stage_columns = ["time_0_denoise_s", "time_1_enhance_s", "time_2_segment_s",
                     "time_3_refine_s"]
    assert list(table.columns) == [
        "image", "iou", "dice", "crack_count", "crack_area_percent", "bounding_boxes",
        "decision", "time_s", *stage_columns, "time_measure_s"]
    assert table["image"].tolist() == ["001", "002"]
    assert table["crack_count"].tolist() == [1, 2]
    boxes = [json.loads(value) for value in table["bounding_boxes"]]
    assert [len(b) for b in boxes] == [1, 2]
    x, y, width, height = boxes[0][0]
    assert (y, height) == (0, 80) and x <= 40 and x + width >= 44
    assert (table["decision"] == "inspect").all()
    assert table["iou"].min() > 0.5
    assert np.allclose(table["time_s"], table[stage_columns].sum(axis=1))
    summary = pd.read_csv(tmp_path / "results/pipelines/final_dev_summary.csv")
    assert summary.loc[0, "images"] == 2
    assert summary.loc[0, "mean_iou"] == pytest.approx(table["iou"].mean())
    assert summary.loc[0, "mean_crack_count"] == pytest.approx(1.5)
    assert result["mean_iou"] == pytest.approx(table["iou"].mean())
    logged = pd.read_csv(tmp_path / "log.csv")
    assert set(logged["author"]) == {"tester"} and set(logged["split"]) == {"dev"}


def test_run_refuses_the_test_split_without_final(tmp_path):
    from src.pipeline import run

    with pytest.raises(ValueError, match="used once"):
        run(_synthetic_split(tmp_path), "test")
    assert not (tmp_path / "results").exists()

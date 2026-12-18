"""Pipelines A, B and C, built from the stage entry points and driven by ``configs/``.

Owner: Tech Lead (integration).

A pipeline is an ordered list of stages read from ``configs/pipeline_<x>.yaml``. Each stage
calls one entry point:

==========  ======================================  ==================================
Stage       Entry point                             Input -> output
==========  ======================================  ==================================
enhance     ``src.enhancement.enhance``             gray uint8 [0, 255] -> same
denoise     ``src.restoration.denoise``             gray uint8 [0, 255] -> same
segment     ``src.segmentation.segment``            gray uint8 [0, 255] -> mask uint8 {0, 1}
refine      ``src.morphology.refine`` (#23)         mask uint8 {0, 1} -> same
==========  ======================================  ==================================

Gray stages come first, then exactly one ``segment``, then any ``refine`` stages, so every
pipeline maps a grayscale ``uint8`` image to a binary ``uint8`` 0/1 crack mask of the same
shape. The type and range between stages are checked on every call. Each call adds the
time spent in every stage to :attr:`Pipeline.timings`. With ``keep_intermediates=True``
the pipeline also keeps the image after every stage of its last call in
:attr:`Pipeline.intermediates`, for stage-by-stage figures, failure analysis and the demo::

    pipeline = pipeline_from_config("configs/pipeline_c.yaml", keep_intermediates=True)
    mask = pipeline(gray)
    for step in pipeline.intermediates:      # input, then one entry per stage
        print(step.key, step.label, step.image.dtype, step.seconds)

Run a pipeline on the development split and log it with ``src.evaluate.log_run``::

    python -m src.pipeline --config configs/pipeline_a.yaml --split dev
    python -m src.pipeline --config configs/pipeline_a.yaml --diagram

The test split is refused unless ``--final`` is given: it is used once, for the final
evaluation.
"""
from __future__ import annotations

import argparse
import importlib
import time
from collections import defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Callable

import numpy as np
import yaml

GRAY_STAGES = ("enhance", "denoise")
MASK_STAGES = ("refine",)
STAGES = GRAY_STAGES + ("segment",) + MASK_STAGES
_ENTRY_POINTS = {
    "enhance": ("src.enhancement", "enhance"),
    "denoise": ("src.restoration", "denoise"),
    "segment": ("src.segmentation", "segment"),
    "refine": ("src.morphology", "refine"),
}
CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"
# Shared settings (configs/default.yaml) that a pipeline config may set for itself.
OVERRIDABLE = ("data", "decision")
StageFunction = Callable[..., np.ndarray]


@dataclass(frozen=True)
class Stage:
    """One configured step: the stage name, its method (if any) and its parameters."""

    name: str
    method: str | None = None
    params: dict = field(default_factory=dict)

    @property
    def label(self) -> str:
        """Short text such as ``segment: global (threshold=127)``."""
        details = ", ".join(f"{key}={value}" for key, value in self.params.items())
        head = f"{self.name}: {self.method}" if self.method else self.name
        return f"{head} ({details})" if details else head


def resolve_stage(name: str) -> StageFunction:
    """Return the entry point of a stage, importing its module on first use."""
    if name not in _ENTRY_POINTS:
        raise ValueError(f"Unknown stage {name!r}; expected one of {STAGES}")
    module_name, function_name = _ENTRY_POINTS[name]
    module = importlib.import_module(module_name)
    function = getattr(module, function_name, None)
    if function is None:
        raise NotImplementedError(
            f"{module_name}.{function_name} does not exist yet; the {name!r} stage "
            "arrives with the morphology work package (#23)"
        )
    return function


@dataclass(frozen=True)
class StageOutput:
    """The image after one stage of a single pipeline call.

    ``key`` is ``"input"`` for the image given to the pipeline, else
    ``"<index>_<stage>"`` as in :attr:`Pipeline.timings`. ``label`` is the stage's
    :attr:`Stage.label`; ``seconds`` is the time that stage took on this call (0 for the
    input). Gray stages give ``uint8`` 0-255; ``segment`` and ``refine`` give ``uint8`` 0/1.
    """

    key: str
    label: str
    image: np.ndarray
    seconds: float


def _check_order(stages: list[Stage]) -> None:
    names = [stage.name for stage in stages]
    unknown = [name for name in names if name not in STAGES]
    if unknown:
        raise ValueError(f"Unknown stage(s) {unknown}; expected one of {STAGES}")
    if names.count("segment") != 1:
        raise ValueError("A pipeline needs exactly one 'segment' stage")
    split = names.index("segment")
    if any(name not in GRAY_STAGES for name in names[:split]):
        raise ValueError("Only enhance/denoise stages may come before 'segment'")
    if any(name not in MASK_STAGES for name in names[split + 1:]):
        raise ValueError("Only refine stages may come after 'segment'")


def _check_gray(image: np.ndarray, shape: tuple[int, ...], where: str) -> None:
    if image.dtype != np.uint8 or image.shape != shape:
        raise TypeError(
            f"{where} must return a uint8 image of shape {shape}, "
            f"got {image.dtype} {image.shape}"
        )


def _check_mask(mask: np.ndarray, shape: tuple[int, ...], where: str) -> None:
    _check_gray(mask, shape, where)
    if mask.size and mask.max() > 1:
        raise ValueError(f"{where} must return a 0/1 mask, got values up to {mask.max()}")


class Pipeline:
    """Callable chain of stages: gray ``uint8`` image in, ``uint8`` 0/1 crack mask out.

    Args:
        name: pipeline name used in logs, file names and diagrams.
        stages: the stages in order (see the module docstring for the allowed order).
        functions: optional stage-name -> function mapping; tests use it to run the
            chain with stand-in stages. By default the real entry points are imported.
        keep_intermediates: if True, every call replaces :attr:`intermediates` with the
            input and the output of each stage (a list of :class:`StageOutput`). Off by
            default, so evaluating a whole split does not hold extra images.
    """

    def __init__(
        self,
        name: str,
        stages: list[Stage],
        functions: dict[str, StageFunction] | None = None,
        keep_intermediates: bool = False,
    ) -> None:
        _check_order(stages)
        self.name = name
        self.stages = list(stages)
        lookup = functions or {}
        self._functions = [lookup.get(s.name) or resolve_stage(s.name) for s in stages]
        self.timings: dict[str, list[float]] = defaultdict(list)
        self.keep_intermediates = keep_intermediates
        self.intermediates: list[StageOutput] = []

    def __call__(self, gray: np.ndarray) -> np.ndarray:
        image = np.asarray(gray)
        if image.ndim != 2:
            raise ValueError(f"{self.name} expects a 2-D grayscale image, got {image.shape}")
        _check_gray(image, image.shape, f"{self.name} input")
        shape = image.shape
        steps = [StageOutput("input", "input", image, 0.0)]
        for index, (stage, function) in enumerate(zip(self.stages, self._functions)):
            start = time.perf_counter()
            if stage.method is None:
                image = function(image, **stage.params)
            else:
                image = function(image, stage.method, **stage.params)
            seconds = time.perf_counter() - start
            key = f"{index}_{stage.name}"
            self.timings[key].append(seconds)
            where = f"{self.name} stage {index} ({stage.label})"
            if stage.name in GRAY_STAGES:
                _check_gray(image, shape, where)
            else:
                _check_mask(image, shape, where)
            if self.keep_intermediates:
                steps.append(StageOutput(key, stage.label, image, seconds))
        if self.keep_intermediates:
            self.intermediates = steps
        return image

    def stage_seconds(self) -> dict[str, float]:
        """Mean seconds per image for each stage, keyed ``<index>_<stage>``."""
        return {key: float(np.mean(values)) for key, values in self.timings.items()}


def load_config(path: str | Path) -> dict:
    """Read a pipeline config and the shared ``default.yaml`` next to it.

    Returns the pipeline config with the shared settings under the key ``defaults``. A
    config may also set any of :data:`OVERRIDABLE` (for example ``data: {working_scale:
    0.25}``); those keys replace the shared value, so ``configs/final.yaml`` can hold
    every setting of the final pipeline in one file (spec 3.7).
    """
    path = Path(path)
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    for key in ("name", "stages"):
        if key not in config:
            raise ValueError(f"{path} has no {key!r} key")
    defaults = path.parent / "default.yaml"
    config["defaults"] = yaml.safe_load(defaults.read_text(encoding="utf-8"))
    for section in OVERRIDABLE:
        for key, value in (config.get(section) or {}).items():
            if key not in config["defaults"].get(section, {}):
                raise ValueError(f"{path}: unknown setting {section}.{key}")
            config["defaults"][section][key] = value
    return config


def stages_from_config(config: dict) -> list[Stage]:
    """Turn the ``stages`` list of a config into :class:`Stage` objects."""
    stages = []
    for entry in config["stages"]:
        extra = set(entry) - {"stage", "method", "params", "why"}
        if extra:
            raise ValueError(f"Unknown keys {sorted(extra)} in stage {entry}")
        params = dict(entry.get("params") or {})
        stages.append(Stage(entry["stage"], entry.get("method"), params))
    return stages


def pipeline_from_config(path: str | Path, keep_intermediates: bool = False) -> Pipeline:
    """Build the pipeline described by a config file (see :class:`Pipeline`)."""
    config = load_config(path)
    return Pipeline(config["name"], stages_from_config(config),
                    keep_intermediates=keep_intermediates)


@lru_cache(maxsize=None)
def _named(letter: str) -> Pipeline:
    return pipeline_from_config(CONFIG_DIR / f"pipeline_{letter}.yaml")


def pipeline_a(gray: np.ndarray) -> np.ndarray:
    """Pipeline A (``configs/pipeline_a.yaml``): enhancement + global threshold."""
    return _named("a")(gray)


def pipeline_b(gray: np.ndarray) -> np.ndarray:
    """Pipeline B (``configs/pipeline_b.yaml``): A + noise removal + adaptive threshold."""
    return _named("b")(gray)


def pipeline_c(gray: np.ndarray) -> np.ndarray:
    """Pipeline C (``configs/pipeline_c.yaml``): B + morphological refinement (#23)."""
    return _named("c")(gray)


def _diagram_param(key: str, value: object) -> str:
    """One parameter as box text; a list of refine ops gets one line per op."""
    if key == "ops" and isinstance(value, list):
        lines = []
        for op in value:
            if isinstance(op, dict):
                extra = " ".join(f"{k}={v}" for k, v in op.items() if k != "op")
                lines.append(f"{op['op']}\n  {extra}" if extra else op["op"])
            else:
                lines.append(str(op))
        return "\n".join(lines)
    return f"{key}={value}"


def save_block_diagram(
    name: str, stages: list[Stage], path: str | Path, scale: float
) -> Path:
    """Draw a pipeline as boxes, with the data type and range on every arrow.

    Only the configured stages are needed, so a pipeline can be drawn before all of its
    entry points exist.
    """
    _check_order(stages)
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    gray = f"uint8 gray, 0-255\nH x W ({scale:g} scale)"
    mask = "uint8 mask, {0, 1}\nH x W"
    boxes = [("Input photo", "RGB JPEG, 8-bit")]
    boxes.append(("load_image", f"EXIF orientation,\ngrayscale,\nresize x{scale:g}"))
    arrows = ["RGB uint8, 0-255", gray]
    for stage in stages:
        params = "\n".join(_diagram_param(key, value) for key, value in stage.params.items())
        title = f"{stage.name}" + (f"\n{stage.method}" if stage.method else "")
        boxes.append((title, params))
        arrows.append(gray if stage.name in GRAY_STAGES else mask)
    boxes.append(("Crack mask", "IoU / Dice vs\nground truth"))

    width, gap = 2.3, 0.9
    figure, axis = plt.subplots(figsize=(len(boxes) * (width + gap) * 0.62, 2.8))
    for index, (title, body) in enumerate(boxes):
        x = index * (width + gap)
        colour = "#dbe9f6" if 0 < index < len(boxes) - 1 else "#eeeeee"
        axis.add_patch(FancyBboxPatch((x, 0), width, 1.6, boxstyle="round,pad=0.05",
                                      facecolor=colour, edgecolor="#333333"))
        axis.text(x + width / 2, 1.2, title, ha="center", va="center", fontsize=9,
                  fontweight="bold")
        axis.text(x + width / 2, 0.5, body, ha="center", va="center", fontsize=7.5)
        if index < len(arrows):
            axis.annotate("", xy=(x + width + gap, 0.8), xytext=(x + width, 0.8),
                          arrowprops={"arrowstyle": "->", "lw": 1.2})
            axis.text(x + width + gap / 2, 1.95, arrows[index], ha="center", va="bottom",
                      fontsize=6.5, color="#1f4e79")
    axis.set_xlim(-0.2, len(boxes) * (width + gap) - gap + 0.2)
    axis.set_ylim(-0.2, 2.6)
    axis.axis("off")
    axis.set_title(f"{name}: data type and range between stages", fontsize=10)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=150, bbox_inches="tight")
    plt.close(figure)
    return destination


def run(
    config_path: str | Path,
    split: str = "dev",
    *,
    final: bool = False,
    author: str | None = None,
    log: bool = True,
) -> dict[str, object]:
    """Evaluate a configured pipeline on a split, save per-image scores, log the run.

    Writes ``<results_dir>/pipelines/<name>_<split>_per_image.csv`` with one row per
    image: IoU, Dice, the measurement of the final mask by :func:`src.morphology.measure`
    (crack count, crack area %, bounding boxes as ``[x, y, width, height]`` at the
    working scale, decision), ``time_s`` (all stages), the time of each stage and of the
    measurement. ``<name>_<split>_summary.csv`` holds the one-row summary. The test
    split is refused unless ``final=True``: it is used once, for the final evaluation.
    """
    import json

    import pandas as pd

    from src.evaluate import evaluate, log_run
    from src.morphology import measure

    if split not in {"dev", "test"}:
        raise ValueError("split must be 'dev' or 'test'")
    if split == "test" and not final:
        raise ValueError("the test split is used once, for the final evaluation: "
                         "pass final=True")
    config = load_config(config_path)
    defaults = config["defaults"]
    scale = float(defaults["data"]["working_scale"])
    threshold = float(defaults["decision"]["inspect_if_crack_area_percent_above"])
    pipeline = Pipeline(config["name"], stages_from_config(config))
    manifest = Path(defaults["data"]["splits_dir"]) / f"{split}.txt"

    measurements: list[dict] = []

    def measured(gray: np.ndarray) -> np.ndarray:
        mask = pipeline(gray)
        start = time.perf_counter()
        result = measure(mask, inspect_threshold=threshold)
        result["seconds"] = time.perf_counter() - start
        measurements.append(result)
        return mask

    start = time.perf_counter()
    table, summary = evaluate(measured, manifest, scale=scale)
    wall = time.perf_counter() - start

    stage_seconds = pipeline.stage_seconds()
    table["crack_count"] = [part["crack_count"] for part in measurements]
    table["bounding_boxes"] = [json.dumps([list(box) for box in part["bounding_boxes"]])
                               for part in measurements]
    table["decision"] = [part["decision"] for part in measurements]
    stage_columns = {f"time_{key}_s": values for key, values in pipeline.timings.items()}
    table["time_s"] = np.sum(list(stage_columns.values()), axis=0)
    for column, values in stage_columns.items():
        table[column] = values
    table["time_measure_s"] = [part["seconds"] for part in measurements]
    table = table[["image", "iou", "dice", "crack_count", "crack_area_percent",
                   "bounding_boxes", "decision", "time_s", *stage_columns,
                   "time_measure_s"]]
    results = Path(defaults["experiments"]["results_dir"]) / "pipelines"
    results.mkdir(parents=True, exist_ok=True)
    table.to_csv(results / f"{pipeline.name}_{split}_per_image.csv", index=False)
    metrics = {
        "mean_iou": float(summary["mean"]),
        "std_iou": float(summary["std"]),
        "mean_dice": float(table["dice"].mean()),
        "time_per_image_s": float(table["time_s"].mean()),
        "wall_per_image_s": wall / len(table),
        # Every dev/test image contains a crack, so this is the share of missed cracks.
        "no_action_rate": float((table["decision"] == "no action").mean()),
        **{f"time_{key}_s": value for key, value in stage_seconds.items()},
    }
    pd.DataFrame([{
        "pipeline": pipeline.name, "split": split, "images": len(table),
        "mean_iou": metrics["mean_iou"], "std_iou": metrics["std_iou"],
        "best_iou": summary["best"], "best_image": summary["best_image"],
        "worst_iou": summary["worst"], "worst_image": summary["worst_image"],
        "mean_dice": metrics["mean_dice"],
        "mean_crack_count": float(table["crack_count"].mean()),
        "no_action_rate": metrics["no_action_rate"],
        "time_per_image_s": metrics["time_per_image_s"],
        **{f"time_{key}_s": value for key, value in stage_seconds.items()},
        "time_measure_s": float(table["time_measure_s"].mean()),
        "wall_total_s": wall, "wall_per_image_s": metrics["wall_per_image_s"],
    }]).to_csv(results / f"{pipeline.name}_{split}_summary.csv", index=False)
    if log:
        log_run(
            pipeline=pipeline.name, stage="full", method=" -> ".join(
                stage.name for stage in pipeline.stages),
            params="; ".join(stage.label for stage in pipeline.stages) + f"; scale={scale:g}",
            seed=defaults["split"]["seed"], time_s=wall, split=split, metrics=metrics,
            author=author, log_path=defaults["experiments"]["log_file"],
        )
    return {"name": pipeline.name, "images": len(table), **metrics, **summary,
            "per_image": pd.DataFrame(table)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a configured crack pipeline.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--final", action="store_true",
                        help="required for --split test (the one final evaluation)")
    parser.add_argument("--author", help="experiment author (defaults to the local user)")
    parser.add_argument("--no-log", action="store_true", help="do not append to log.csv")
    parser.add_argument("--diagram", action="store_true",
                        help="only draw the block diagram into report/figures/")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.diagram:
        scale = float(config["defaults"]["data"]["working_scale"])
        out = Path("report/figures") / f"{config['name']}_block_diagram.png"
        saved = save_block_diagram(config["name"], stages_from_config(config), out, scale)
        print(f"Saved {saved}")
        return
    if args.split == "test" and not args.final:
        parser.error("the test split is used once, for the final evaluation: add --final")

    result = run(args.config, args.split, final=args.final, author=args.author,
                 log=not args.no_log)
    print(f"{result['name']} on {args.split} ({result['images']} images): "
          f"IoU {result['mean_iou']:.4f} +- {result['std_iou']:.4f}, "
          f"Dice {result['mean_dice']:.4f}, no action for {result['no_action_rate']:.1%}")
    print(f"best {result['best_image']} ({result['best']:.4f}), "
          f"worst {result['worst_image']} ({result['worst']:.4f})")
    print(f"pipeline {result['time_per_image_s']:.4f} s/image, with loading "
          f"{result['wall_per_image_s']:.3f} s/image")
    for key, value in result.items():
        if key.startswith("time_") and key != "time_per_image_s":
            print(f"  {key[5:-2]:>12}: {value:.4f} s/image")


if __name__ == "__main__":
    main()

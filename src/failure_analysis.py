"""Stage panels for the worst images of the frozen final pipeline (#49, part 2).

This module only *draws* the images after every stage of ``configs/final.yaml`` for a
list of images that was already chosen from committed results (for the test split:
``experiments/results/final_test_worst20.csv`` from the single test run in #50). It
computes no metric, changes no setting and writes no log entry, so it cannot be used to
tune on the test split. The test split is still refused unless ``final=True``, as in
``src.pipeline.run``.

    python -m src.failure_analysis --final        # panels for the 20 worst test images
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.data import load_image, load_mask, read_split
from src.morphology_ablation import _display_panel
from src.pipeline import load_config, pipeline_from_config

ROOT = Path(__file__).resolve().parents[1]
FINAL_CONFIG = ROOT / "configs" / "final.yaml"
WORST_TEST = ROOT / "experiments" / "results" / "final_test_worst20.csv"
OUTPUT = ROOT / "experiments" / "results" / "failure_examples_test"


def export_stage_panels(
    image_ids: list[str],
    *,
    split: str = "test",
    final: bool = False,
    config_path: str | Path = FINAL_CONFIG,
    output: str | Path = OUTPUT,
) -> list[Path]:
    """Save one JPEG per image: input, ground truth, then the image after every stage.

    The strip is shrunk to at most 3000 px wide (JPEG quality 85) to keep the repository
    small.

    Args:
        image_ids: image stems such as ``"328"`` (zero padding kept, e.g. ``"030"``).
        split: ``"dev"`` or ``"test"``; the images must belong to this split.
        final: must be True for the test split (visualisation after the single run).
        config_path: frozen pipeline configuration.
        output: folder for ``<image>_stages.jpg``.

    Returns:
        The written file paths, in the order of ``image_ids``.
    """
    if split not in {"dev", "test"}:
        raise ValueError("split must be 'dev' or 'test'")
    if split == "test" and not final:
        raise ValueError(
            "the test split is used once, for the final evaluation: pass final=True"
        )
    config = load_config(config_path)
    scale = float(config["defaults"]["data"]["working_scale"])
    splits_dir = ROOT / config["defaults"]["data"]["splits_dir"]
    pairs = read_split(splits_dir / f"{split}.txt", data_root=ROOT)
    by_stem = {Path(image).stem: (image, mask) for image, mask in pairs}
    missing = [image_id for image_id in image_ids if image_id not in by_stem]
    if missing:
        raise ValueError(f"images not in the {split} split: {missing}")

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    saved = []
    for image_id in image_ids:
        image_path, mask_path = by_stem[image_id]
        image = load_image(image_path, scale=scale)
        truth = load_mask(mask_path, scale=scale)
        pipeline = pipeline_from_config(config_path, keep_intermediates=True)
        pipeline(image)
        panels = [_display_panel(image, "input"), _display_panel(truth, "ground truth")]
        panels += [_display_panel(step.image, step.label)
                   for step in pipeline.intermediates[1:]]
        height = max(panel.shape[0] for panel in panels)
        panels = [cv2.copyMakeBorder(panel, 0, height - panel.shape[0], 0, 0,
                                     cv2.BORDER_CONSTANT, value=0) for panel in panels]
        strip = np.hstack(panels)
        factor = min(1.0, 3000 / strip.shape[1])
        strip = cv2.resize(strip, (int(strip.shape[1] * factor), int(strip.shape[0] * factor)),
                           interpolation=cv2.INTER_AREA)
        destination = output / f"{image_id}_stages.jpg"
        if not cv2.imwrite(str(destination), strip, [cv2.IMWRITE_JPEG_QUALITY, 85]):
            raise OSError(f"could not write {destination}")
        saved.append(destination)
    return saved


def stage_errors(
    image_ids: list[str],
    *,
    split: str = "test",
    final: bool = False,
    config_path: str | Path = FINAL_CONFIG,
) -> pd.DataFrame:
    """Precision and recall of the mask after the segment stage and after refine.

    This explains *where* pixels are lost or added on images whose IoU is already
    committed; it picks no setting. One row per image: ``seg_precision``,
    ``seg_recall``, ``final_precision``, ``final_recall`` and ``refine_removed_tp``
    (share of true crack pixels found by segment that refine removed).
    """
    if split == "test" and not final:
        raise ValueError(
            "the test split is used once, for the final evaluation: pass final=True"
        )
    config = load_config(config_path)
    scale = float(config["defaults"]["data"]["working_scale"])
    splits_dir = ROOT / config["defaults"]["data"]["splits_dir"]
    by_stem = {Path(image).stem: (image, mask) for image, mask
               in read_split(splits_dir / f"{split}.txt", data_root=ROOT)}
    rows = []
    for image_id in image_ids:
        image_path, mask_path = by_stem[image_id]
        image = load_image(image_path, scale=scale)
        truth = load_mask(mask_path, scale=scale).astype(bool)
        pipeline = pipeline_from_config(config_path, keep_intermediates=True)
        final_mask = pipeline(image).astype(bool)
        seg = next(step.image for step in pipeline.intermediates
                   if step.key.endswith("_segment")).astype(bool)

        def rates(mask: np.ndarray) -> tuple[float, float]:
            hit = np.logical_and(mask, truth).sum()
            return (hit / mask.sum() if mask.sum() else 0.0,
                    hit / truth.sum() if truth.sum() else 0.0)

        seg_p, seg_r = rates(seg)
        fin_p, fin_r = rates(final_mask)
        seg_tp = np.logical_and(seg, truth).sum()
        lost = np.logical_and(np.logical_and(seg, truth), ~final_mask).sum()
        rows.append({
            "image": image_id, "seg_precision": seg_p, "seg_recall": seg_r,
            "final_precision": fin_p, "final_recall": fin_r,
            "refine_removed_tp": lost / seg_tp if seg_tp else 0.0,
        })
    return pd.DataFrame(rows)


def hysteresis_dev_check(
    low_values: tuple[float, ...] = (25, 20, 15),
    *,
    config_path: str | Path = FINAL_CONFIG,
    output: str | Path = ROOT / "experiments" / "results" / "hysteresis_dev_per_image.csv",
    author: str = "HazemOraby",
) -> pd.DataFrame:
    """Dev-only check of the proposed fix: hysteresis on the adaptive threshold.

    The final pipeline keeps a pixel when it is ``c = 30`` below its local mean. The
    proposed fix keeps that mask as *seeds* and adds every connected region of a looser
    mask (``c = low``) that touches a seed, so faint parts of a crack that is already
    found are kept while isolated faint texture is not. Refinement is unchanged. Only
    the development split is read; each setting is logged with ``log_run``.
    """
    import time

    from src.evaluate import log_run
    from src.metrics import dice, iou
    from src.morphology import refine
    from src.segmentation import segment

    config = load_config(config_path)
    defaults = config["defaults"]
    scale = float(defaults["data"]["working_scale"])
    stages = {stage["stage"]: stage for stage in config["stages"]}
    seg_params = dict(stages["segment"]["params"])
    refine_params = dict(stages["refine"]["params"])
    pairs = read_split(ROOT / defaults["data"]["splits_dir"] / "dev.txt", data_root=ROOT)

    rows = []
    seconds = {low: 0.0 for low in ("final", *low_values)}
    for image_path, mask_path in pairs:
        image = load_image(image_path, scale=scale)
        truth = load_mask(mask_path, scale=scale)
        pipeline = pipeline_from_config(config_path, keep_intermediates=True)
        start = time.perf_counter()
        final_mask = pipeline(image)
        seconds["final"] += time.perf_counter() - start
        enhanced = next(step.image for step in pipeline.intermediates
                        if step.key.endswith("_enhance"))
        seeds = next(step.image for step in pipeline.intermediates
                     if step.key.endswith("_segment"))
        row = {"image": Path(image_path).stem,
               "final_iou": iou(final_mask, truth), "final_dice": dice(final_mask, truth)}
        for low in low_values:
            start = time.perf_counter()
            loose = segment(enhanced, "adaptive_mean",
                            block_size=seg_params["block_size"], c=low)
            _, labels = cv2.connectedComponents(loose, connectivity=8)
            keep = np.unique(labels[(seeds > 0) & (labels > 0)])
            grown = np.isin(labels, keep).astype(np.uint8)
            mask = refine(grown, **refine_params)
            seconds[low] += time.perf_counter() - start
            row[f"hyst{low:g}_iou"] = iou(mask, truth)
            row[f"hyst{low:g}_dice"] = dice(mask, truth)
        rows.append(row)
    table = pd.DataFrame(rows)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output, index=False)

    base = table["final_iou"]
    for low in low_values:
        column = table[f"hyst{low:g}_iou"]
        log_run(
            pipeline="final", stage="segment", method="adaptive_mean_hysteresis",
            params={"block_size": seg_params["block_size"], "c_high": seg_params["c"],
                    "c_low": low},
            seed=defaults["split"]["seed"],
            time_s=(seconds[low] + seconds["final"]) / len(table), split="dev",
            metrics={"iou": float(column.mean()), "iou_std": float(column.std()),
                     "dice": float(table[f"hyst{low:g}_dice"].mean()),
                     "iou_gain_vs_final": float((column - base).mean()),
                     "better_images": int((column > base).sum())},
            author=author, log_path=ROOT / "experiments" / "log.csv",
        )
    return table


def worst_test_ids(path: str | Path = WORST_TEST) -> list[str]:
    """Image IDs of the committed worst-test list, worst first, zero padding kept."""
    table = pd.read_csv(path, dtype={"image": str})
    return table.sort_values("rank")["image"].tolist()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--final", action="store_true",
                        help="required: draws stages for test images (no metrics)")
    args = parser.parse_args()
    if not args.final:
        parser.error("the test split is used once, for the final evaluation: add --final")
    saved = export_stage_panels(worst_test_ids(), split="test", final=True)
    print(f"Saved {len(saved)} stage panels to {OUTPUT}")


if __name__ == "__main__":
    main()

"""Make the report's results figures from the committed results (#51).

- ``06_test_iou_scatter.png``: per-image test IoU of the final pipeline against the trivial
  baseline, read from ``experiments/results/pipelines/*_test_per_image.csv``.
- ``06_test_examples.png``: the best, median and worst test image, with the ground truth and
  the final mask coloured by error type. The frozen ``configs/final.yaml`` is re-run on
  these three images only to draw them; the script checks that each IoU equals the
  committed test result, so the figure shows exactly the evaluated output.

Run from the repository root: ``python report/make_figures.py``.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import load_image, load_mask, read_split  # noqa: E402
from src.metrics import iou  # noqa: E402
from src.pipeline import load_config, pipeline_from_config  # noqa: E402

RESULTS = ROOT / "experiments" / "results" / "pipelines"
FIGURES = ROOT / "report" / "figures"


def _per_image(method: str) -> pd.DataFrame:
    return pd.read_csv(RESULTS / f"{method}_test_per_image.csv",
                       dtype={"image": str}).set_index("image")


def iou_scatter(path: Path) -> Path:
    """Final pipeline vs trivial baseline, one point per test image."""
    final, trivial = _per_image("final"), _per_image("trivial_127")
    x, y = trivial.loc[final.index, "iou"], final["iou"]
    fig, ax = plt.subplots(figsize=(3.4, 3.1), constrained_layout=True)
    ax.plot([0, 1], [0, 1], color="0.6", lw=0.8, ls="--", label="equal IoU")
    better = y > x
    ax.scatter(x[better], y[better], s=9, color="#1f5fa8",
               label=f"final better ({better.sum()})")
    ax.scatter(x[~better], y[~better], s=12, color="#c0392b", marker="x",
               label=f"trivial better ({(~better).sum()})")
    for image in ("328", "290"):
        ax.annotate(image, (x[image], y[image]), textcoords="offset points", xytext=(4, -9),
                    fontsize=7)
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="IoU, trivial baseline (threshold 127)",
           ylabel="IoU, final pipeline")
    ax.legend(fontsize=7, loc="lower right", frameon=False)
    ax.tick_params(labelsize=7)
    ax.xaxis.label.set_size(8)
    ax.yaxis.label.set_size(8)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def _overlay(gray: np.ndarray, truth: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Gray image with correct (green), false (red) and missed (blue) crack pixels."""
    rgb = np.repeat((gray * 0.6).astype(np.uint8)[..., None], 3, axis=2)
    rgb[(mask == 1) & (truth == 1)] = (40, 200, 40)
    rgb[(mask == 1) & (truth == 0)] = (230, 40, 40)
    rgb[(mask == 0) & (truth == 1)] = (40, 120, 255)
    return rgb


def examples(path: Path) -> Path:
    """Best, median and worst test image: input, ground truth, final mask by error type."""
    config = load_config(ROOT / "configs" / "final.yaml")
    scale = float(config["defaults"]["data"]["working_scale"])
    pipeline = pipeline_from_config(ROOT / "configs" / "final.yaml")
    final = _per_image("final").sort_values("iou")
    picks = {"best": final.index[-1], "median": final.index[len(final) // 2],
             "worst": final.index[0]}
    pairs = {Path(img).stem: (img, msk) for img, msk in read_split(
        ROOT / "data" / "splits" / "test.txt", data_root=ROOT)}
    fig, axes = plt.subplots(3, 3, figsize=(7.0, 6.6), constrained_layout=True)
    for row, (label, image) in enumerate(picks.items()):
        gray = load_image(pairs[image][0], scale=scale)
        truth = load_mask(pairs[image][1], scale=scale)
        mask = (pipeline(gray) > 0).astype(np.uint8)
        score = iou(mask, truth)
        if abs(score - final.loc[image, "iou"]) > 1e-12:
            raise RuntimeError(f"{image}: IoU {score} differs from the committed test result")
        panels = [(gray, f"{label}: test image {image} (input, gray)"),
                  (truth * 255, "ground truth"),
                  (_overlay(gray, truth, mask), f"final mask, IoU {score:.3f}")]
        for ax, (img, title) in zip(axes[row], panels):
            ax.imshow(img, cmap="gray" if img.ndim == 2 else None, vmin=0, vmax=255)
            ax.set_title(title, fontsize=8)
            ax.axis("off")
    fig.savefig(path, dpi=170)
    plt.close(fig)
    return path


def main() -> None:
    """Write both figures into report/figures/."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    print(iou_scatter(FIGURES / "06_test_iou_scatter.png"))
    print(examples(FIGURES / "06_test_examples.jpg"))


if __name__ == "__main__":
    main()

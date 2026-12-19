"""Create image-analysis report figures from the frozen development split (#55).

Run from the repository root with ``python -m report.make_image_analysis_figures``.
The script uses only ``src.data`` loaders and the 1/4 working scale from the project.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data import load_image, load_mask, read_split
from src.enhancement import enhance


ROOT = Path(__file__).resolve().parent.parent
FIGURES = ROOT / "report" / "figures"
MANIFEST = ROOT / "data" / "splits" / "dev.txt"
SCALE = 0.25
SIGMA = 20


def image_statistics(pairs: list[tuple[str, str]]) -> pd.DataFrame:
    """Measure the notebook-01 selection features for every dev image."""
    rows = []
    for image_path, mask_path in pairs:
        image = load_image(image_path, scale=SCALE)
        mask = load_mask(mask_path, scale=SCALE).astype(bool)
        background, crack = image[~mask], image[mask]
        field = cv2.GaussianBlur(image, (0, 0), sigmaX=SIGMA, sigmaY=SIGMA)
        pooled_sd = np.sqrt((background.var() + crack.var()) / 2.0)
        rows.append({
            "image": Path(image_path).stem,
            "path": image_path,
            "mean": float(image.mean()),
            "std": float(image.std()),
            "crack_fraction_pct": float(mask.mean() * 100.0),
            "contrast_cnr": float((background.mean() - crack.mean()) / pooled_sd),
            "illumination_span": float(field.max() - field.min()),
        })
    return pd.DataFrame(rows).set_index("image")


def select_examples(stats: pd.DataFrame) -> tuple[list[str], list[str], str, str]:
    """Return notebook-01 typical, difficult, brightest, and darkest selections."""
    features = ["mean", "std", "crack_fraction_pct", "contrast_cnr", "illumination_span"]
    robust_scale = (stats[features] - stats[features].median()).abs().median().replace(0, 1)
    z_scores = (stats[features] - stats[features].median()) / robust_scale
    typical = z_scores.abs().mean(axis=1).nsmallest(3).index.tolist()
    difficulty = (-z_scores["contrast_cnr"] + z_scores["std"] + z_scores["illumination_span"])
    difficult = []
    for name in difficulty.drop(index=typical).sort_values(ascending=False).index:
        profile = z_scores.loc[name]
        if all(np.linalg.norm(profile - z_scores.loc[chosen]) >= 0.3 for chosen in difficult):
            difficult.append(name)
        if len(difficult) == 3:
            break
    return typical, difficult, stats["mean"].idxmax(), stats["mean"].idxmin()


def save_histograms(
    stats: pd.DataFrame,
    masks: dict[str, str],
    typical: list[str],
    difficult: list[str],
) -> Path:
    """Save six mask-based crack/background histograms for report Section 3."""
    figure, axes = plt.subplots(2, 3, figsize=(7.2, 4.6), constrained_layout=True)
    for axis, (group, name) in zip(axes.ravel(),
                                   [("typical", item) for item in typical]
                                   + [("difficult", item) for item in difficult]):
        image = load_image(stats.loc[name, "path"], scale=SCALE)
        mask = load_mask(masks[name], scale=SCALE).astype(bool)
        axis.hist(image[~mask], bins=64, range=(0, 256), density=True, alpha=0.7,
                  color="#4c78a8", label="background")
        axis.hist(image[mask], bins=64, range=(0, 256), density=True, alpha=0.7,
                  color="#e45756", label="crack")
        axis.set(title=f"{group}: {name}", xlim=(0, 255), xlabel="gray value",
                 ylabel="density")
        axis.legend(fontsize=7)
    destination = FIGURES / "03_histograms.png"
    figure.savefig(destination, dpi=180)
    plt.close(figure)
    return destination


def save_enhancement_comparison(stats: pd.DataFrame) -> Path:
    """Recreate the dev-only gamma and equalisation comparison without logging a run."""
    darkest = stats["mean"].idxmin()
    low_contrast = stats["std"].idxmin()
    examples = [
        ("darkest", darkest, "gamma", {"gamma": 0.7}),
        ("low contrast", low_contrast, "histogram_equalization", {}),
    ]
    figure, axes = plt.subplots(2, 3, figsize=(7.2, 4.8), constrained_layout=True)
    for row, (label, name, method, params) in enumerate(examples):
        before = load_image(stats.loc[name, "path"], scale=SCALE)
        after = enhance(before, method, **params)
        axes[row, 0].imshow(before, cmap="gray", vmin=0, vmax=255)
        axes[row, 0].set_title(f"{label}: {name}")
        axes[row, 1].imshow(after, cmap="gray", vmin=0, vmax=255)
        axes[row, 1].set_title("gamma 0.7" if method == "gamma" else "equalised")
        axes[row, 2].hist(before.ravel(), bins=256, range=(0, 256), alpha=0.65,
                          label="before")
        axes[row, 2].hist(after.ravel(), bins=256, range=(0, 256), alpha=0.65,
                          label="after")
        axes[row, 2].set(xlim=(0, 255), title="intensity histogram")
        axes[row, 2].legend(fontsize=7)
        axes[row, 0].axis("off")
        axes[row, 1].axis("off")
    destination = FIGURES / "04_enhancement_comparison.png"
    figure.savefig(destination, dpi=180)
    plt.close(figure)
    return destination


def save_illumination(stats: pd.DataFrame, bright: str, dark: str) -> Path:
    """Save bright/dark input, blurred field, and illumination profiles for Section 3."""
    figure, axes = plt.subplots(2, 3, figsize=(7.2, 4.8), constrained_layout=True)
    for row, (label, name) in enumerate((("brightest", bright), ("darkest", dark))):
        image = load_image(stats.loc[name, "path"], scale=SCALE)
        field = cv2.GaussianBlur(image, (0, 0), sigmaX=SIGMA, sigmaY=SIGMA)
        axes[row, 0].imshow(image, cmap="gray", vmin=0, vmax=255)
        axes[row, 0].set_title(f"{label}: {name}")
        axes[row, 1].imshow(field, cmap="gray", vmin=0, vmax=255)
        axes[row, 1].set_title(f"blurred field, span {np.ptp(field):.0f}")
        axes[row, 2].plot(image.mean(axis=1), label="row mean", linewidth=1)
        axes[row, 2].plot(image.mean(axis=0), label="column mean", linewidth=1)
        axes[row, 2].set(title="illumination profiles", xlabel="index", ylabel="gray value")
        axes[row, 2].legend(fontsize=7)
        for axis in axes[row, :2]:
            axis.axis("off")
    destination = FIGURES / "03_illumination.png"
    figure.savefig(destination, dpi=180)
    plt.close(figure)
    return destination


def main() -> None:
    """Generate the three Section 3/4 report figures from the dev split only."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    pairs = read_split(MANIFEST)
    masks = {Path(image_path).stem: mask_path for image_path, mask_path in pairs}
    stats = image_statistics(pairs)
    typical, difficult, bright, dark = select_examples(stats)
    print(save_histograms(stats, masks, typical, difficult))
    print(save_illumination(stats, bright, dark))
    print(save_enhancement_comparison(stats))


if __name__ == "__main__":
    main()

"""Read the committed per-image results and summarise them (used by 02_results.ipynb).

Nothing in this module runs a pipeline or touches the test images: every function reads
CSV files that are already in ``experiments/``. A missing file is reported as missing
instead of being recomputed, so the notebook can be run before and after the final
evaluation (#50).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

RESULTS_DIR = Path(__file__).resolve().parents[1] / "experiments" / "results"
COLUMNS = ["image", "iou", "dice", "crack_area_percent", "time_s"]
# Display order: baselines first, then the pipelines in order of complexity.
ORDER = ["trivial_127", "otsu_open_3x3", "pipeline_a", "pipeline_b", "pipeline_c"]


def _legacy_dev_baselines(path: Path) -> dict[str, pd.DataFrame]:
    """Convert ``baseline_per_image.csv`` (first dev run format) to the pipeline format."""
    raw = pd.read_csv(path)
    raw = raw[raw["image"] != "__summary__"]
    tables = {}
    for method, group in raw.groupby("method", sort=False):
        tables[str(method)] = pd.DataFrame({
            "image": group["image"].map(lambda value: Path(str(value)).stem),
            "iou": group["iou"].astype(float),
            "dice": group["dice"].astype(float),
            "crack_area_percent": group["predicted_crack_area_fraction"].astype(float) * 100,
            "time_s": group["processing_time_seconds"].astype(float),
        }).reset_index(drop=True)
    return tables


def load_per_image(split: str = "dev",
                   results_dir: str | Path = RESULTS_DIR) -> dict[str, pd.DataFrame]:
    """Return ``{method: per-image table}`` for every committed result on ``split``.

    Reads ``pipelines/<method>_<split>_per_image.csv`` (written by ``src.pipeline.run``
    and ``src.baselines.evaluate_split``). On dev, the baselines fall back to the first
    run's ``baseline_per_image.csv`` when no pipeline-format file exists. An empty dict
    means nothing has been run on that split yet.
    """
    results_dir = Path(results_dir)
    tables: dict[str, pd.DataFrame] = {}
    for path in sorted((results_dir / "pipelines").glob(f"*_{split}_per_image.csv")):
        method = path.name[: -len(f"_{split}_per_image.csv")]
        tables[method] = pd.read_csv(path, dtype={"image": str})
    legacy = results_dir / "baseline_per_image.csv"
    if split == "dev" and legacy.is_file():
        for method, table in _legacy_dev_baselines(legacy).items():
            tables.setdefault(method, table)
    known = [name for name in ORDER if name in tables]
    return {name: tables[name] for name in known + sorted(set(tables) - set(known))}


def summary_table(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Mean, std (population, as ``src.evaluate``), best and worst IoU per method."""
    rows = []
    for method, table in tables.items():
        scores = table["iou"].astype(float)
        rows.append({
            "method": method,
            "images": len(table),
            "mean_iou": scores.mean(),
            "std_iou": scores.std(ddof=0),
            "best_iou": scores.max(),
            "best_image": table.loc[scores.idxmax(), "image"],
            "worst_iou": scores.min(),
            "worst_image": table.loc[scores.idxmin(), "image"],
            "mean_dice": table["dice"].astype(float).mean(),
            "time_per_image_s": table["time_s"].astype(float).mean(),
        })
    return pd.DataFrame(rows)


def wins_against(tables: dict[str, pd.DataFrame], reference: str) -> pd.DataFrame:
    """Count, per method, the images it scores better, worse or equal than ``reference``.

    Only images present in both tables are compared.
    """
    base = tables[reference].set_index("image")["iou"].astype(float)
    rows = []
    for method, table in tables.items():
        if method == reference:
            continue
        scores = table.set_index("image")["iou"].astype(float)
        common = scores.index.intersection(base.index)
        diff = scores[common] - base[common]
        rows.append({
            "method": method, "reference": reference, "images": len(common),
            "better": int((diff > 0).sum()), "worse": int((diff < 0).sum()),
            "equal": int((diff == 0).sum()), "mean_gain": float(diff.mean()),
        })
    return pd.DataFrame(rows)


def optional_csv(path: str | Path) -> pd.DataFrame | None:
    """Read ``path`` if it exists, else return None (for results not produced yet)."""
    path = Path(path)
    return pd.read_csv(path) if path.is_file() else None

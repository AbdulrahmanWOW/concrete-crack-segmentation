"""Pipeline B ablations for frequency smoothing and noisy-input denoising (#47).

Owner: Fatma (@fatemahfathy), Restoration and Frequency Engineer.

Starts from ``configs/pipeline_b.yaml`` (3x3 median denoising -> 3x3 Gaussian enhancement
with sigma=0.8 -> adaptive mean thresholding with block_size=151, c=30) and evaluates two
one-factor-at-a-time ablations on the frozen development split (311 images at 1/4 scale):

1. Spatial vs frequency smoothing: replaces the ``enhance`` Gaussian (sigma=0.8) with a
   frequency-domain low-pass filter (``src.frequency.apply_frequency_filter`` with
   ``pad=True``): Gaussian LPF at the matching cutoff ``D0 = spatial_sigma_to_cutoff(0.8)``
   and at ``0.5 * D0`` and ``2.0 * D0`` (3 D0 values total), then Ideal and Butterworth
   (order 2) LPFs at the best Gaussian D0 to illustrate ringing.
2. Denoise choice under added noise: degrades every dev image with ``src.data.degrade``
   (Gaussian and salt-and-pepper at low/medium/high levels, fixed seed 0 via
   ``src.robustness.image_seed``) and compares Pipeline B's ``denoise`` stage across
   ``none``, ``mean 3`` (``arithmetic``), ``median 3``, and ``alpha_trimmed 3`` (``d=2``).

Only ``dev.txt`` is ever read; any ``test`` split manifest is rejected.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from src.data import DEGRADATION_LEVELS, degrade, load_image, load_mask, read_split
from src.enhancement import enhance
from src.evaluate import log_run
from src.frequency import apply_frequency_filter, centred_spectrum, spatial_sigma_to_cutoff
from src.metrics import dice, iou
from src.pipeline import Stage, load_config, stages_from_config
from src.restoration import denoise
from src.robustness import image_seed
from src.segmentation import segment

DEFAULT_CONFIG = Path("configs/pipeline_b.yaml")
DEFAULT_OUTPUT = Path("experiments/results/restoration_frequency_ablation")
DEFAULT_FIGURES = Path("experiments/restoration_frequency")
CUTOFF_FACTORS = (0.5, 1.0, 2.0)
DEGRADATION_SEED = 0
ABLATABLE_NOISES = ("gaussian", "salt_and_pepper")
ABLATABLE_LEVELS = ("low", "medium", "high")
SPECTRUM_IMAGE_STEM = "011"

DENOISE_VARIANTS: tuple[tuple[str, Stage | None], ...] = (
    ("none", None),
    ("mean_3", Stage("denoise", "arithmetic", {"ksize": 3})),
    ("median_3", Stage("denoise", "median", {"ksize": 3})),
    ("alpha_trimmed_3", Stage("denoise", "alpha_trimmed", {"ksize": 3, "d": 2})),
)


def _ensure_dev_manifest(manifest: Path) -> Path:
    """Reject any non-development split manifest."""
    if manifest.stem.lower() != "dev":
        raise ValueError(f"Restoration/frequency ablations are dev-only; refusing {manifest}")
    return manifest


def frequency_low_pass_uint8(
    gray: np.ndarray,
    filter_type: str,
    *,
    cutoff: float,
    order: int = 2,
) -> np.ndarray:
    """Apply a padded low-pass frequency filter and return ``uint8`` [0, 255]."""
    filtered = apply_frequency_filter(
        gray,
        filter_type=filter_type,
        cutoff=float(cutoff),
        pass_type="low",
        order=int(order),
        pad=True,
    )
    return np.clip(np.rint(filtered), 0, 255).astype(np.uint8)


def _run_stage(image: np.ndarray, stage: Stage) -> np.ndarray:
    """Execute one stage, supporting ``frequency_*`` methods in ``enhance``."""
    if stage.name == "denoise":
        return denoise(image, stage.method or "median", **stage.params)
    if stage.name == "enhance":
        method = stage.method or ""
        if method.startswith("frequency_"):
            kind = method.removeprefix("frequency_")
            return frequency_low_pass_uint8(image, kind, **stage.params)
        return enhance(image, method, **stage.params)
    if stage.name == "segment":
        return segment(image, stage.method or "adaptive_mean", **stage.params)
    raise ValueError(f"Unsupported ablation stage: {stage.name!r}")


def _stage_key(stage: Stage) -> tuple[str, str | None, str]:
    return stage.name, stage.method, repr(sorted(stage.params.items()))


def _find_single_stage(stages: list[Stage], name: str) -> int:
    indices = [idx for idx, stage in enumerate(stages) if stage.name == name]
    if len(indices) != 1:
        raise ValueError(f"Reference config must contain exactly one {name!r} stage")
    return indices[0]


def gaussian_frequency_candidates(
    config: dict,
) -> tuple[float, list[dict[str, object]]]:
    """Build Pipeline B spatial reference + 3 Gaussian LPF cutoff candidates."""
    reference = stages_from_config(config)
    enh_idx = _find_single_stage(reference, "enhance")
    enh_stage = reference[enh_idx]
    if enh_stage.method != "gaussian" or "sigma" not in enh_stage.params:
        raise ValueError("Reference config enhance stage must be gaussian with sigma")

    sigma = float(enh_stage.params["sigma"])
    d0_match = spatial_sigma_to_cutoff(sigma)
    prefix = reference[:enh_idx]
    suffix = reference[enh_idx + 1:]

    candidates: list[dict[str, object]] = [{
        "setting": "spatial_gaussian_3x3",
        "filter_family": "spatial",
        "filter_type": "gaussian",
        "cutoff_factor": np.nan,
        "cutoff_cycles_per_px": np.nan,
        "equivalent_sigma_px": sigma,
        "stages": list(reference),
    }]
    for factor in CUTOFF_FACTORS:
        cutoff = d0_match * factor
        label = f"{factor:g}x".replace(".", "_")
        stage = Stage("enhance", "frequency_gaussian", {"cutoff": cutoff})
        candidates.append({
            "setting": f"freq_gaussian_d0_{label}",
            "filter_family": "frequency",
            "filter_type": "gaussian",
            "cutoff_factor": factor,
            "cutoff_cycles_per_px": cutoff,
            "equivalent_sigma_px": sigma / factor,
            "stages": prefix + [stage] + suffix,
        })
    return d0_match, candidates


def ringing_candidates(config: dict, best_cutoff: float) -> list[dict[str, object]]:
    """Build Ideal and Butterworth (order 2) LPF variants at ``best_cutoff``."""
    reference = stages_from_config(config)
    enh_idx = _find_single_stage(reference, "enhance")
    prefix = reference[:enh_idx]
    suffix = reference[enh_idx + 1:]
    eq_sigma = 1.0 / (2.0 * np.pi * float(best_cutoff))
    return [
        {
            "setting": "freq_ideal_best_d0",
            "filter_family": "frequency",
            "filter_type": "ideal",
            "cutoff_factor": np.nan,
            "cutoff_cycles_per_px": float(best_cutoff),
            "equivalent_sigma_px": eq_sigma,
            "stages": prefix + [
                Stage("enhance", "frequency_ideal", {"cutoff": float(best_cutoff)})
            ] + suffix,
        },
        {
            "setting": "freq_butterworth_best_d0",
            "filter_family": "frequency",
            "filter_type": "butterworth",
            "cutoff_factor": np.nan,
            "cutoff_cycles_per_px": float(best_cutoff),
            "equivalent_sigma_px": eq_sigma,
            "stages": prefix + [
                Stage(
                    "enhance",
                    "frequency_butterworth",
                    {"cutoff": float(best_cutoff), "order": 2},
                )
            ] + suffix,
        },
    ]


def _score_frequency_image(
    args: tuple[tuple[str, str], list[dict[str, object]], float],
) -> list[dict[str, object]]:
    pair, candidates, scale = args
    image_path, mask_path = pair
    gray = load_image(image_path, scale=scale)
    truth = load_mask(mask_path, scale=scale)
    if gray.shape != truth.shape:
        raise ValueError(
            f"Image and mask shapes differ for {image_path}: {gray.shape} != {truth.shape}"
        )
    stem = Path(image_path).stem
    cache: dict[tuple, tuple[np.ndarray, float]] = {(): (gray, 0.0)}
    rows: list[dict[str, object]] = []
    for candidate in candidates:
        stages: list[Stage] = candidate["stages"]  # type: ignore[assignment]
        key: tuple = ()
        for stage in stages:
            parent = key
            key = parent + (_stage_key(stage),)
            if key not in cache:
                current, elapsed_before = cache[parent]
                start = time.perf_counter()
                output = _run_stage(current, stage)
                cache[key] = (output, elapsed_before + (time.perf_counter() - start))
        prediction, elapsed = cache[key]
        binary = (prediction > 0).astype(np.uint8)
        rows.append({
            "setting": candidate["setting"],
            "image": stem,
            "iou": iou(binary, truth),
            "dice": dice(binary, truth),
            "crack_area_percent": float(binary.mean() * 100.0),
            "time_s": float(elapsed),
        })
    return rows


def _evaluate_frequency_group(
    pairs: list[tuple[str, str]],
    candidates: list[dict[str, object]],
    scale: float,
    workers: int,
) -> tuple[dict[str, pd.DataFrame], list[dict[str, object]]]:
    jobs = [(pair, candidates, scale) for pair in pairs]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            chunks = list(pool.map(_score_frequency_image, jobs, chunksize=4))
    else:
        chunks = [_score_frequency_image(job) for job in jobs]

    grouped: dict[str, list[dict[str, object]]] = {
        str(c["setting"]): [] for c in candidates
    }
    for chunk in chunks:
        for row in chunk:
            grouped[str(row["setting"])].append({
                "image": row["image"],
                "iou": row["iou"],
                "dice": row["dice"],
                "crack_area_percent": row["crack_area_percent"],
                "time_s": row["time_s"],
            })

    tables: dict[str, pd.DataFrame] = {}
    summaries: list[dict[str, object]] = []
    columns = ["image", "iou", "dice", "crack_area_percent", "time_s"]
    for candidate in candidates:
        name = str(candidate["setting"])
        table = pd.DataFrame(grouped[name], columns=columns)
        tables[name] = table
        areas = table["crack_area_percent"].to_numpy()
        stages: list[Stage] = candidate["stages"]  # type: ignore[assignment]
        summaries.append({
            "setting": name,
            "filter_family": candidate["filter_family"],
            "filter_type": candidate["filter_type"],
            "cutoff_factor": candidate["cutoff_factor"],
            "cutoff_cycles_per_px": candidate["cutoff_cycles_per_px"],
            "equivalent_sigma_px": candidate["equivalent_sigma_px"],
            "stages": " -> ".join(stage.label for stage in stages),
            "images": len(table),
            "mean_iou": float(table["iou"].mean()),
            "std_iou": float(table["iou"].std(ddof=0)),
            "mean_dice": float(table["dice"].mean()),
            "time_per_image_s": float(table["time_s"].mean()),
            "mean_area_percent": float(areas.mean()),
            "empty_masks": int(np.sum(areas == 0.0)),
        })
    return tables, summaries


def run_spatial_vs_frequency(
    config_path: str | Path = DEFAULT_CONFIG,
    output: str | Path = DEFAULT_OUTPUT,
    *,
    author: str = "fatemahfathy",
    manifest: str | Path | None = None,
    log_path: str | Path | None = None,
    workers: int = 1,
    limit: int | None = None,
) -> pd.DataFrame:
    """Run Pipeline B spatial vs frequency LPF ablation on dev and log every run."""
    config_file = Path(config_path)
    config = load_config(config_file)
    defaults = config["defaults"]
    dev_manifest = _ensure_dev_manifest(
        Path(manifest) if manifest is not None
        else Path(defaults["data"]["splits_dir"]) / "dev.txt"
    )
    scale = float(defaults["data"]["working_scale"])
    seed = int(defaults["split"]["seed"])
    target_log = Path(log_path) if log_path is not None else Path(
        defaults["experiments"]["log_file"]
    )
    out_dir = Path(output)
    out_dir.mkdir(parents=True, exist_ok=True)

    pairs = read_split(dev_manifest)
    log_enabled = limit is None
    if limit is not None:
        pairs = pairs[:limit]

    _, base_candidates = gaussian_frequency_candidates(config)
    base_tables, base_summaries = _evaluate_frequency_group(
        pairs, base_candidates, scale, workers
    )

    gauss_rows = [
        row for row in base_summaries
        if str(row["setting"]).startswith("freq_gaussian_d0_")
    ]
    best_gauss = max(gauss_rows, key=lambda row: float(row["mean_iou"]))
    best_d0 = float(best_gauss["cutoff_cycles_per_px"])

    ring_cands = ringing_candidates(config, best_d0)
    ring_tables, ring_summaries = _evaluate_frequency_group(
        pairs, ring_cands, scale, workers
    )

    all_candidates = base_candidates + ring_cands
    all_tables = {**base_tables, **ring_tables}
    all_summaries = base_summaries + ring_summaries

    rows: list[dict[str, object]] = []
    for summary, candidate in zip(all_summaries, all_candidates):
        name = str(summary["setting"])
        table = all_tables[name]
        is_best = (
            summary["filter_family"] == "frequency"
            and summary["filter_type"] == "gaussian"
            and float(summary["cutoff_cycles_per_px"]) == best_d0
        )
        summary["is_best_d0"] = bool(is_best)
        run_id = ""
        if log_enabled:
            metrics = {
                "mean_iou": float(summary["mean_iou"]),
                "std_iou": float(summary["std_iou"]),
                "mean_dice": float(summary["mean_dice"]),
                "time_per_image_s": float(summary["time_per_image_s"]),
                "mean_area_percent": float(summary["mean_area_percent"]),
            }
            cutoff = summary["cutoff_cycles_per_px"]
            params = json.dumps({
                "reference": config_file.as_posix(),
                "scale": scale,
                "filter_family": summary["filter_family"],
                "filter_type": summary["filter_type"],
                "cutoff_cycles_per_px": None if pd.isna(cutoff) else float(cutoff),
                "is_best_d0": bool(is_best),
                "stages": [stage.label for stage in candidate["stages"]],
            }, sort_keys=True)
            run_id = log_run(
                pipeline=config["name"],
                stage="frequency_ablation_pipeline",
                method=name,
                params=params,
                seed=seed,
                time_s=float(table["time_s"].sum()),
                split="dev",
                metrics=metrics,
                author=author,
                log_path=target_log,
            )
        per_image = table.copy()
        per_image["run_id"] = run_id
        per_image.to_csv(out_dir / f"spatial_vs_freq_{name}_per_image.csv", index=False)
        rows.append({"run_id": run_id, **summary})

    summary_df = pd.DataFrame(rows)
    summary_df.to_csv(out_dir / "spatial_vs_frequency_summary.csv", index=False)
    return summary_df


def denoise_candidates(config: dict) -> list[tuple[str, list[Stage]]]:
    """Return ``(denoise_name, stages)`` variants replacing Pipeline B's denoise stage."""
    reference = stages_from_config(config)
    den_idx = _find_single_stage(reference, "denoise")
    prefix = reference[:den_idx]
    suffix = reference[den_idx + 1:]
    variants: list[tuple[str, list[Stage]]] = []
    for name, stage in DENOISE_VARIANTS:
        middle = [] if stage is None else [stage]
        variants.append((name, prefix + middle + suffix))
    return variants


def _score_denoise_image(
    args: tuple[
        tuple[str, str],
        list[tuple[str, list[Stage]]],
        list[tuple[str, str]],
        float,
        int,
    ],
) -> list[dict[str, object]]:
    pair, variants, conditions, scale, seed = args
    image_path, mask_path = pair
    gray = load_image(image_path, scale=scale)
    truth = load_mask(mask_path, scale=scale)
    if gray.shape != truth.shape:
        raise ValueError(
            f"Image and mask shapes differ for {image_path}: {gray.shape} != {truth.shape}"
        )
    stem = Path(image_path).stem
    img_seed = image_seed(seed, stem)
    rows: list[dict[str, object]] = []
    for noise, level in conditions:
        noisy = gray if noise == "none" else degrade(gray, noise, level, img_seed)
        for denoise_name, stages in variants:
            current = noisy
            start = time.perf_counter()
            for stage in stages:
                current = _run_stage(current, stage)
            elapsed = time.perf_counter() - start
            binary = (current > 0).astype(np.uint8)
            rows.append({
                "image": stem,
                "noise": noise,
                "level": level,
                "denoise": denoise_name,
                "iou": iou(binary, truth),
                "dice": dice(binary, truth),
                "crack_area_percent": float(binary.mean() * 100.0),
                "time_s": float(elapsed),
            })
    return rows


def run_denoise_noise_ablation(
    config_path: str | Path = DEFAULT_CONFIG,
    output: str | Path = DEFAULT_OUTPUT,
    *,
    author: str = "fatemahfathy",
    manifest: str | Path | None = None,
    log_path: str | Path | None = None,
    workers: int = 1,
    seed: int = DEGRADATION_SEED,
    limit: int | None = None,
) -> pd.DataFrame:
    """Compare Pipeline B denoise choices under clean, Gaussian, and S&P noise on dev."""
    config_file = Path(config_path)
    config = load_config(config_file)
    defaults = config["defaults"]
    dev_manifest = _ensure_dev_manifest(
        Path(manifest) if manifest is not None
        else Path(defaults["data"]["splits_dir"]) / "dev.txt"
    )
    scale = float(defaults["data"]["working_scale"])
    target_log = Path(log_path) if log_path is not None else Path(
        defaults["experiments"]["log_file"]
    )
    out_dir = Path(output)
    out_dir.mkdir(parents=True, exist_ok=True)

    pairs = read_split(dev_manifest)
    log_enabled = limit is None
    if limit is not None:
        pairs = pairs[:limit]

    variants = denoise_candidates(config)
    conditions: list[tuple[str, str]] = [("none", "none")]
    conditions += [
        (noise, level)
        for noise in ABLATABLE_NOISES
        for level in ABLATABLE_LEVELS
    ]

    jobs = [(pair, variants, conditions, scale, seed) for pair in pairs]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            chunks = list(pool.map(_score_denoise_image, jobs, chunksize=4))
    else:
        chunks = [_score_denoise_image(job) for job in jobs]

    per_image = pd.DataFrame([row for chunk in chunks for row in chunk])
    stage_map = {
        name: " -> ".join(stage.label for stage in stages)
        for name, stages in variants
    }

    summary_rows: list[dict[str, object]] = []
    clean_means: dict[str, float] = {}
    for noise, level in conditions:
        for denoise_name, _ in variants:
            subset = per_image[
                (per_image["noise"] == noise)
                & (per_image["level"] == level)
                & (per_image["denoise"] == denoise_name)
            ]
            mean_iou = float(subset["iou"].mean())
            std_iou = float(subset["iou"].std(ddof=0))
            mean_dice = float(subset["dice"].mean())
            time_per_img = float(subset["time_s"].mean())
            mean_area = float(subset["crack_area_percent"].mean())
            if noise == "none":
                clean_means[denoise_name] = mean_iou
            param_val = "" if noise == "none" else DEGRADATION_LEVELS[noise][level]

            run_id = ""
            if log_enabled:
                run_id = log_run(
                    pipeline=config["name"],
                    stage="denoise_noise_ablation",
                    method=f"{denoise_name}_{noise}_{level}",
                    params=json.dumps({
                        "reference": config_file.as_posix(),
                        "denoise": denoise_name,
                        "noise": noise,
                        "level": level,
                        "parameter": param_val,
                        "scale": scale,
                        "seed_mixing": "SeedSequence(seed, crc32(image))",
                        "stages": stage_map[denoise_name],
                    }, sort_keys=True),
                    seed=None if noise == "none" else int(seed),
                    time_s=float(subset["time_s"].sum()),
                    split="dev",
                    metrics={
                        "mean_iou": mean_iou,
                        "std_iou": std_iou,
                        "mean_dice": mean_dice,
                        "time_per_image_s": time_per_img,
                        "mean_area_percent": mean_area,
                    },
                    author=author,
                    log_path=target_log,
                )
            summary_rows.append({
                "run_id": run_id,
                "noise": noise,
                "level": level,
                "parameter": param_val,
                "denoise": denoise_name,
                "stages": stage_map[denoise_name],
                "images": len(subset),
                "mean_iou": mean_iou,
                "std_iou": std_iou,
                "mean_dice": mean_dice,
                "time_per_image_s": time_per_img,
                "mean_area_percent": mean_area,
                "drop_vs_clean": clean_means[denoise_name] - mean_iou,
            })

    per_image.to_csv(out_dir / "denoise_noise_per_image.csv", index=False)
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_dir / "denoise_noise_summary.csv", index=False)
    return summary_df


def save_spectrum_and_ringing_figure(
    config_path: str | Path = DEFAULT_CONFIG,
    *,
    best_cutoff: float,
    output_path: str | Path = DEFAULT_FIGURES / "pipeline_b_spectrum_ringing_dev.png",
    manifest: str | Path | None = None,
    image_stem: str = SPECTRUM_IMAGE_STEM,
) -> Path:
    """Link spectrum_before_after.png to Pipeline B masks and show Ideal vs Butterworth."""
    import matplotlib.pyplot as plt

    config = load_config(config_path)
    defaults = config["defaults"]
    scale = float(defaults["data"]["working_scale"])
    dev_manifest = _ensure_dev_manifest(
        Path(manifest) if manifest is not None
        else Path(defaults["data"]["splits_dir"]) / "dev.txt"
    )
    pairs = read_split(dev_manifest)
    match = next(
        ((img, msk) for img, msk in pairs if Path(img).stem == image_stem),
        pairs[0],
    )
    gray = load_image(match[0], scale=scale)
    truth = load_mask(match[1], scale=scale)
    median_img = denoise(gray, "median", ksize=3)

    d0_match = spatial_sigma_to_cutoff(0.8)
    spatial_img = enhance(median_img, "gaussian", kernel_size=3, sigma=0.8)
    freq_gauss_match = frequency_low_pass_uint8(median_img, "gaussian", cutoff=d0_match)
    freq_gauss_best = frequency_low_pass_uint8(median_img, "gaussian", cutoff=best_cutoff)
    freq_ideal_best = frequency_low_pass_uint8(median_img, "ideal", cutoff=best_cutoff)
    freq_butter_best = frequency_low_pass_uint8(
        median_img, "butterworth", cutoff=best_cutoff, order=2
    )

    seg_params = {"block_size": 151, "c": 30}
    mask_spatial = segment(spatial_img, "adaptive_mean", **seg_params)
    mask_gauss = segment(freq_gauss_match, "adaptive_mean", **seg_params)
    mask_ideal = segment(freq_ideal_best, "adaptive_mean", **seg_params)
    mask_butter = segment(freq_butter_best, "adaptive_mean", **seg_params)

    spec_before = centred_spectrum(median_img)
    spec_after = centred_spectrum(freq_gauss_match)

    # Crop around the centre of the crack (longest dark diagonal run in 011) for ringing.
    ys, xs = np.where(truth > 0)
    cy = int(np.median(ys)) if len(ys) else gray.shape[0] // 2
    cx = int(np.median(xs)) if len(xs) else gray.shape[1] // 2
    half = 70
    y0 = max(0, min(gray.shape[0] - 2 * half, cy - half))
    x0 = max(0, min(gray.shape[1] - 2 * half, cx - half))
    crop = (slice(y0, y0 + 2 * half), slice(x0, x0 + 2 * half))

    fig, axes = plt.subplots(2, 4, figsize=(15, 7.5), constrained_layout=True)
    top_panels = [
        (gray, f"Dev {Path(match[0]).stem} (input)", "gray"),
        (spec_before, "Centred spectrum (before LPF)", "magma"),
        (spec_after, f"After Gaussian LPF (D0={d0_match:.3f})", "magma"),
        (mask_spatial, f"Spatial B mask (IoU {iou(mask_spatial, truth):.3f})", "gray"),
    ]
    for ax, (img_arr, title, cmap) in zip(axes[0], top_panels):
        if cmap == "gray" and img_arr.max() <= 1:
            ax.imshow(img_arr, cmap="gray", vmin=0, vmax=1)
        elif cmap == "gray":
            ax.imshow(img_arr, cmap="gray", vmin=0, vmax=255)
        else:
            ax.imshow(img_arr, cmap=cmap)
        ax.set_title(title, fontsize=9.5)
        ax.axis("off")

    bot_panels = [
        (mask_gauss, f"Freq Gauss D0={d0_match:.3f} (IoU {iou(mask_gauss, truth):.3f})", 1),
        (freq_ideal_best[crop], f"Ideal LPF zoom D0={best_cutoff:.3f}", 255),
        (mask_ideal[crop], f"Ideal mask zoom (IoU {iou(mask_ideal, truth):.3f})", 1),
        (mask_butter[crop],
         f"Butterworth mask zoom (IoU {iou(mask_butter, truth):.3f})", 1),
    ]
    # Also annotate Gaussian best-D0 IoU in subtitle of bottom-left if different.
    if abs(best_cutoff - d0_match) > 1e-6:
        bot_panels[0] = (
            segment(freq_gauss_best, "adaptive_mean", **seg_params),
            f"Freq Gauss D0={best_cutoff:.3f} "
            f"(IoU {iou(segment(freq_gauss_best, 'adaptive_mean', **seg_params), truth):.3f})",
            1,
        )
    for ax, (img_arr, title, vmax) in zip(axes[1], bot_panels):
        ax.imshow(img_arr, cmap="gray", vmin=0, vmax=vmax)
        ax.set_title(title, fontsize=9.5)
        ax.axis("off")

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=160)
    plt.close(figure := fig)
    _ = figure
    return destination


def save_denoise_comparison_figure(
    summary_df: pd.DataFrame,
    output_path: str | Path = DEFAULT_FIGURES / "denoise_noise_ablation_dev.png",
) -> Path:
    """Plot dev IoU across noise levels for each Pipeline B denoise choice."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), constrained_layout=True)
    labels = {
        "none": "None",
        "mean_3": "Mean 3x3",
        "median_3": "Median 3x3 (ref B)",
        "alpha_trimmed_3": "Alpha-trimmed 3x3",
    }
    titles = {
        "gaussian": "Gaussian noise (sigma = 5, 15, 25)",
        "salt_and_pepper": "Salt-and-pepper noise (1%, 5%, 10%)",
    }
    x_labels = ["clean", "low", "medium", "high"]
    clean = summary_df[summary_df["noise"] == "none"].set_index("denoise")["mean_iou"]

    for ax, noise in zip(axes, ABLATABLE_NOISES):
        sub = summary_df[summary_df["noise"] == noise]
        for denoise_name, _ in DENOISE_VARIANTS:
            ys = [float(clean[denoise_name])]
            d_sub = sub[sub["denoise"] == denoise_name]
            for level in ABLATABLE_LEVELS:
                ys.append(float(d_sub[d_sub["level"] == level]["mean_iou"].iloc[0]))
            ax.plot(x_labels, ys, marker="o", linewidth=2, label=labels[denoise_name])
        ax.set_title(titles[noise], fontsize=10)
        ax.set_ylabel("Mean dev IoU")
        ax.set_ylim(0.05, 0.63)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=160)
    plt.close(fig)
    return destination


def main() -> None:
    """CLI entry point for Issue #47 Pipeline B ablations."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--figures", type=Path, default=DEFAULT_FIGURES)
    parser.add_argument("--author", default="fatemahfathy")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, help="first N dev images only (not logged)")
    parser.add_argument("--skip-freq", action="store_true")
    parser.add_argument("--skip-denoise", action="store_true")
    args = parser.parse_args()

    if not args.skip_freq:
        freq_df = run_spatial_vs_frequency(
            args.config,
            args.output,
            author=args.author,
            workers=args.workers,
            limit=args.limit,
        )
        print("\n=== Spatial vs Frequency Smoothing (Pipeline B, dev) ===")
        for row in freq_df.to_dict(orient="records"):
            print(
                f"{row['setting']:28s}  IoU {row['mean_iou']:.4f} +- {row['std_iou']:.4f}  "
                f"Dice {row['mean_dice']:.4f}  {row['time_per_image_s']:.4f} s/img"
            )
        best_row = freq_df[freq_df["is_best_d0"]].iloc[0]
        fig_path = save_spectrum_and_ringing_figure(
            args.config,
            best_cutoff=float(best_row["cutoff_cycles_per_px"]),
            output_path=args.figures / "pipeline_b_spectrum_ringing_dev.png",
        )
        print(f"Saved {fig_path}")

    if not args.skip_denoise:
        den_df = run_denoise_noise_ablation(
            args.config,
            args.output,
            author=args.author,
            workers=args.workers,
            limit=args.limit,
        )
        print("\n=== Denoise Choice under Added Noise (Pipeline B, dev) ===")
        for row in den_df.to_dict(orient="records"):
            print(
                f"{row['noise']:15s} {row['level']:6s} {row['denoise']:16s}  "
                f"IoU {row['mean_iou']:.4f} +- {row['std_iou']:.4f}  "
                f"Dice {row['mean_dice']:.4f}  {row['time_per_image_s']:.4f} s/img"
            )
        fig_path = save_denoise_comparison_figure(
            den_df,
            output_path=args.figures / "denoise_noise_ablation_dev.png",
        )
        print(f"Saved {fig_path}")


if __name__ == "__main__":
    main()

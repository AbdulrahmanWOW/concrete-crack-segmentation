"""Development-set baselines and resolution/gray-level studies."""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

from src.data import discover_pairs, load_image, load_mask, make_split, read_split
from src.metrics import dice, iou, psnr


def trivial_baseline(gray: np.ndarray, threshold: int = 127) -> np.ndarray:
    """Threshold raw grayscale pixels; dark pixels are crack candidates."""
    if gray.dtype != np.uint8 or gray.ndim != 2:
        raise ValueError("Baseline input must be grayscale uint8")
    return (gray <= threshold).astype(np.uint8)


def simple_baseline(gray: np.ndarray) -> np.ndarray:
    """Apply inverted Otsu thresholding and one 3x3 morphological opening."""
    if gray.dtype != np.uint8 or gray.ndim != 2:
        raise ValueError("Baseline input must be grayscale uint8")
    _, mask = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    kernel = np.ones((3, 3), dtype=np.uint8)
    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    return (opened > 0).astype(np.uint8)


def _summary(values: list[float]) -> tuple[float, float, float, float]:
    """Return population mean/std and best/worst values."""
    return float(np.mean(values)), float(np.std(values)), max(values), min(values)


def _repo_path(path: str | Path) -> str:
    """Represent a path relative to the repository root when possible."""
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return Path(path).as_posix()


def evaluate_baselines(
    pairs: list[tuple[str, str]],
    output_csv: Path,
    size: tuple[int, int] | None = None,
    scale: float = 1.0,
) -> list[dict[str, str | float | int]]:
    """Evaluate both baselines, writing per-image and aggregate development metrics."""
    rows: list[dict[str, str | float | int]] = []
    working_size = size if size is not None else f"scale={scale}"
    per_method: dict[str, list[float]] = {"trivial_127": [], "otsu_open_3x3": []}
    for image_path, mask_path in pairs:
        gray = load_image(image_path, size=size, scale=scale)
        # Load the mask with the same size/scale as the image and never resize it to
        # fit: a shape mismatch means the pair is wrong (e.g. a rotated photo), and
        # stretching the mask would hide that and score a misaligned ground truth.
        truth = load_mask(mask_path, size=size, scale=scale)
        if gray.shape != truth.shape:
            raise ValueError(
                f"Image and mask shapes differ for {image_path}: "
                f"image {gray.shape}, mask {truth.shape}"
            )
        otsu_mask = cv2.threshold(
            gray, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU
        )[1]
        opened_mask = cv2.morphologyEx(
            otsu_mask, cv2.MORPH_OPEN, np.ones((3, 3), dtype=np.uint8)
        )
        for method, function in (
            ("trivial_127", trivial_baseline),
            ("otsu_open_3x3", simple_baseline),
        ):
            start = time.perf_counter()
            prediction = function(gray)
            elapsed = time.perf_counter() - start
            score = iou(prediction, truth)
            per_method[method].append(score)
            rows.append({
                "image": _repo_path(image_path),
                "method": method,
                "parameters": (
                    "threshold=127; dark-pixel inversion"
                    if method == "trivial_127"
                    else "Otsu inverse threshold; 3x3 rectangular opening"
                ) + f"; working_size={working_size}",
                "iou": score,
                "dice": dice(prediction, truth),
                "processing_time_seconds": elapsed,
                "split": "dev",
                "predicted_crack_area_fraction": float(np.mean(prediction)),
                "otsu_area_before_open_fraction": float(np.mean(otsu_mask)),
                "otsu_area_after_open_fraction": float(np.mean(opened_mask)),
            })

    for method, scores in per_method.items():
        mean, std, best, worst = _summary(scores)
        rows.append({
            "image": "__summary__",
            "method": method,
            "iou": mean,
            "dice": float("nan"),
            "processing_time_seconds": float("nan"),
            "split": "dev",
            "iou_std": std,
            "best_iou": best,
            "worst_iou": worst,
        })

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    columns = sorted({key for row in rows for key in row})
    with output_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def append_experiment_log(
    records: list[dict[str, str | float | int]],
    log_path: Path,
    split_seed: int,
) -> None:
    """Append baseline and study metrics through the shared experiment logger."""
    from src.evaluate import log_run

    for record in records:
        if record.get("image") == "__summary__":
            continue
        method = str(record.get("method", record.get("setting", "")))
        if "log_metrics" in record:
            metrics = dict(record["log_metrics"])
        else:
            metrics = {"iou": float(record["iou"])}
            if "psnr_db" in record:
                metrics["psnr_db"] = float(record["psnr_db"])
        log_run(
            pipeline=str(record.get("study", "baseline")),
            stage="segmentation",
            method=method,
            params=str(record.get("parameters", "")),
            seed=split_seed,
            time_s=float(record.get("processing_time_seconds", 0.0)),
            split="dev",
            metrics=metrics,
            author="HazemOraby",
            log_path=log_path,
        )


def save_image_studies(
    pair: tuple[str, str],
    output_dir: Path,
    factors: tuple[int, ...] = (1, 2, 4, 8),
    gray_levels: tuple[int, ...] = (256, 64, 16, 4),
) -> list[dict[str, str | float | int]]:
    """Save a compact figure with threshold IoU and image-quality study metrics."""
    image_path, mask_path = pair
    gray = load_image(image_path)
    truth = load_mask(mask_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, str | float | int]] = []
    panels: list[tuple[str, np.ndarray]] = [("source", gray), ("truth", truth * 255)]

    for factor in factors:
        if factor < 1:
            raise ValueError("Resolution reduction factors must be at least 1")
        start = time.perf_counter()
        height = max(1, gray.shape[0] // factor)
        width = max(1, gray.shape[1] // factor)
        reduced = cv2.resize(gray, (width, height), interpolation=cv2.INTER_AREA)
        restored = cv2.resize(reduced, (gray.shape[1], gray.shape[0]),
                              interpolation=cv2.INTER_NEAREST)
        prediction = trivial_baseline(restored)
        records.append({
            "image": _repo_path(image_path),
            "study": "resolution",
            "setting": f"1/{factor}",
            "parameters": (
                f"scale=1/{factor}; area+nearest; threshold=127; dark pixels"
            ),
            "width": width,
            "height": height,
            "iou": iou(prediction, truth),
            "processing_time_seconds": time.perf_counter() - start,
        })
        panels.append((f"resolution 1/{factor}", restored))

    for levels in gray_levels:
        start = time.perf_counter()
        quantized = _quantize(gray, levels)
        prediction = trivial_baseline(quantized)
        records.append({
            "image": _repo_path(image_path),
            "study": "gray_levels",
            "setting": levels,
            "parameters": f"gray_levels={levels}; threshold=127; dark pixels",
            "width": gray.shape[1],
            "height": gray.shape[0],
            "iou": iou(prediction, truth),
            "psnr_db": psnr(gray, quantized),
            "processing_time_seconds": time.perf_counter() - start,
        })
        panels.append((f"gray levels {levels}", quantized))

    tile_width = 640
    tile_height = 480
    tiles = []
    for label, panel in panels:
        thumbnail = cv2.resize(
            panel, (tile_width, tile_height), interpolation=cv2.INTER_AREA
        )
        tile = cv2.cvtColor(thumbnail, cv2.COLOR_GRAY2BGR)
        cv2.putText(tile, label, (12, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (0, 0, 255), 2, cv2.LINE_AA)
        tiles.append(tile)
    sheet = np.vstack((np.hstack(tiles[:5]), np.hstack(tiles[5:])))
    cv2.imwrite(str(output_dir / "study_comparison.jpg"), sheet,
                [cv2.IMWRITE_JPEG_QUALITY, 88])

    return records


def _quantize(gray: np.ndarray, levels: int) -> np.ndarray:
    """Reduce a uint8 image to ``levels`` gray levels by flooring to equal-width bins."""
    if levels < 2 or levels > 256:
        raise ValueError("Gray-level count must be in [2, 256]")
    step = 256.0 / levels
    quantized = np.floor(gray.astype(np.float64) / step) * step
    return np.clip(np.rint(quantized), 0, 255).astype(np.uint8)


def dev_resolution_gray_level_study(
    pairs: list[tuple[str, str]],
    factors: tuple[int, ...] = (1, 2, 4, 8),
    gray_levels: tuple[int, ...] = (256, 64, 16, 4),
) -> tuple[list[dict[str, str | float | int]], list[dict[str, str | float | int]]]:
    """Repeat the resolution and gray-level study on every development pair.

    Every image is loaded once at full resolution. For each reduction factor the
    image is shrunk with ``INTER_AREA`` and enlarged back with ``INTER_NEAREST``,
    then scored at full resolution against the full-resolution mask:

    - ``iou``: trivial threshold-127 baseline on the restored image.
    - ``mask_iou``: the ground-truth mask shrunk with ``INTER_NEAREST`` (as
      ``load_mask`` does at the working scale) and enlarged back, against the
      full-resolution mask. It measures how much crack geometry the scale itself
      destroys, independent of any segmentation method, so it bounds what a
      pipeline working at that scale can reach.

    For each gray-level count the image is quantized (as in ``save_image_studies``)
    and scored with threshold-127 IoU and PSNR against the 256-level image.

    Returns:
        ``(per_image_rows, summary_rows)``; see ``summarise_dev_study``.
    """
    per_image = dev_study_per_image(pairs, factors, gray_levels)
    return per_image, summarise_dev_study(per_image, factors, gray_levels)


def dev_study_per_image(
    pairs: list[tuple[str, str]],
    factors: tuple[int, ...] = (1, 2, 4, 8),
    gray_levels: tuple[int, ...] = (256, 64, 16, 4),
) -> list[dict[str, str | float | int]]:
    """Return one row per image and setting for ``dev_resolution_gray_level_study``.

    Kept separate so a long run can be split into chunks of pairs and the rows
    joined before ``summarise_dev_study``; the result is the same.
    """
    if not pairs:
        raise ValueError("Development split contains no pairs")
    per_image: list[dict[str, str | float | int]] = []
    for image_path, mask_path in pairs:
        gray = load_image(image_path)
        truth = load_mask(mask_path)
        if gray.shape != truth.shape:
            raise ValueError(
                f"Image and mask shapes differ for {image_path}: "
                f"image {gray.shape}, mask {truth.shape}"
            )
        full_size = (gray.shape[1], gray.shape[0])
        for factor in factors:
            if factor < 1:
                raise ValueError("Resolution reduction factors must be at least 1")
            start = time.perf_counter()
            reduced_size = (max(1, gray.shape[1] // factor), max(1, gray.shape[0] // factor))
            reduced = cv2.resize(gray, reduced_size, interpolation=cv2.INTER_AREA)
            restored = cv2.resize(reduced, full_size, interpolation=cv2.INTER_NEAREST)
            prediction = trivial_baseline(restored)
            elapsed = time.perf_counter() - start
            small_truth = cv2.resize(truth, reduced_size, interpolation=cv2.INTER_NEAREST)
            restored_truth = cv2.resize(small_truth, full_size,
                                        interpolation=cv2.INTER_NEAREST)
            per_image.append({
                "image": _repo_path(image_path),
                "study": "resolution",
                "setting": f"1/{factor}",
                "width": reduced_size[0],
                "height": reduced_size[1],
                "iou": iou(prediction, truth),
                "mask_iou": iou(restored_truth, truth),
                "processing_time_seconds": elapsed,
            })
        for levels in gray_levels:
            start = time.perf_counter()
            quantized = _quantize(gray, levels)
            prediction = trivial_baseline(quantized)
            elapsed = time.perf_counter() - start
            per_image.append({
                "image": _repo_path(image_path),
                "study": "gray_levels",
                "setting": levels,
                "width": gray.shape[1],
                "height": gray.shape[0],
                "iou": iou(prediction, truth),
                "psnr_db": psnr(gray, quantized),
                "processing_time_seconds": elapsed,
            })

    return per_image


def summarise_dev_study(
    per_image: list[dict[str, str | float | int]],
    factors: tuple[int, ...] = (1, 2, 4, 8),
    gray_levels: tuple[int, ...] = (256, 64, 16, 4),
) -> list[dict[str, str | float | int]]:
    """Summarise per-image study rows per setting.

    Each summary row holds the mean, population standard deviation, best and worst
    value of each metric, the mean processing time, and a ``log_metrics`` entry used
    by ``append_experiment_log``.
    """
    summary: list[dict[str, str | float | int]] = []
    settings = [("resolution", f"1/{factor}", ("iou", "mask_iou")) for factor in factors]
    settings += [("gray_levels", levels, ("iou", "psnr_db")) for levels in gray_levels]
    for study, setting, metric_names in settings:
        rows = [row for row in per_image
                if row["study"] == study and row["setting"] == setting]
        record: dict[str, str | float | int] = {
            "study": f"{study}_dev",
            "setting": setting,
            "n_images": len(rows),
            # Mean time per image for the reduce/threshold step (loading excluded).
            "processing_time_seconds": float(np.mean(
                [float(row["processing_time_seconds"]) for row in rows]
            )),
        }
        log_metrics = []
        for name in metric_names:
            values = [float(row[name]) for row in rows]
            if all(np.isinf(values)):
                # PSNR of the unchanged 256-level image is +inf for every image; the
                # spread is zero, and np.std(inf) would warn and return NaN.
                mean, std, best, worst = values[0], 0.0, values[0], values[0]
            else:
                mean, std, best, worst = _summary(values)
            record.update({
                f"mean_{name}": mean, f"std_{name}": std,
                f"best_{name}": best, f"worst_{name}": worst,
            })
            log_metrics.append((f"mean_{name}", mean))
        record["parameters"] = (
            f"scale={setting}; area down + nearest up; threshold=127; "
            f"n={len(rows)} dev images"
            if study == "resolution"
            else f"gray_levels={setting}; floor quantization; threshold=127; "
            f"n={len(rows)} dev images"
        )
        record["log_metrics"] = log_metrics
        summary.append(record)
    return summary


def _write_rows(path: Path, rows: list[dict[str, str | float | int]]) -> None:
    """Write dictionaries to CSV with the union of their keys as sorted columns."""
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = sorted({key for row in rows for key in row if key != "log_metrics"})
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def run_studies(
    pairs: list[tuple[str, str]],
    output_dir: Path,
    split_seed: int = 42,
    size: tuple[int, int] | None = None,
    scale: float = 1.0,
    study_only: bool = False,
    log_path: Path | None = None,
    dev_study: bool = True,
) -> list[dict[str, str | float | int]]:
    """Run the one-image figure, the dev-set resolution/gray study and the baselines."""
    if not pairs:
        raise ValueError("Development split contains no pairs")
    output_dir.mkdir(parents=True, exist_ok=True)
    study_rows = save_image_studies(pairs[0], output_dir / "image_study")
    if log_path is None:
        log_path = output_dir.parent / "log.csv"
    append_experiment_log(study_rows, log_path, split_seed)
    study_path = output_dir / "resolution_gray_level_study.csv"
    with study_path.open("w", newline="", encoding="utf-8") as stream:
        columns = sorted({key for row in study_rows for key in row})
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(study_rows)
    if dev_study:
        dev_rows, dev_summary = dev_resolution_gray_level_study(pairs)
        _write_rows(output_dir / "resolution_gray_level_dev_per_image.csv", dev_rows)
        _write_rows(output_dir / "resolution_gray_level_dev_summary.csv", dev_summary)
        append_experiment_log(dev_summary, log_path, split_seed)
        for row in dev_summary:
            print(
                f"{row['study']} {row['setting']}: "
                + ", ".join(f"{name}={value:.4f}" for name, value in row["log_metrics"])
            )
    if study_only:
        return study_rows

    baseline_rows = evaluate_baselines(
        pairs,
        output_dir / "baseline_per_image.csv",
        size=size,
        scale=scale,
    )
    append_experiment_log(baseline_rows, log_path, split_seed)
    return baseline_rows + study_rows


BASELINES = {"trivial_127": trivial_baseline, "otsu_open_3x3": simple_baseline}


def evaluate_split(
    split: str = "dev",
    *,
    final: bool = False,
    config_path: str | Path = "configs/default.yaml",
    manifest: str | Path | None = None,
    author: str | None = None,
    log: bool = True,
) -> dict[str, dict[str, object]]:
    """Score both baselines on a split with the pipelines' per-image format.

    Writes ``<results_dir>/pipelines/<baseline>_<split>_per_image.csv`` with the same
    columns as ``src.pipeline.run`` (image, iou, dice, crack_area_percent, time_s,
    decision), so the baselines and the pipelines can be read the same way. The test
    split is refused unless ``final=True``: it is used once, in the final evaluation
    (#50), exactly as ``python -m src.pipeline`` guards it.

    Args:
        split: ``"dev"`` or ``"test"``.
        final: must be True for the test split.
        config_path: shared settings (working scale, split folder, decision threshold).
        manifest: split file to read instead of ``<splits_dir>/<split>.txt`` (tests).
        author: experiment author for ``log_run``.
        log: append one ``log_run`` entry per baseline.

    Returns:
        ``{baseline: {"table": DataFrame, **summary}}``.
    """
    from src.evaluate import evaluate, log_run

    if split not in {"dev", "test"}:
        raise ValueError("split must be 'dev' or 'test'")
    if split == "test" and not final:
        raise ValueError(
            "the test split is used once, for the final evaluation: pass final=True"
        )
    config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    scale = float(config["data"]["working_scale"])
    threshold = float(config["decision"]["inspect_if_crack_area_percent_above"])
    manifest = Path(manifest or Path(config["data"]["splits_dir"]) / f"{split}.txt")
    pairs = read_split(manifest, data_root=Path.cwd())
    out_dir = Path(config["experiments"]["results_dir"]) / "pipelines"
    out_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, dict[str, object]] = {}
    for name, baseline in BASELINES.items():
        start = time.perf_counter()
        table, summary = evaluate(baseline, pairs, scale=scale)
        wall = time.perf_counter() - start
        table["decision"] = np.where(table["crack_area_percent"] > threshold,
                                     "inspect", "no action")
        table.to_csv(out_dir / f"{name}_{split}_per_image.csv", index=False)
        metrics = {
            "mean_iou": float(summary["mean"]),
            "std_iou": float(summary["std"]),
            "mean_dice": float(table["dice"].mean()),
            "time_per_image_s": float(table["time_s"].mean()),
            "wall_per_image_s": wall / len(table),
            "no_action_rate": float((table["decision"] == "no action").mean()),
        }
        if log:
            log_run(
                pipeline=name, stage="full", method=name,
                params=f"baseline={name}; scale={scale:g}", seed=config["split"]["seed"],
                time_s=wall, split=split, metrics=metrics, author=author,
                log_path=config["experiments"]["log_file"],
            )
        results[name] = {"table": table, **summary, **metrics}
    return results


def main() -> None:
    """Discover dataset pairs, load or create the split, and run dev-only studies."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--images", type=Path)
    parser.add_argument("--masks", type=Path)
    parser.add_argument("--split", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--test-frac", type=float)
    parser.add_argument("--width", type=int)
    parser.add_argument("--height", type=int)
    parser.add_argument("--scale", type=float)
    parser.add_argument("--study-only", action="store_true",
                        help="run the resolution/gray-level studies but not the baselines")
    parser.add_argument("--skip-dev-study", action="store_true",
                        help="skip the slow full-resolution study on every dev image")
    parser.add_argument("--evaluate", choices=("dev", "test"),
                        help="score both baselines on a split in the pipelines' "
                             "per-image format (test needs --final)")
    parser.add_argument("--final", action="store_true",
                        help="required for --evaluate test (the one final evaluation)")
    parser.add_argument("--author", help="experiment author (defaults to the local user)")
    args = parser.parse_args()
    if args.evaluate is not None:
        if args.evaluate == "test" and not args.final:
            parser.error("the test split is used once, for the final evaluation: add --final")
        results = evaluate_split(args.evaluate, final=args.final, config_path=args.config,
                                 author=args.author)
        for name, result in results.items():
            print(f"{name} on {args.evaluate} ({len(result['table'])} images): "
                  f"IoU {result['mean_iou']:.4f} +- {result['std_iou']:.4f}, "
                  f"best {result['best_image']} ({result['best']:.4f}), "
                  f"worst {result['worst_image']} ({result['worst']:.4f})")
        return
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    data_config = config["data"]
    split_config = config["split"]
    experiment_config = config["experiments"]
    images = args.images or Path(data_config["raw_images"])
    masks = args.masks or Path(data_config["raw_masks"])
    split_dir = Path(data_config["splits_dir"])
    split_path = args.split or split_dir / "dev.txt"
    output_dir = args.output_dir or Path(experiment_config["results_dir"])
    seed = split_config["seed"] if args.seed is None else args.seed
    test_frac = (
        split_config["test_fraction"] if args.test_frac is None else args.test_frac
    )
    scale = data_config["working_scale"] if args.scale is None else args.scale
    log_path = Path(experiment_config["log_file"])
    if (args.width is None) != (args.height is None):
        parser.error("--width and --height must be provided together")
    if args.width is not None and args.scale is not None:
        parser.error("Use either --width/--height or --scale")
    size = None if args.width is None else (args.width, args.height)
    if args.width is not None:
        scale = 1.0

    if split_path.is_file():
        pairs = read_split(split_path, data_root=Path.cwd())
    else:
        all_pairs = discover_pairs(images, masks)
        pairs, _ = make_split(
            all_pairs, split_dir, seed=seed, test_frac=test_frac
        )
    rows = run_studies(
        pairs,
        output_dir,
        split_seed=seed,
        size=size,
        scale=scale,
        study_only=args.study_only,
        log_path=log_path,
        dev_study=not args.skip_dev_study,
    )
    for row in rows:
        if row.get("image") == "__summary__":
            print(
                f"{row['method']}: mean IoU={row['iou']:.4f}, "
                f"std={row['iou_std']:.4f}, best={row['best_iou']:.4f}, "
                f"worst={row['worst_iou']:.4f}"
            )
    print(f"Development artifacts written to {output_dir}")


if __name__ == "__main__":
    main()

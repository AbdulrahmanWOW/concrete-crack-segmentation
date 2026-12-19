"""Lossless run-length compression for binary crack masks (spec 7 bonus).

Owner: Fatma (@fatemahfathy), Restoration and Frequency Engineer.

Encodes a 2-D binary ``{0, 1}`` mask in row-major order as a 9-byte big-endian header
``(height, width, first_bit)`` followed by LEB128 variable-length unsigned integers for
alternating run lengths. Runs of background zeros in sparse crack masks often span hundreds
to thousands of pixels, giving high lossless compression ratios while guaranteeing an exact
``np.array_equal`` round-trip.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import struct

import numpy as np
import pandas as pd

from src.data import load_image, load_mask, read_split
from src.pipeline import load_config, pipeline_from_config

_HEADER = struct.Struct(">IIB")
DEFAULT_CONFIG = Path("configs/final.yaml")
DEFAULT_OUT = Path("experiments/restoration_frequency")


def _validate_binary_mask(mask: np.ndarray) -> np.ndarray:
    """Validate a 2-D non-empty binary ``{0, 1}`` mask and return ``uint8``."""
    arr = np.asarray(mask)
    if arr.ndim != 2 or arr.size == 0:
        raise ValueError(f"Expected a non-empty 2-D mask, got shape {arr.shape}")
    if arr.dtype == np.bool_:
        return arr.astype(np.uint8)
    if not np.issubdtype(arr.dtype, np.integer):
        raise TypeError(f"Mask must have bool or integer dtype, got {arr.dtype}")
    if arr.min() < 0 or arr.max() > 1:
        raise ValueError("Mask values must be in {0, 1}")
    return arr.astype(np.uint8, copy=False)


def _encode_varints(values: np.ndarray) -> bytes:
    """Encode positive integers with unsigned LEB128 (7 payload bits per byte)."""
    buf = bytearray()
    for val in values.tolist():
        if val <= 0:
            raise ValueError(f"Run lengths must be positive, got {val}")
        while val >= 0x80:
            buf.append((val & 0x7F) | 0x80)
            val >>= 7
        buf.append(val)
    return bytes(buf)


def _decode_varints(data: bytes, offset: int) -> list[int]:
    """Decode unsigned LEB128 integers starting at ``offset``."""
    runs: list[int] = []
    val = 0
    shift = 0
    for byte in data[offset:]:
        val |= (byte & 0x7F) << shift
        if byte & 0x80:
            shift += 7
        else:
            if val <= 0:
                raise ValueError("Decoded non-positive run length")
            runs.append(val)
            val = 0
            shift = 0
    if shift != 0:
        raise ValueError("Truncated varint in compressed mask payload")
    return runs


def encode_rle(mask: np.ndarray) -> bytes:
    """Losslessly compress a 2-D binary ``{0, 1}`` mask with row-major RLE + varint."""
    binary = _validate_binary_mask(mask)
    height, width = binary.shape
    flat = np.ascontiguousarray(binary).ravel()
    first_bit = int(flat[0])
    changes = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    starts = np.concatenate(([0], changes))
    ends = np.concatenate((changes, [flat.size]))
    runs = ends - starts
    return _HEADER.pack(height, width, first_bit) + _encode_varints(runs)


def decode_rle(payload: bytes) -> np.ndarray:
    """Decompress a payload from :func:`encode_rle` back to a ``uint8`` ``{0, 1}`` mask."""
    if len(payload) <= _HEADER.size:
        raise ValueError("Compressed mask payload is too short")
    height, width, first_bit = _HEADER.unpack_from(payload, 0)
    if height == 0 or width == 0 or first_bit not in (0, 1):
        raise ValueError("Invalid compressed mask header")
    runs = _decode_varints(payload, _HEADER.size)
    if sum(runs) != height * width:
        raise ValueError(
            f"Run-length total {sum(runs)} does not match shape {(height, width)}"
        )
    values = (first_bit ^ (np.arange(len(runs), dtype=np.uint8) & 1)).astype(np.uint8)
    return np.repeat(values, runs).reshape((height, width))


def measure_dev_mask_compression(
    config_path: str | Path = DEFAULT_CONFIG,
    output_dir: str | Path = DEFAULT_OUT,
    *,
    manifest: str | Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Measure lossless RLE compression ratio on dev final-pipeline and ground-truth masks."""
    config = load_config(config_path)
    defaults = config["defaults"]
    dev_manifest = (
        Path(manifest) if manifest is not None
        else Path(defaults["data"]["splits_dir"]) / "dev.txt"
    )
    if dev_manifest.stem.lower() != "dev":
        raise ValueError(f"Mask compression study is dev-only; refusing {dev_manifest}")

    scale = float(defaults["data"]["working_scale"])
    pipeline = pipeline_from_config(config_path)
    pairs = read_split(dev_manifest)

    rows: list[dict[str, object]] = []
    for image_path, mask_path in pairs:
        gray = load_image(image_path, scale=scale)
        gt = load_mask(mask_path, scale=scale)
        pred = pipeline(gray)

        pred_bytes = encode_rle(pred)
        if not np.array_equal(decode_rle(pred_bytes), pred):
            raise AssertionError(f"Lossless RLE round-trip failed for {image_path}")
        gt_bytes = encode_rle(gt)
        if not np.array_equal(decode_rle(gt_bytes), gt):
            raise AssertionError(f"Lossless RLE round-trip failed for GT {mask_path}")

        raw_uint8 = int(pred.size)
        packed_1bit = (raw_uint8 + 7) // 8
        rows.append({
            "image": Path(image_path).stem,
            "height": int(pred.shape[0]),
            "width": int(pred.shape[1]),
            "raw_uint8_bytes": raw_uint8,
            "packed_1bit_bytes": packed_1bit,
            "pred_rle_bytes": len(pred_bytes),
            "pred_ratio_vs_uint8": raw_uint8 / len(pred_bytes),
            "pred_ratio_vs_1bit": packed_1bit / len(pred_bytes),
            "pred_area_percent": float(pred.mean() * 100.0),
            "gt_rle_bytes": len(gt_bytes),
            "gt_ratio_vs_uint8": raw_uint8 / len(gt_bytes),
            "gt_ratio_vs_1bit": packed_1bit / len(gt_bytes),
            "gt_area_percent": float(gt.mean() * 100.0),
        })

    per_image = pd.DataFrame(rows)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    per_image.to_csv(out_dir / "mask_compression_dev.csv", index=False)

    raw_total = int(per_image["raw_uint8_bytes"].sum())
    packed_total = int(per_image["packed_1bit_bytes"].sum())
    pred_total = int(per_image["pred_rle_bytes"].sum())
    gt_total = int(per_image["gt_rle_bytes"].sum())
    summary = pd.DataFrame([
        {
            "mask_source": "final_pipeline_pred",
            "images": len(per_image),
            "total_raw_uint8_bytes": raw_total,
            "total_packed_1bit_bytes": packed_total,
            "total_rle_bytes": pred_total,
            "mean_rle_bytes": float(per_image["pred_rle_bytes"].mean()),
            "overall_ratio_vs_uint8": raw_total / pred_total,
            "overall_ratio_vs_1bit": packed_total / pred_total,
            "mean_ratio_vs_uint8": float(per_image["pred_ratio_vs_uint8"].mean()),
            "mean_ratio_vs_1bit": float(per_image["pred_ratio_vs_1bit"].mean()),
            "min_rle_bytes": int(per_image["pred_rle_bytes"].min()),
            "max_rle_bytes": int(per_image["pred_rle_bytes"].max()),
        },
        {
            "mask_source": "ground_truth",
            "images": len(per_image),
            "total_raw_uint8_bytes": raw_total,
            "total_packed_1bit_bytes": packed_total,
            "total_rle_bytes": gt_total,
            "mean_rle_bytes": float(per_image["gt_rle_bytes"].mean()),
            "overall_ratio_vs_uint8": raw_total / gt_total,
            "overall_ratio_vs_1bit": packed_total / gt_total,
            "mean_ratio_vs_uint8": float(per_image["gt_ratio_vs_uint8"].mean()),
            "mean_ratio_vs_1bit": float(per_image["gt_ratio_vs_1bit"].mean()),
            "min_rle_bytes": int(per_image["gt_rle_bytes"].min()),
            "max_rle_bytes": int(per_image["gt_rle_bytes"].max()),
        },
    ])
    summary.to_csv(out_dir / "mask_compression_summary.csv", index=False)
    return per_image, summary


def main() -> None:
    """CLI entry point to measure dev mask compression ratio."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    _, summary = measure_dev_mask_compression(args.config, args.output)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()

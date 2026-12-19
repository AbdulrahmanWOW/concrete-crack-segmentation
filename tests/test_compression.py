"""Tests for lossless binary mask RLE compression."""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from src.compression import decode_rle, encode_rle, measure_dev_mask_compression


def test_rle_hand_worked_3x3_round_trip():
    # Row-major flatten of [[0,0,1],[1,0,0],[0,0,0]] gives runs [2, 2, 5] starting at 0.
    # Header is 9 bytes (3, 3, 0) + 3 single-byte varints = 12 bytes.
    mask = np.array([[0, 0, 1], [1, 0, 0], [0, 0, 0]], dtype=np.uint8)
    encoded = encode_rle(mask)
    assert len(encoded) == 12
    decoded = decode_rle(encoded)
    assert decoded.dtype == np.uint8
    assert np.array_equal(decoded, mask)


def test_rle_handles_all_zeros_all_ones_and_long_runs():
    empty = np.zeros((756, 1008), dtype=np.uint8)
    full = np.ones((756, 1008), dtype=np.uint8)
    enc_empty = encode_rle(empty)
    enc_full = encode_rle(full)
    # 756 * 1008 = 762,048 requires a 3-byte LEB128 varint -> 9 + 3 = 12 bytes.
    assert len(enc_empty) == 12
    assert len(enc_full) == 12
    assert np.array_equal(decode_rle(enc_empty), empty)
    assert np.array_equal(decode_rle(enc_full), full)


def test_rle_random_sparse_and_dense_masks():
    rng = np.random.default_rng(56)
    for prob in (0.01, 0.5, 0.99):
        mask = (rng.random((64, 95)) < prob).astype(np.uint8)
        assert np.array_equal(decode_rle(encode_rle(mask)), mask)
    bool_mask = rng.random((17, 23)) < 0.2
    assert np.array_equal(decode_rle(encode_rle(bool_mask)), bool_mask.astype(np.uint8))


def test_rle_rejects_invalid_inputs_and_payloads():
    with pytest.raises(ValueError):
        encode_rle(np.array([[0, 2]], dtype=np.uint8))
    with pytest.raises(ValueError):
        encode_rle(np.zeros((2, 2, 1), dtype=np.uint8))
    with pytest.raises(TypeError):
        encode_rle(np.zeros((2, 2), dtype=np.float32))
    with pytest.raises(ValueError):
        decode_rle(b"short")
    valid = encode_rle(np.array([[0, 1], [1, 0]], dtype=np.uint8))
    with pytest.raises(ValueError):
        decode_rle(valid[:-1])


def test_measure_dev_mask_compression_rejects_test_and_runs_on_dev(tmp_path: Path):
    bad = tmp_path / "test.txt"
    bad.write_text("a.jpg\tb.jpg\n", encoding="utf-8")
    with pytest.raises(ValueError, match="dev-only"):
        measure_dev_mask_compression("configs/final.yaml", tmp_path, manifest=bad)

    img_dir = tmp_path / "images"
    msk_dir = tmp_path / "masks"
    img_dir.mkdir()
    msk_dir.mkdir()
    img = np.full((160, 200, 3), 200, dtype=np.uint8)
    img[:, 97:103] = 30
    msk = np.zeros((160, 200), dtype=np.uint8)
    msk[:, 97:103] = 255
    cv2.imwrite(str(img_dir / "001.jpg"), img)
    cv2.imwrite(str(msk_dir / "001.jpg"), msk)

    manifest = tmp_path / "dev.txt"
    manifest.write_text(
        f"{(img_dir / '001.jpg').as_posix()}\t{(msk_dir / '001.jpg').as_posix()}\n",
        encoding="utf-8",
    )
    log = tmp_path / "log.csv"
    per_img, summary = measure_dev_mask_compression(
        "configs/final.yaml", tmp_path / "out", manifest=manifest, log_path=log
    )
    logged = pd.read_csv(log)
    assert set(logged["split"]) == {"dev"}
    assert len(logged) == 6  # two mask sources x three metrics
    assert len(per_img) == 1
    assert len(summary) == 2
    assert (tmp_path / "out" / "mask_compression_summary.csv").is_file()
    assert summary.loc[0, "overall_ratio_vs_uint8"] > 1.0

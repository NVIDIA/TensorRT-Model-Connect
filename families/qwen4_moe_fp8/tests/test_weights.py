# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import struct

import ml_dtypes
import numpy as np
import pytest

from families.qwen4_moe_fp8.weights import BlockWeight, Checkpoint, NgramTable


def _snapshot(path, tensors):
    filename = "model-00001-of-00001.safetensors"
    metadata = {}
    data = bytearray()
    for name, (value, dtype) in tensors.items():
        start = len(data)
        data.extend(value.tobytes())
        metadata[name] = {
            "shape": list(value.shape),
            "dtype": dtype,
            "data_offsets": [start, len(data)],
        }
    header = json.dumps(metadata).encode()
    (path / filename).write_bytes(struct.pack("<Q", len(header)) + header + data)
    (path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(tensors, filename)}), encoding="utf-8"
    )


def test_block_weights_keep_raw_fp8_and_scale_both_axes(tmp_path):
    weights = np.full((256, 256), 448, dtype=ml_dtypes.float8_e4m3fn)
    scales = np.array([[0.01, 0.1], [1, 256]], dtype=np.float32)
    _snapshot(tmp_path, {"w": (weights, "F8_E4M3"), "s": (scales, "F32")})
    with Checkpoint(tmp_path) as snapshot:
        block = BlockWeight(snapshot, "w", "s", (256, 256))
        np.testing.assert_array_equal(block.values, weights)
        np.testing.assert_array_equal(block.scales, scales)
        decoded = block.dequantize()
    expected = 448 * scales
    indices = np.array([0, 128])
    assert decoded.dtype == np.float32
    assert np.isfinite(decoded).all()
    np.testing.assert_array_equal(decoded[np.ix_(indices, indices)], expected)
    assert decoded[255, 255] > np.finfo(np.float16).max


@pytest.mark.parametrize("scale", [0, -1, np.inf, np.nan])
def test_block_weights_reject_invalid_inverse_scales(tmp_path, scale):
    weights = np.zeros((128, 128), dtype=ml_dtypes.float8_e4m3fn)
    _snapshot(tmp_path, {"w": (weights, "F8_E4M3"), "s": (np.array([[scale]], np.float32), "F32")})
    with Checkpoint(tmp_path) as snapshot, pytest.raises(ValueError, match="positive and finite"):
        BlockWeight(snapshot, "w", "s", (128, 128))


def test_block_weights_reject_both_nan_encodings(tmp_path):
    codes = np.zeros((128, 128), np.uint8)
    for nan_code in (0x7F, 0xFF):
        codes[0, 0] = nan_code
        _snapshot(
            tmp_path,
            {
                "w": (codes.view(ml_dtypes.float8_e4m3fn), "F8_E4M3"),
                "s": (np.ones((1, 1), np.float32), "F32"),
            },
        )
        with (
            Checkpoint(tmp_path) as snapshot,
            pytest.raises(ValueError, match="weights must be finite"),
        ):
            BlockWeight(snapshot, "w", "s", (128, 128))


def test_ngram_table_selects_before_dequantizing_and_preserves_row_order(tmp_path):
    name = "ngram"
    fp8 = ml_dtypes.float8_e4m3fn
    zeros = np.zeros((2, 128), dtype=fp8)
    first = zeros.copy()
    first[:, 0] = [2, 4]
    second = zeros.copy()
    second[:, 0] = [8, 16]
    _snapshot(
        tmp_path,
        {
            f"{name}.weight_scale": (np.array([0.25], dtype=ml_dtypes.bfloat16), "BF16"),
            f"{name}.shard_0.weight": (first, "F8_E4M3"),
            f"{name}.shard_1.weight": (second, "F8_E4M3"),
        },
    )
    with Checkpoint(tmp_path) as snapshot:
        table = NgramTable(snapshot, name, 2, 4, 128)
        rows = table.gather(np.array([[3, 0], [2, 3]], dtype=np.int64))
        with pytest.raises(ValueError, match="row index"):
            table.gather(np.array([-1]))
        with pytest.raises(ValueError, match="row index"):
            table.gather(np.array([4]))
    assert rows.dtype == np.float32
    assert rows.shape == (2, 2, 128)
    np.testing.assert_array_equal(rows[..., 0], [[4, 0.5], [2, 4]])


def test_checkpoint_rejects_duplicate_header_keys(tmp_path):
    filename = "model-00001-of-00001.safetensors"
    index = tmp_path / "model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": {"w": filename}}), encoding="utf-8")
    header = b'{"w":{"dtype":"I64","shape":[1],"data_offsets":[0,8]},"w":{}}'
    (tmp_path / filename).write_bytes(struct.pack("<Q", len(header)) + header + bytes(8))
    with Checkpoint(tmp_path) as snapshot, pytest.raises(ValueError, match="Duplicate JSON key"):
        snapshot.array("w")


def test_ngram_table_rejects_a_bf16_scale_that_can_overflow(tmp_path):
    scale = np.array([float.fromhex("0x1.24p119")], dtype=ml_dtypes.bfloat16)
    values = np.full((1, 128), 448, dtype=ml_dtypes.float8_e4m3fn)
    _snapshot(
        tmp_path,
        {
            "ngram.weight_scale": (scale, "BF16"),
            "ngram.shard_0.weight": (values, "F8_E4M3"),
        },
    )
    with Checkpoint(tmp_path) as snapshot, pytest.raises(ValueError, match="destination"):
        NgramTable(snapshot, "ngram", 1, 1, 128)


@pytest.mark.parametrize("code", [0x7F, 0xFF])
def test_ngram_table_rejects_packed_nan_bytes(tmp_path, code):
    values = np.zeros((1, 128), np.uint8)
    values[0, 0] = code
    _snapshot(
        tmp_path,
        {
            "ngram.weight_scale": (np.ones(1, dtype=ml_dtypes.bfloat16), "BF16"),
            "ngram.shard_0.weight": (values.view(ml_dtypes.float8_e4m3fn), "F8_E4M3"),
        },
    )
    with Checkpoint(tmp_path) as snapshot:
        table = NgramTable(snapshot, "ngram", 1, 1, 128)
        with pytest.raises(ValueError, match="weights must be finite"):
            table.gather(np.array([0]))


def test_checkpoint_rejects_overlapping_tensor_data(tmp_path):
    filename = "model-00001-of-00001.safetensors"
    index = tmp_path / "model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": {"w": filename, "x": filename}}), encoding="utf-8")
    metadata = dict.fromkeys(("w", "x"), {"dtype": "I64", "shape": [1], "data_offsets": [0, 8]})
    header = json.dumps(metadata).encode()
    (tmp_path / filename).write_bytes(struct.pack("<Q", len(header)) + header + bytes(8))
    with Checkpoint(tmp_path) as snapshot, pytest.raises(ValueError, match="contiguous"):
        snapshot.array("w")

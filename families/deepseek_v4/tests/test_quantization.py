# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for native MXFP4 and 128x128 block-FP8 quantization helpers."""

from __future__ import annotations

import ml_dtypes
import numpy as np
import pytest

from families.deepseek_v4.checkpoint import BlockFP8Weight
from families.deepseek_v4.quantization import (
    dequantize_block_fp8_numpy,
    dequantize_mxfp4_numpy,
    e2m1_byte_lut,
    e8m0_scale_lut,
    expand_block_scale_to_mxfp8,
    pack_u8_as_i32,
)


def test_e2m1_byte_lut_covers_all_256_nibble_pairs() -> None:
    lut = e2m1_byte_lut()
    assert lut.shape == (256, 2)
    expected = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]
    for byte in range(256):
        assert lut[byte, 0] == expected[byte & 0xF]
        assert lut[byte, 1] == expected[(byte >> 4) & 0xF]


def test_mxfp4_dequant_matches_transformers_fp8_dequantizer() -> None:
    torch = pytest.importorskip("torch")
    from transformers.integrations.finegrained_fp8 import Fp8Dequantize

    rng = np.random.default_rng(7)
    packed = rng.integers(0, 256, size=(2, 8, 64), dtype=np.uint8)
    scale = rng.integers(115, 138, size=(2, 8, 4), dtype=np.uint8)

    actual = dequantize_mxfp4_numpy(packed, scale)
    op = Fp8Dequantize(hf_quantizer=None)
    ref = (
        op._dequantize_one(
            torch.from_numpy(packed.view(np.int8)),
            torch.from_numpy(scale),
            output_dtype=torch.float32,
        )
        .numpy()
    )
    np.testing.assert_array_equal(actual, ref)


def test_block_fp8_expansion_to_mxfp8_is_bit_exact() -> None:
    rng = np.random.default_rng(13)
    raw_f32 = rng.standard_normal((256, 256)).astype(np.float32)
    w_u8 = raw_f32.astype(ml_dtypes.float8_e4m3fn).view(np.uint8)
    s_u8 = rng.integers(120, 134, size=(2, 2), dtype=np.uint8)
    block_w = BlockFP8Weight(weight=w_u8, scale=s_u8, block_size=(128, 128))

    ref = dequantize_block_fp8_numpy(block_w)
    mxfp8_scales = expand_block_scale_to_mxfp8(block_w)
    assert mxfp8_scales.shape == (256, 8)
    s_lut = e8m0_scale_lut()
    reconstructed = (
        w_u8.view(ml_dtypes.float8_e4m3fn).astype(np.float32).reshape(256, 8, 32)
        * s_lut[mxfp8_scales][:, :, None]
    ).reshape(256, 256)
    np.testing.assert_array_equal(reconstructed, ref)


def test_pack_u8_as_i32_preserves_high_bit_bytes() -> None:
    # Includes 0xFF and 0x80 in the MSB byte so signed int32 is negative.
    data = np.array([[0x00, 0x01, 0x7F, 0x80, 0xFE, 0xFF, 0xA5, 0xF0]], dtype=np.uint8)
    words = pack_u8_as_i32(data)
    assert words.dtype == np.int32 and words.shape == (1, 2)
    assert words[0, 0] < 0 and words[0, 1] < 0
    # Unpack with the exact int64 unsigned-conversion formula used in quantization.py.
    w64 = words.astype(np.int64)
    u64 = np.where(w64 < 0, w64 + (1 << 32), w64)
    divisors = np.array([1, 256, 65536, 16777216], dtype=np.int64)
    unpacked = ((u64[..., None] // divisors) % 256).astype(np.uint8).reshape(1, 8)
    np.testing.assert_array_equal(unpacked, data)


def test_rejects_e8m0_nan_scale_byte() -> None:
    packed = np.zeros((1, 4, 16), dtype=np.uint8)
    scale = np.full((1, 4, 1), 0xFF, dtype=np.uint8)
    with pytest.raises(ValueError, match="0xFF"):
        dequantize_mxfp4_numpy(packed, scale)

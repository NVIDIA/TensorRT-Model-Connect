# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Qwen3-Next FP8 weight storage from the published block-128 FP8 checkpoint.

The E4M3 checkpoint bytes and their BF16 inverse block scales are reused
unchanged. Activations keep the family's FP32 precision; only weight storage
changes.
"""

import numpy as np

FP8_BLOCK = 128
QUANTIZATIONS = ("fp8",)


def e4m3_values():
    """Return the FP32 value of every E4M3 (fn) byte; 0x7F and 0xFF are NaN."""
    codes = np.arange(256, dtype=np.int32)
    exponent = (codes >> 3) & 15
    mantissa = (codes & 7).astype(np.float32)
    magnitude = np.where(
        exponent == 0,
        mantissa / 8 * np.float32(2.0**-6),
        (1 + mantissa / 8) * np.exp2(exponent.astype(np.float32) - 7),
    ).astype(np.float32)
    values = np.where(codes & 128, -magnitude, magnitude).astype(np.float32)
    values[(codes & 127) == 127] = np.nan
    return values


def checkpoint_quantization(raw):
    """Return "fp8" for the published block-128 FP8 checkpoint, else None."""
    settings = raw.get("quantization_config")
    if settings is None:
        return None
    expected = {
        "quant_method": "fp8",
        "activation_scheme": "dynamic",
        "weight_block_size": [FP8_BLOCK, FP8_BLOCK],
    }
    for field, value in expected.items():
        if settings.get(field) != value:
            raise ValueError(
                f"unsupported Qwen3-Next quantization_config {field}: {settings.get(field)!r}"
            )
    return "fp8"


def resolve_quantization(requested, stored):
    """Match the requested build quantization with the checkpoint format."""
    requested = None if requested in (None, "none") else requested
    if requested is not None and requested not in QUANTIZATIONS:
        raise ValueError(f"Qwen3Next does not support quantization={requested!r}")
    if stored == "fp8" and requested != "fp8":
        raise ValueError(
            "this Qwen3-Next checkpoint stores FP8 weights; build it with --quantization fp8"
        )
    if requested == "fp8" and stored != "fp8":
        raise ValueError(
            "--quantization fp8 requires the published block-128 FP8 Qwen3-Next checkpoint"
        )
    return requested


def fp8_scale_blocks(scale, shape):
    """Validate a block-128 inverse scale against its [out, in] weight."""
    rows, columns = shape
    if rows % FP8_BLOCK or columns % FP8_BLOCK:
        raise ValueError("Qwen3-Next FP8 weights must tile into 128x128 blocks")
    expected = (rows // FP8_BLOCK, columns // FP8_BLOCK)
    if tuple(scale.shape) != expected:
        raise ValueError(f"Qwen3-Next FP8 scale shape {tuple(scale.shape)} != {expected}")
    scale = np.asarray(scale, np.float32)
    if not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("Qwen3-Next FP8 scales must be finite and positive")
    return scale


def check_fp8_codes(codes, name):
    if ((np.asarray(codes, np.uint8) & 127) == 127).any():
        raise ValueError(f"Qwen3-Next FP8 weight contains NaN codes: {name}")


def dequantize_fp8(codes, scale):
    """Exact FP32 values of one block-128 FP8 weight: E4M3 code times its block scale."""
    values = e4m3_values()[np.asarray(codes, np.uint8)]
    scale = fp8_scale_blocks(scale, values.shape)
    return values * np.repeat(np.repeat(scale, FP8_BLOCK, 0), FP8_BLOCK, 1)

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the AuraFlow denoiser.

``quantization="fp8"`` quantizes the FP32 checkpoint weights of the denoiser blocks while the
BF16 plan is built; no quantized weights are stored. The activation scales are static per
tensor: they were calibrated once offline with ``calibrate_fp8_scales.py`` (``max(abs(input))``
over all denoising steps and both guidance branches of real prompts, the statistic of ModelOpt's
max calibration) and are read from ``fp8_activation_scales.json`` (``amax / 448``) under the
model config key. Users do not run calibration.

FP8 (e4m3), per-tensor weight scale ``max(abs(weight)) / 448``::

    activation -> Quantize -> Dequantize -> MatMul
    FP8 weight -> Dequantize ------------^

Both Dequantize layers output BF16, so the matrix multiply writes BF16 as in the BF16 build.
A projection is named by the checkpoint module that reads its input: ``attn.to_q`` stands for
the fused query, key and value GEMM and ``ff.linear_1`` for the fused SwiGLU gate and value
GEMM. The feed-forward down projections (``ff.out_projection``) run FP8 in the single-stream
blocks only; in the four joint blocks they stay BF16. The attention output projections (an FP8
Quantize right after the fused attention does not build on TensorRT 11.5), the modulation
projections, the patch, text, time and output layers, the UMT5 encoder and the VAE decoder stay
unquantized.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import ml_dtypes
import numpy as np

FP8_E4M3_MAX = 448.0
ACTIVATION_SCALES_FILENAME = "fp8_activation_scales.json"
SUPPORTED = ("fp8",)
# Quantized projections of the joint (image and text stream) blocks.
JOINT_PROJECTIONS = (
    "attn.to_q",
    "attn.add_q_proj",
    "ff.linear_1",
    "ff_context.linear_1",
)
# Quantized projections of the single-stream blocks.
SINGLE_PROJECTIONS = ("attn.to_q", "ff.linear_1", "ff.out_projection")
# Joint-block down projections: calibrated, but BF16 (FP8 there raised LPIPS 0.052 to 0.062 for 1 to 2% speed).
CALIBRATED_ONLY = ("ff.out_projection", "ff_context.out_projection")
_MIN_SCALE = 1e-4 / FP8_E4M3_MAX


def scale_key(config: dict) -> str:
    width = config["attention_head_dim"] * config["num_attention_heads"]
    return f"aura_flow-h{width}-j{config['num_mmdit_layers']}-s{config['num_single_dit_layers']}"


def projection_names(joint_blocks: int, single_blocks: int) -> list[str]:
    return [
        f"joint_transformer_blocks.{block}.{name}"
        for block in range(joint_blocks)
        for name in JOINT_PROJECTIONS
    ] + [
        f"single_transformer_blocks.{block}.{name}"
        for block in range(single_blocks)
        for name in SINGLE_PROJECTIONS
    ]


def calibration_names(joint_blocks: int, single_blocks: int) -> list[str]:
    """Every projection input the calibration tool records: the recipe and ``CALIBRATED_ONLY``."""
    return projection_names(joint_blocks, single_blocks) + [
        f"joint_transformer_blocks.{block}.{name}"
        for block in range(joint_blocks)
        for name in CALIBRATED_ONLY
    ]


def load_activation_scales(key: str, path: Path | None = None) -> dict[str, float]:
    path = path or Path(__file__).with_name(ACTIVATION_SCALES_FILENAME)
    table = json.loads(path.read_text(encoding="utf-8"))
    if key not in table:
        raise NotImplementedError(
            f"no calibrated AuraFlow activation scales for {key!r}; available: {sorted(table)}. "
            "Run families/aura_flow/calibrate_fp8_scales.py for this model config."
        )
    return table[key]


def bf16_scale(value: float) -> float:
    return float(np.float32(value).astype(ml_dtypes.bfloat16))


def recipe(config: dict, path: Path | None = None) -> dict[str, float]:
    """Return the BF16-rounded activation scale of every quantized denoiser projection."""
    scales = load_activation_scales(scale_key(config), path)
    names = projection_names(config["num_mmdit_layers"], config["num_single_dit_layers"])
    missing = [name for name in names if scales.get(name) is None]
    if missing:
        raise ValueError(
            f"AuraFlow activation scales are missing for {len(missing)} projections, e.g. {missing[:3]}"
        )
    result = {}
    for name in names:
        value = float(scales[name])
        if not math.isfinite(value) or value <= 0:
            raise ValueError(
                f"AuraFlow activation scale of {name} must be finite and positive, got {value}"
            )
        result[name] = bf16_scale(max(value, _MIN_SCALE))
    return result


def quantize_fp8_weight(weight: np.ndarray) -> tuple[np.ndarray, float]:
    weight = np.asarray(weight, dtype=np.float32)
    amax = float(np.abs(weight).max()) if weight.size else 0.0
    if not math.isfinite(amax) or amax <= 0:
        raise ValueError("weight tensor has no finite positive amax to scale from")
    scale = bf16_scale(amax / FP8_E4M3_MAX)
    quantized = np.clip(weight / np.float32(scale), -FP8_E4M3_MAX, FP8_E4M3_MAX).astype(
        ml_dtypes.float8_e4m3fn
    )
    return quantized, scale

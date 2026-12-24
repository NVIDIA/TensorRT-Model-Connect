# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the GLM-Image DiT denoiser.

``quantization="fp8"`` quantizes the BF16 weights of the denoiser blocks while the plan is
built; no quantized weights are stored. The activation scales are static per tensor: they
were calibrated once offline with ``calibrate_fp8_scales.py`` (``max(abs(input))`` over all
denoising steps and both guidance branches of real prompts, the statistic of ModelOpt's max
calibration) and are read from ``fp8_activation_scales.json`` (``amax / 448``) under the
model config key. Users do not run calibration.

FP8 (e4m3), per-tensor weight scale ``max(abs(weight)) / 448``::

    activation -> Quantize -> Dequantize -> MatMul (+ bias)
    FP8 weight -> Dequantize ------------^

Both Dequantize layers output BF16, so the matrix multiply writes BF16 as in the BF16 build.
The AR prior-token model, the glyph encoder, the VAE, the input and condition projections,
the AdaLN modulation, the attention output projections and the output layer stay BF16.
"""

from __future__ import annotations

import json
from pathlib import Path

import ml_dtypes
import numpy as np

FP8_E4M3_MAX = 448.0
ACTIVATION_SCALES_FILENAME = "fp8_activation_scales.json"
# Projections of every DiT block that run as FP8 GEMMs (suffixes of the checkpoint names).
# The feed-forward is shared by the image and glyph streams: one weight, one input scale.
BLOCK_PROJECTIONS = (
    "attn1.to_q",
    "attn1.to_k",
    "attn1.to_v",
    "ff.net.0.proj",
    "ff.net.2",
)
_MIN_SCALE = 1e-4 / FP8_E4M3_MAX


def scale_key(num_layers: int, inner_dim: int) -> str:
    """Key of one denoiser config in the activation-scale file."""
    return f"glm_image-h{inner_dim}-l{num_layers}"


def projection_names(num_layers: int) -> list[str]:
    """Checkpoint names (without ``.weight``) of every quantized projection."""
    return [
        f"transformer_blocks.{block}.{name}"
        for block in range(num_layers)
        for name in BLOCK_PROJECTIONS
    ]


def load_activation_scales(key: str, path: Path | None = None) -> dict[str, float]:
    """Return the calibrated ``amax / 448`` of every projection input of one model config."""
    path = path or Path(__file__).with_name(ACTIVATION_SCALES_FILENAME)
    table = json.loads(path.read_text(encoding="utf-8"))
    if key not in table:
        raise NotImplementedError(
            f"no calibrated GLM-Image activation scales for {key!r}; available: {sorted(table)}. "
            "Run calibrate_fp8_scales.py for this model."
        )
    return table[key]


def recipe(num_layers: int, inner_dim: int, path: Path | None = None) -> dict[str, float]:
    """Map every quantized projection to its BF16-rounded activation scale."""
    scales = load_activation_scales(scale_key(num_layers, inner_dim), path)
    names = projection_names(num_layers)
    missing = [name for name in names if scales.get(name) is None]
    if missing:
        raise ValueError(
            f"GLM-Image activation scales are missing for {len(missing)} projections, "
            f"e.g. {missing[:3]}"
        )
    result = {}
    for name in names:
        value = float(scales[name])
        if not np.isfinite(value) or value <= 0:
            raise ValueError(
                f"GLM-Image activation scale of {name} must be finite and positive, got {value}"
            )
        result[name] = bf16_scale(max(value, _MIN_SCALE))
    return result


def bf16_scale(value: float) -> float:
    """``value`` rounded to BF16, the type of every Quantize and Dequantize scale in the plan."""
    return float(np.float32(value).astype(ml_dtypes.bfloat16))


def quantize_fp8_weight(weight: np.ndarray) -> tuple[np.ndarray, float]:
    """Return the e4m3 weight and its BF16 scale (``max(abs(weight)) / 448``)."""
    weight = np.asarray(weight, dtype=np.float32)
    amax = float(np.abs(weight).max()) if weight.size else 0.0
    if not np.isfinite(amax) or amax <= 0:
        raise ValueError("weight tensor has no finite positive amax to scale from")
    scale = bf16_scale(amax / FP8_E4M3_MAX)
    quantized = np.clip(weight / np.float32(scale), -FP8_E4M3_MAX, FP8_E4M3_MAX).astype(
        ml_dtypes.float8_e4m3fn
    )
    return quantized, scale

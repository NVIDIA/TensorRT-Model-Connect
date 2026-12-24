# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the JoyImage denoiser.

No FP8 or NVFP4 export of the checkpoint is published, so ``quantization="fp8"`` quantizes
the BF16 weights of the double-stream blocks while the denoiser plan is built; no quantized
weights are stored. The activation scales are static per tensor: they were calibrated once
offline with ``calibrate_fp8_scales.py`` (``max(abs(input))`` over all 40 steps and both
guidance branches of real edits, the statistic of ModelOpt's max calibration) and are read
from ``fp8_activation_scales.json`` (``amax / 448``) under the model config key. Users do not
run calibration.

FP8 (e4m3), weight scale ``max(abs(weight)) / 448``::

    activation -> Quantize -> Dequantize -> MatMul (+ bias)
    FP8 weight -> Dequantize ------------^

Both Dequantize layers output BF16, so the matrix multiply writes BF16 as in the BF16 build.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np


FP8_E4M3_MAX = 448.0
ACTIVATION_SCALES_FILENAME = "fp8_activation_scales.json"
SUPPORTED = ("fp8",)
# Every projection of a double-stream block, as named in the checkpoint. The calibration
# records all of them; ``FP8_PROJECTIONS`` is the subset the FP8 build quantizes.
PROJECTIONS = (
    "attn.img_attn_qkv",
    "attn.img_attn_proj",
    "attn.txt_attn_qkv",
    "attn.txt_attn_proj",
    "img_mlp.net.0.proj",
    "img_mlp.net.2",
    "txt_mlp.net.0.proj",
    "txt_mlp.net.2",
)
# The attention output projections stay BF16: TensorRT 11.5 cannot build an FP8 Quantize
# right after the fused attention.
FP8_PROJECTIONS = (
    "attn.img_attn_qkv",
    "attn.txt_attn_qkv",
    "img_mlp.net.0.proj",
    "img_mlp.net.2",
    "txt_mlp.net.0.proj",
    "txt_mlp.net.2",
)


def scale_key(config) -> str:
    """Key of one model config in the activation-scale file."""
    return f"joyimage-h{config.hidden}-l{config.layers}-i{config.mlp_dim}"


def projection_names(layers: int, projections: tuple[str, ...] = PROJECTIONS) -> list[str]:
    """Checkpoint module names of the listed projections in every block."""
    return [f"double_blocks.{block}.{name}" for block in range(layers) for name in projections]


def load_activation_scales(config, path: Path | None = None) -> dict[str, float]:
    """Return the calibrated ``amax / 448`` of every FP8 projection input of one model config."""
    path = path or Path(__file__).with_name(ACTIVATION_SCALES_FILENAME)
    key = scale_key(config)
    table = json.loads(path.read_text(encoding="utf-8"))
    if key not in table:
        raise NotImplementedError(
            f"no calibrated JoyImage activation scales for {key!r}; available: {sorted(table)}. "
            "Run calibrate_fp8_scales.py for this model."
        )
    scales = {}
    for name in projection_names(config.layers, FP8_PROJECTIONS):
        value = table[key].get(name)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value <= 0
        ):
            raise ValueError(f"JoyImage FP8 activation scale for {name} is missing or invalid")
        scales[name] = float(value)
    return scales


def quantize_fp8_weight(weight: np.ndarray) -> tuple[np.ndarray, float]:
    """Return the e4m3 ``[out, in]`` weight and its scale ``max(abs(weight)) / 448``."""
    import ml_dtypes

    values = np.asarray(weight, dtype=np.float32)
    amax = float(np.max(np.abs(values)))
    if not math.isfinite(amax) or amax <= 0:
        raise ValueError("FP8 weight must have a positive finite absolute maximum")
    scale = amax / FP8_E4M3_MAX
    quantized = np.clip(values / np.float32(scale), -FP8_E4M3_MAX, FP8_E4M3_MAX)
    return np.ascontiguousarray(quantized.astype(ml_dtypes.float8_e4m3fn)), scale

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 and NVFP4 self-quantization of the LongCat denoiser.

``quantization="fp8"`` quantizes the BF16 weights of the denoiser blocks while the plan is
built; no quantized weights are stored. The activation scales are static per tensor: they
were calibrated once offline with ``calibrate_fp8_scales.py`` (``max(abs(input))`` over all
denoising steps, both guidance branches, of real image edits; the statistic of ModelOpt's max
calibration) and are read from ``fp8_activation_scales.json`` (``amax / 448``) under the
model config key. Users do not run calibration.

FP8 (e4m3), per-tensor weight scale ``max(abs(weight)) / 448``::

    activation -> Quantize -> Dequantize -> MatMul (+ bias)
    FP8 weight -> Dequantize ------------^

Both Dequantize layers output BF16, so the matrix multiply writes BF16 as in the BF16 build.
The conditioning encoders, the time, image and text input projections, the modulation
projections, the output layer and the VAE stay BF16.

``quantization="nvfp4"`` keeps this FP8 recipe and runs ``proj_mlp`` of the single-stream
blocks as NVFP4: E2M1 weights with one e4m3 scale per 16 inputs and
``weight_scale_2 = amax / (6 x 448)``; the activation is block-quantized at run time
(``add_dynamic_quantize``, block 16) with a static global scale equal to the FP8 activation
scale divided by 6.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import ml_dtypes
import numpy as np


FP8_E4M3_MAX = 448.0
E2M1_MAX = 6.0
NVFP4_BLOCK_SIZE = 16
ACTIVATION_SCALES_FILENAME = "fp8_activation_scales.json"
SUPPORTED = ("fp8", "nvfp4")
# Projections of the ten dual-stream blocks (image and text streams).
DUAL_PROJECTIONS = (
    "attn.to_q",
    "attn.to_k",
    "attn.to_v",
    "attn.add_q_proj",
    "attn.add_k_proj",
    "attn.add_v_proj",
    "ff.net.0.proj",
    "ff.net.2",
    "ff_context.net.0.proj",
    "ff_context.net.2",
)
# Projections of the twenty single-stream blocks.
SINGLE_PROJECTIONS = ("attn.to_q", "attn.to_k", "attn.to_v", "proj_mlp", "proj_out")
# ``proj_out`` of a single-stream block reads ``concat([attention, feed-forward])``; only the
# feed-forward columns (from this offset on) run FP8, the attention columns stay BF16.
INPUT_COLUMN_OFFSETS = {"proj_out": 3072}
_MIN_SCALE = 1e-4 / FP8_E4M3_MAX


def scale_key(config: dict) -> str:
    """Key of one denoiser config in the activation-scale file."""
    hidden = config["attention_head_dim"] * config["num_attention_heads"]
    return f"longcat_image-h{hidden}-d{config['num_layers']}-s{config['num_single_layers']}"


def projection_names(dual_blocks: int, single_blocks: int) -> list[str]:
    """Checkpoint names (without ``.weight``) of every quantized projection."""
    return [
        f"transformer_blocks.{block}.{name}"
        for block in range(dual_blocks)
        for name in DUAL_PROJECTIONS
    ] + [
        f"single_transformer_blocks.{block}.{name}"
        for block in range(single_blocks)
        for name in SINGLE_PROJECTIONS
    ]


def load_activation_scales(key: str, path: Path | None = None) -> dict[str, float]:
    """Return the calibrated ``amax / 448`` of every projection input of one model config."""
    path = path or Path(__file__).with_name(ACTIVATION_SCALES_FILENAME)
    table = json.loads(path.read_text(encoding="utf-8"))
    if key not in table:
        raise NotImplementedError(
            f"no calibrated LongCat activation scales for {key!r}; available: {sorted(table)}. "
            "Run calibrate_fp8_scales.py for this model."
        )
    return table[key]


def recipe(config: dict, path: Path | None = None) -> dict[str, float]:
    """Map every quantized projection to its BF16-rounded activation scale."""
    scales = load_activation_scales(scale_key(config), path)
    names = projection_names(config["num_layers"], config["num_single_layers"])
    missing = [name for name in names if scales.get(name) is None]
    if missing:
        raise ValueError(
            f"LongCat activation scales are missing for {len(missing)} projections, e.g. {missing[:3]}"
        )
    result = {}
    for name in names:
        value = float(scales[name])
        if not np.isfinite(value) or value <= 0:
            raise ValueError(
                f"LongCat activation scale of {name} must be finite and positive, got {value}"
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


# Projections that run as NVFP4 in ``quantization="nvfp4"`` (suffixes of the checkpoint names);
# the rest of the FP8 recipe stays FP8.
NVFP4_PROJECTIONS = ("proj_mlp",)
_MIDPOINTS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
# A value exactly on a midpoint goes to the neighbour with an even code.
_MIDPOINT_ROUNDS_UP = (False, True, False, True, False, True, False)


def nvfp4_names(names) -> set[str]:
    """The names of ``names`` that run as NVFP4."""
    return {name for name in names if name.rsplit(".", 1)[-1] in NVFP4_PROJECTIONS}


def _e2m1_codes(scaled):
    """Sign-magnitude E2M1 codes (0..15) of already block-scaled values."""
    import torch

    magnitude = scaled.abs()
    code = torch.zeros(scaled.shape, dtype=torch.uint8, device=scaled.device)
    for midpoint, up in zip(_MIDPOINTS, _MIDPOINT_ROUNDS_UP, strict=True):
        code += (magnitude >= midpoint if up else magnitude > midpoint).to(torch.uint8)
    return code | ((scaled < 0).to(torch.uint8) << 3)


def quantize_nvfp4_weight(weight) -> tuple[np.ndarray, np.ndarray, float]:
    """Quantize one ``[out, in]`` weight to NVFP4.

    Returns the packed E2M1 bytes ``[out, in / 2]`` (first value in the low nibble), the e4m3
    block-scale bytes ``[out, in / 16]`` and ``weight_scale_2 = amax / (6 x 448)``.
    """
    import torch

    tensor = torch.as_tensor(np.asarray(weight, dtype=np.float32))
    out_features, in_features = tensor.shape
    if in_features % NVFP4_BLOCK_SIZE:
        raise ValueError(
            f"NVFP4 needs an input width divisible by {NVFP4_BLOCK_SIZE}, got {in_features}"
        )
    amax = float(tensor.abs().max())
    if not math.isfinite(amax) or amax <= 0:
        raise ValueError("weight tensor has no finite positive amax to scale from")
    weight_scale_2 = float(np.float32(amax) * np.float32(1.0 / (E2M1_MAX * FP8_E4M3_MAX)))
    blocks = tensor.reshape(out_features, in_features // NVFP4_BLOCK_SIZE, NVFP4_BLOCK_SIZE)
    block_scale = (blocks.abs().amax(-1) / E2M1_MAX / weight_scale_2).clamp_(max=FP8_E4M3_MAX)
    scale_float = block_scale.to(torch.float8_e4m3fn).float()
    scale_float = torch.where(scale_float == 0, torch.ones_like(scale_float), scale_float)
    code = _e2m1_codes(blocks / (scale_float.unsqueeze(-1) * weight_scale_2)).reshape(
        out_features, in_features
    )
    packed = (code[:, 0::2] | (code[:, 1::2] << 4)).contiguous().numpy()
    scales = scale_float.to(torch.float8_e4m3fn).view(torch.uint8).numpy()
    return np.ascontiguousarray(packed), np.ascontiguousarray(scales), weight_scale_2

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the Cosmos Predict2 denoiser (bf16 builds).

``quantization="fp8"`` quantizes the bf16 weights of the transformer blocks
at build time; no quantized weights are stored. The activation scales are static per
tensor; they were calibrated once offline with ``calibrate_fp8_scales.py``
(``max(abs(input))`` over every denoising step of real images and prompts at the build
profile, the statistic of ModelOpt's max calibration) and are read from
``fp8_activation_scales.json`` (``amax / 448``) under the model config key. Users do not
run calibration.

Recipe (no published FP8 checkpoint of this model; public video DiT recipes, the
LTX-Video feed-forward recipe of this repository): the projections listed in
``PROJECTIONS`` of every transformer block.

FP8 (e4m3), weight scale ``max(abs(weight)) / 448``::

    activation -> Quantize -> Dequantize -> MatMul
    FP8 weight -> Dequantize ------------^

Both Dequantize ops output bf16, so the matrix multiply writes bf16 as in the bf16 build.
The text encoder, the video encoder and decoder, the patch embedding, the time embedding,
the adaptive norms and the final layer stay bf16. NVFP4 of the same projections was
measured and not kept: no clear speed gain over FP8 (1%) and about 2.3x the FP8 error of the E2E videos.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


FP8_E4M3_MAX = 448.0
ACTIVATION_SCALES_FILENAME = "fp8_activation_scales.json"
SUPPORTED = ("fp8",)
# The feed-forward of every block (up and down projection, 2 x 16.8M weights of 69M per
# block). The attention projections stay bf16: their inputs carry outliers (the self-attention
# query input of the last block reaches 27x the median maximum), quantizing q, k and v too
# made the 2-step videos clearly worse (LPIPS against fp32 0.08 instead of 0.05), and the
# attention output projections cannot follow the fused attention in FP8 with TensorRT 11.5.
PROJECTIONS = ("ff.net.0.proj", "ff.net.2")
_MIN_SCALE = 1e-4 / FP8_E4M3_MAX


def scale_key(config) -> str:
    """Key of one model config in the activation-scale file."""
    hidden = config.attention_head_dim * config.num_attention_heads
    return f"cosmos2_video-h{hidden}-l{config.num_layers}-i{int(hidden * config.mlp_ratio)}"


def projection_names(num_layers: int) -> list[str]:
    """Module names (relative to the transformer) of every quantized projection."""
    return [
        f"transformer_blocks.{block}.{name}" for block in range(num_layers) for name in PROJECTIONS
    ]


def load_activation_scales(key: str, path: Path | None = None) -> dict[str, float]:
    """Return the calibrated ``amax / 448`` of every projection input of one model config."""
    path = path or Path(__file__).with_name(ACTIVATION_SCALES_FILENAME)
    table = json.loads(path.read_text(encoding="utf-8"))
    if key not in table:
        raise NotImplementedError(
            f"no calibrated Cosmos Predict2 activation scales for {key!r}; available: {sorted(table)}. "
            "Run calibrate_fp8_scales.py for this model."
        )
    return table[key]


def _bf16(value: float) -> torch.Tensor:
    """``value`` as a bf16 scalar, the type of every Dequantize scale in the engine."""
    return torch.tensor(float(value), dtype=torch.float32).to(torch.bfloat16)


def quantize_fp8_weight(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the e4m3 weight and its bf16 scale (``max(abs(weight)) / 448``)."""
    weight = weight.detach().float()
    amax = float(weight.abs().max())
    if not torch.isfinite(torch.tensor(amax)) or amax <= 0:
        raise ValueError("weight tensor has no finite positive amax to scale from")
    scale = _bf16(amax / FP8_E4M3_MAX)
    packed = (weight / scale.float()).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    return packed, scale


@torch.library.custom_op("cosmos2_video::fp8_quantize_dequantize", mutates_args=())
def fp8_quantize_dequantize(tensor: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    scaled = (tensor.float() / scale.float()).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX)
    return (scaled.to(torch.float8_e4m3fn).float() * scale.float()).to(tensor.dtype)


@fp8_quantize_dequantize.register_fake
def _(tensor, scale):
    return torch.empty_like(tensor)


@torch.library.custom_op("cosmos2_video::fp8_dequantize", mutates_args=())
def fp8_dequantize(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return (weight.float() * scale.float()).to(scale.dtype)


@fp8_dequantize.register_fake
def _(weight, scale):
    return torch.empty(weight.shape, dtype=scale.dtype, device=weight.device)


def onnx_translations() -> dict:
    """ONNX lowering of the custom ops (QuantizeLinear / DequantizeLinear)."""
    from onnxscript import FLOAT8E4M3FN
    from onnxscript import opset23 as op

    def quantize_dequantize(tensor, scale):
        quantized = op.QuantizeLinear(tensor, scale, output_dtype=FLOAT8E4M3FN.dtype)
        return op.DequantizeLinear(quantized, scale)

    def dequantize(weight, scale):
        return op.DequantizeLinear(weight, scale)

    return {
        torch.ops.cosmos2_video.fp8_quantize_dequantize.default: quantize_dequantize,
        torch.ops.cosmos2_video.fp8_dequantize.default: dequantize,
    }


class Fp8Linear(nn.Module):
    """``nn.Linear`` without bias whose input and weight go through FP8 Q/DQ."""

    def __init__(self, linear: nn.Linear, activation_amax: float) -> None:
        super().__init__()
        weight, weight_scale = quantize_fp8_weight(linear.weight)
        self.register_buffer("weight", weight)
        self.register_buffer("weight_scale", weight_scale)
        self.register_buffer("input_scale", _bf16(max(activation_amax / FP8_E4M3_MAX, _MIN_SCALE)))

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        hidden = fp8_quantize_dequantize(hidden, self.input_scale)
        return F.linear(hidden, fp8_dequantize(self.weight, self.weight_scale))


def apply(blocks: nn.ModuleList, scales: dict[str, float], quantization: str) -> int:
    """Replace the listed projections of ``blocks`` with FP8 ones; return how many."""
    if quantization not in SUPPORTED:
        raise ValueError(
            f"Cosmos Predict2 quantization must be one of {SUPPORTED}, got {quantization!r}"
        )
    names = projection_names(len(blocks))
    missing = [name for name in names if scales.get(name) is None]
    if missing:
        raise ValueError(
            f"Cosmos Predict2 activation scales are missing for {len(missing)} projections, "
            f"e.g. {missing[:3]}"
        )
    count = 0
    for name in names:
        _, block, path = name.split(".", 2)
        owner_path, _, leaf = path.rpartition(".")
        parent = blocks[int(block)].get_submodule(owner_path)
        linear = parent.get_submodule(leaf)
        if not isinstance(linear, nn.Linear) or linear.bias is not None:
            raise TypeError(f"{name} is not a linear layer without bias")
        amax = float(scales[name]) * FP8_E4M3_MAX
        quantized = Fp8Linear(linear, amax)
        count += 1
        if leaf.isdigit():
            parent[int(leaf)] = quantized
        else:
            setattr(parent, leaf, quantized)
    return count

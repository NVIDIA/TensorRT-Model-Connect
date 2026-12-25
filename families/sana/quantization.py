# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the Sana DiT projections.

No ModelOpt FP8 or NVFP4 export of this checkpoint is published, so
``quantization="fp8"`` quantizes the original BF16 weights while the engine
is built. FP8 weights are never stored.

Recipe (W8A8, per-tensor scales, ``RECIPE``): the listed projections of all
transformer blocks. The weight scale is ``amax / 448`` of the checkpoint
weight; the input scale is static, calibrated once offline by
``calibrate_fp8_scales.py`` (``max(abs(input)) / 448`` over real denoising
steps, the ModelOpt ``FP8_DEFAULT_CFG`` max statistic) and read from
``fp8_activation_scales.json``. Users do not run calibration; an unknown
checkpoint raises. A projection whose scale is ``null`` keeps the build
precision. Each quantized projection is exported as::

    activation -> Quantize -> Dequantize(bf16) -> MatMul / 1x1 Conv (bf16)
    weight     -> Quantize -> Dequantize(bf16) -----^

TensorRT folds the weight Quantize into FP8 weights in the plan.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

FP8_E4M3_MAX = 448.0
# Smallest weight scale: an all-zero weight never gets scale 0.
WEIGHT_SCALE_FLOOR = 2.0**-24
ACTIVATION_SCALES_FILENAME = "fp8_activation_scales.json"
QUANTIZATIONS = ("fp8",)
IDENTITY_VALUES = 8
IDENTITY_TENSOR = "patch_embed.proj.bias"
# Projections quantized in every transformer block (Diffusers names under the block).
RECIPE = (
    "ff.conv_inverted",
    "ff.conv_point",
)


def quantized_names(layers: int, recipe=RECIPE) -> list[str]:
    """Every projection the recipe quantizes (``transformer_blocks.<i>.<stem>``)."""
    return [f"transformer_blocks.{index}.{stem}" for index in range(layers) for stem in recipe]


def scale_key(config) -> str:
    """Key of one denoiser config in the activation-scale file."""
    return f"sana-h{int(config.num_attention_heads * config.attention_head_dim)}-l{int(config.num_layers)}"


def checkpoint_identity(values) -> list[float]:
    """The first values of ``patch_embed.proj.bias``, which tell checkpoints apart."""
    flat = np.asarray(values, dtype=np.float32).reshape(-1)
    return [float(value) for value in flat[:IDENTITY_VALUES]]


def load_activation_scales(key: str, identity) -> dict[str, float | None]:
    """The committed activation scales of this checkpoint, or raise."""
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8"))
    entry = table.get(key)
    if entry is None or entry["identity"] != checkpoint_identity(identity):
        raise NotImplementedError(
            f"sana has no calibrated FP8 activation scales for this checkpoint ({key}); "
            f"calibrated configs: {sorted(table)}. Run calibrate_fp8_scales.py for it."
        )
    return entry["scales"]


def weight_scale(weight) -> float:
    """Per-tensor FP8 weight scale ``amax / 448``."""
    amax = float(weight.detach().abs().max().float())
    if not np.isfinite(amax):
        raise ValueError("sana weight has a nonfinite value and cannot be quantized")
    return max(amax / FP8_E4M3_MAX, WEIGHT_SCALE_FLOOR)


class _FP8QuantDequant(torch.autograd.Function):
    """FP8 E4M3 quantize then dequantize; exported as the TensorRT FP8 Q/DQ pair."""

    @staticmethod
    def forward(ctx, x, scale, sizes):
        scaled = (x.float() / scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX)
        return (scaled.to(torch.float8_e4m3fn).float() * scale).to(x.dtype)

    @staticmethod
    def symbolic(g, x, scale, sizes):
        # The static sizes keep the kernel shape of a following convolution known.
        dtype = x.type().dtype()
        sizes = [int(size) for size in sizes]
        q_scale = g.op("Constant", value_t=torch.tensor(scale, dtype=torch.float32))
        q = g.op("trt::TRT_FP8QuantizeLinear", x, q_scale)
        q.setType(x.type().with_dtype(torch.uint8).with_sizes(sizes))
        dq_scale = g.op("Constant", value_t=torch.tensor(scale, dtype=dtype))
        dq = g.op("trt::TRT_FP8DequantizeLinear", q, dq_scale)
        dq.setType(x.type().with_dtype(dtype).with_sizes(sizes))
        return dq


def fp8_quant_dequant(x, scale: float):
    return _FP8QuantDequant.apply(x, float(scale), tuple(int(size) for size in x.shape))


class FP8Linear(torch.nn.Module):
    """``torch.nn.Linear`` or 1x1 ``Conv2d`` with FP8 input and weight."""

    def __init__(self, module, input_scale: float):
        super().__init__()
        if isinstance(module, torch.nn.Conv2d) and (
            module.kernel_size != (1, 1) or module.groups != 1 or module.stride != (1, 1)
        ):
            raise ValueError("sana FP8 quantizes only Linear and dense 1x1 Conv2d projections")
        self.module = module
        self.input_scale = float(input_scale)
        self.weight_scale = weight_scale(module.weight)

    def forward(self, x):
        weight = fp8_quant_dequant(self.module.weight.flatten(1), self.weight_scale)
        if isinstance(self.module, torch.nn.Conv2d):
            # A 1x1 convolution is a GEMM over the pixels: [B, C, H, W] -> [B, H*W, C].
            batch, _, height, width = x.shape
            rows = fp8_quant_dequant(x.flatten(2).transpose(1, 2), self.input_scale)
            y = torch.nn.functional.linear(rows, weight, self.module.bias)
            return y.transpose(1, 2).reshape(batch, -1, height, width)
        return torch.nn.functional.linear(
            fp8_quant_dequant(x, self.input_scale), weight, self.module.bias
        )


def quantize_denoiser(transformer, quantization: str, *, recipe=RECIPE) -> list[str]:
    """Replace every recipe projection of ``transformer`` with ``FP8Linear``; returns their names."""
    if quantization not in QUANTIZATIONS:
        raise ValueError(f"sana quantization must be none or fp8, not {quantization!r}")
    config = transformer.config
    identity = transformer.patch_embed.proj.bias.detach().float().cpu()
    scales = load_activation_scales(scale_key(config), identity)
    modules = dict(transformer.named_modules())
    quantized = []
    for name in quantized_names(int(config.num_layers), recipe):
        if name not in scales:
            raise ValueError(f"sana activation scale file has no entry for {name}")
        scale = scales[name]
        if scale is None:
            continue
        if isinstance(scale, bool) or not (
            isinstance(scale, (int, float)) and np.isfinite(scale) and scale > 0
        ):
            raise ValueError(f"sana activation scale of {name} must be finite and positive")
        if name not in modules:
            raise ValueError(f"sana denoiser has no projection {name}")
        parent, _, child = name.rpartition(".")
        setattr(modules[parent], child, FP8Linear(modules[name], scale))
        quantized.append(name)
    if not quantized:
        raise RuntimeError("sana FP8 recipe matched no projection")
    return quantized

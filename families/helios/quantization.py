# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 and NVFP4 self-quantization of the Helios denoiser (BF16 builds).

``quantization="fp8"`` or ``"nvfp4"`` quantizes the BF16 weights of the transformer blocks
at build time; no quantized weights are stored. The activation scales are static per
tensor; they were calibrated once offline with ``calibrate_fp8_scales.py``
(``max(abs(input))`` over every denoising step of real videos and prompts at the build
profile, the statistic of ModelOpt's max calibration) and are read from
``fp8_activation_scales.json`` (``amax / 448``) under the model config key. Users do not
run calibration.

Recipe (the layer list of the public FP8 export of this checkpoint, without the attention
output projections and the cross-attention key and value projections): the projections listed
in ``PROJECTIONS`` of the blocks returned by ``quantized_blocks``; the first and last
``KEPT_BLOCKS`` blocks stay BF16.

FP8 (e4m3), weight scale ``max(abs(weight)) / 448``::

    activation -> Quantize -> Dequantize -> MatMul (+ bias)
    FP8 weight -> Dequantize ------------^

NVFP4 (e2m1, blocks of 16 with an e4m3 scale and one global scale) for the projections in
``NVFP4_PROJECTIONS``, the other projections stay FP8. The activation takes a dynamic block
quantize with the global scale ``amax / (6 x 448)``::

    activation -> FP4 dynamic quantize -> Dequantize -> MatMul (+ bias)
    FP4 weight -> Dequantize (block scale -> Dequantize (global scale)) ^

Every Dequantize outputs bf16, so the matrix multiply writes bf16 as in the BF16 build. The
bias stays BF16. The text encoder, the video encoder and decoder, the patch embeddings, the
condition embedder, the output norm and projection stay BF16.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


FP8_E4M3_MAX = 448.0
FP4_E2M1_MAX = 6.0
FP4_BLOCK = 16
ACTIVATION_SCALES_FILENAME = "fp8_activation_scales.json"
SUPPORTED = ("fp8", "nvfp4")
# The attention output projections stay BF16: TensorRT 11.5 moves their FP8 input quantize
# into the fused attention and then finds no FP8 softmax kernel, so the build fails. The
# cross-attention key and value projections of the 512 text tokens stay BF16 too: they cost
# little, and their one shared input scale depends on the prompt.
PROJECTIONS = (
    "attn1.to_q",
    "attn1.to_k",
    "attn1.to_v",
    "attn2.to_q",
    "ffn.net.0.proj",
    "ffn.net.2",
)
NVFP4_PROJECTIONS = ("ffn.net.0.proj", "ffn.net.2")
# Blocks 0-2 and 37-39 of the 40 stay BF16, as in the public FP8 export.
KEPT_BLOCKS = 3
_MIN_SCALE = 1e-4 / FP8_E4M3_MAX
_E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
# Midpoints between neighbouring e2m1 magnitudes; a tie rounds to the even code.
_E2M1_BOUNDS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)


def scale_key(config) -> str:
    """Key of one model config in the activation-scale file."""
    hidden = config.attention_head_dim * config.num_attention_heads
    return f"helios-h{hidden}-l{config.num_layers}-i{config.ffn_dim}"


def quantized_blocks(num_layers: int) -> range:
    """Indices of the quantized transformer blocks."""
    if num_layers <= 2 * KEPT_BLOCKS:
        raise ValueError(f"Helios quantization needs more than {2 * KEPT_BLOCKS} blocks")
    return range(KEPT_BLOCKS, num_layers - KEPT_BLOCKS)


def projection_names(num_layers: int) -> list[str]:
    """Module names (relative to the transformer) of every quantized projection."""
    return [
        f"blocks.{block}.{name}" for block in quantized_blocks(num_layers) for name in PROJECTIONS
    ]


def load_activation_scales(key: str, path: Path | None = None) -> dict[str, float]:
    """Return the calibrated ``amax / 448`` of every projection input of one model config."""
    path = path or Path(__file__).with_name(ACTIVATION_SCALES_FILENAME)
    table = json.loads(path.read_text(encoding="utf-8"))
    if key not in table:
        raise NotImplementedError(
            f"no calibrated Helios activation scales for {key!r}; available: {sorted(table)}. "
            "Run calibrate_fp8_scales.py for this model."
        )
    return table[key]


def _bf16(value: float, *, round_up: bool = False) -> torch.Tensor:
    """``value`` as a bf16 scalar, the type of every Dequantize scale in the engine."""
    exact = torch.tensor(float(value), dtype=torch.float32)
    rounded = exact.to(torch.bfloat16)
    if round_up and rounded.float() < exact:
        rounded = (rounded.view(torch.int16) + 1).view(torch.bfloat16)
    return rounded


def quantize_fp8_weight(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the e4m3 weight and its bf16 scale (``max(abs(weight)) / 448``)."""
    weight = weight.detach().float()
    amax = float(weight.abs().max())
    if not torch.isfinite(torch.tensor(amax)) or amax <= 0:
        raise ValueError("weight tensor has no finite positive amax to scale from")
    scale = _bf16(amax / FP8_E4M3_MAX)
    packed = (weight / scale.float()).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    return packed, scale


def _e2m1_codes(values: torch.Tensor) -> torch.Tensor:
    """Nearest e2m1 code (sign in bit 3) of every value, ties to the even code."""
    magnitude = values.abs().clamp(max=FP4_E2M1_MAX)
    bounds = torch.tensor(_E2M1_BOUNDS, dtype=magnitude.dtype, device=magnitude.device)
    index = torch.bucketize(magnitude, bounds)  # a value equal to a bound takes the lower code
    odd_bound = torch.zeros_like(index, dtype=torch.bool)
    for position in (1, 3, 5):  # these bounds sit between an odd and an even code: go up
        odd_bound |= magnitude == bounds[position]
    index = index + odd_bound.to(index.dtype)
    return (index | ((values < 0).to(index.dtype) << 3)).to(torch.uint8)


def quantize_nvfp4_weight(weight: torch.Tensor):
    """Quantize one ``[out, in]`` weight to NVFP4.

    Returns the packed e2m1 weight (two values per byte, first one in the low nibble,
    ``[out, in / 2]``), the e4m3 block scales ``[out, in / 16]`` and the bf16 global
    scale (``max(abs(weight)) / (6 x 448)``, rounded up).
    """
    weight = weight.detach().float()
    rows, columns = weight.shape
    if columns % FP4_BLOCK:
        raise ValueError(f"NVFP4 needs an input width divisible by {FP4_BLOCK}, got {columns}")
    amax = float(weight.abs().max())
    if not torch.isfinite(torch.tensor(amax)) or amax <= 0:
        raise ValueError("weight tensor has no finite positive amax to scale from")
    global_scale = _bf16(amax / (FP4_E2M1_MAX * FP8_E4M3_MAX), round_up=True)
    blocks = weight.view(rows, columns // FP4_BLOCK, FP4_BLOCK)
    block_scale = (blocks.abs().amax(-1) / FP4_E2M1_MAX / global_scale.float()).clamp(
        max=FP8_E4M3_MAX
    )
    block_scale = block_scale.to(torch.float8_e4m3fn)
    divisor = block_scale.float() * global_scale.float()
    divisor[divisor == 0] = 1.0
    codes = _e2m1_codes(blocks / divisor[..., None]).view(rows, columns)
    packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).contiguous()
    return packed, block_scale, global_scale


def dequantize_nvfp4_weight(packed, block_scale, global_scale) -> torch.Tensor:
    """fp32 values of an NVFP4 weight (inverse of ``quantize_nvfp4_weight``)."""
    table = torch.tensor(
        _E2M1_VALUES + tuple(-value for value in _E2M1_VALUES), device=packed.device
    )
    codes = torch.stack((packed & 0xF, packed >> 4), dim=-1).view(packed.shape[0], -1).long()
    values = table[codes].view(packed.shape[0], -1, FP4_BLOCK)
    return (values * (block_scale.float() * global_scale.float())[..., None]).view(
        packed.shape[0], -1
    )


@torch.library.custom_op("helios::fp8_quantize_dequantize", mutates_args=())
def fp8_quantize_dequantize(tensor: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    scaled = (tensor.float() / scale.float()).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX)
    return (scaled.to(torch.float8_e4m3fn).float() * scale.float()).to(tensor.dtype)


@fp8_quantize_dequantize.register_fake
def _(tensor, scale):
    return torch.empty_like(tensor)


@torch.library.custom_op("helios::fp8_dequantize", mutates_args=())
def fp8_dequantize(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return (weight.float() * scale.float()).to(scale.dtype)


@fp8_dequantize.register_fake
def _(weight, scale):
    return torch.empty(weight.shape, dtype=scale.dtype, device=weight.device)


@torch.library.custom_op("helios::nvfp4_linear", mutates_args=())
def nvfp4_linear(
    tensor: torch.Tensor,
    weight: torch.Tensor,
    block_scale: torch.Tensor,
    weight_scale: torch.Tensor,
    input_scale: torch.Tensor,
) -> torch.Tensor:
    shape = tensor.shape
    blocks = tensor.float().reshape(-1, shape[-1] // FP4_BLOCK, FP4_BLOCK)
    global_scale = input_scale.float()
    scales = (blocks.abs().amax(-1) / FP4_E2M1_MAX / global_scale).clamp(max=FP8_E4M3_MAX)
    scales = scales.to(torch.float8_e4m3fn).float() * global_scale
    divisor = torch.where(scales == 0, torch.ones_like(scales), scales)
    codes = _e2m1_codes(blocks / divisor[..., None])
    table = torch.tensor(
        _E2M1_VALUES + tuple(-value for value in _E2M1_VALUES), device=tensor.device
    )
    activation = (table[codes.long()] * scales[..., None]).reshape(shape).to(tensor.dtype)
    packed = weight.view(torch.uint8)
    dense = dequantize_nvfp4_weight(packed, block_scale, weight_scale).to(tensor.dtype)
    return F.linear(activation, dense)


@nvfp4_linear.register_fake
def _(tensor, weight, block_scale, weight_scale, input_scale):
    return tensor.new_empty(*tensor.shape[:-1], block_scale.shape[0])


def _register_fp4_dynamic_quantize() -> None:
    """Declare TensorRT's ``trt::TRT_FP4DynamicQuantize`` so the exporter can emit it."""
    from onnx import defs

    try:
        defs.get_schema("TRT_FP4DynamicQuantize", 1, "trt")
        return
    except defs.SchemaError:
        pass
    parameter = defs.OpSchema.FormalParameter
    attribute = defs.OpSchema.Attribute
    defs.register_schema(
        defs.OpSchema(
            "TRT_FP4DynamicQuantize",
            "trt",
            1,
            inputs=[parameter("x", "T1"), parameter("scale", "T1")],
            outputs=[parameter("y", "T2"), parameter("y_scale", "T3")],
            type_constraints=[
                ("T1", ["tensor(bfloat16)", "tensor(float16)", "tensor(float)"], ""),
                ("T2", ["tensor(float4e2m1)"], ""),
                ("T3", ["tensor(float8e4m3fn)"], ""),
            ],
            attributes=[
                attribute("axis", defs.OpSchema.AttrType.INT, ""),
                attribute("block_size", defs.OpSchema.AttrType.INT, ""),
                attribute("scale_type", defs.OpSchema.AttrType.INT, ""),
            ],
        )
    )


def onnx_translations() -> dict:
    """ONNX lowering of the custom ops (QuantizeLinear / DequantizeLinear, TensorRT FP4 quantize)."""
    import onnx
    from onnxscript import FLOAT8E4M3FN, values
    from onnxscript import opset23 as op

    _register_fp4_dynamic_quantize()
    tensorrt_ops = values.Opset("trt", 1)

    def quantize_dequantize(tensor, scale):
        quantized = op.QuantizeLinear(tensor, scale, output_dtype=FLOAT8E4M3FN.dtype)
        return op.DequantizeLinear(quantized, scale)

    def dequantize(weight, scale):
        return op.DequantizeLinear(weight, scale)

    def fp4_linear(tensor, weight, block_scale, weight_scale, input_scale):
        quantized, scales = tensorrt_ops.TRT_FP4DynamicQuantize(
            tensor,
            input_scale,
            axis=-1,
            block_size=FP4_BLOCK,
            scale_type=onnx.TensorProto.FLOAT8E4M3FN,
            _outputs=2,
        )
        activation = op.DequantizeLinear(
            quantized,
            op.DequantizeLinear(scales, input_scale),
            axis=-1,
            block_size=FP4_BLOCK,
        )
        dense = op.DequantizeLinear(
            weight,
            op.DequantizeLinear(block_scale, weight_scale),
            axis=-1,
            block_size=FP4_BLOCK,
        )
        return op.MatMul(activation, op.Transpose(dense, perm=[1, 0]))

    return {
        torch.ops.helios.fp8_quantize_dequantize.default: quantize_dequantize,
        torch.ops.helios.fp8_dequantize.default: dequantize,
        torch.ops.helios.nvfp4_linear.default: fp4_linear,
    }


class Fp8Linear(nn.Module):
    """``nn.Linear`` whose input and weight go through FP8 Q/DQ; the bias stays BF16."""

    def __init__(self, linear: nn.Linear, activation_amax: float) -> None:
        super().__init__()
        weight, weight_scale = quantize_fp8_weight(linear.weight)
        self.register_buffer("weight", weight)
        self.register_buffer("weight_scale", weight_scale)
        self.register_buffer("input_scale", _bf16(max(activation_amax / FP8_E4M3_MAX, _MIN_SCALE)))
        self.bias = linear.bias

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        hidden = fp8_quantize_dequantize(hidden, self.input_scale)
        return F.linear(hidden, fp8_dequantize(self.weight, self.weight_scale), self.bias)


class Nvfp4Linear(nn.Module):
    """``nn.Linear`` with NVFP4 weights and a dynamic NVFP4 activation quantize."""

    def __init__(self, linear: nn.Linear, activation_amax: float) -> None:
        super().__init__()
        packed, block_scale, weight_scale = quantize_nvfp4_weight(linear.weight)
        self.register_buffer("weight", packed.view(torch.float4_e2m1fn_x2))
        self.register_buffer("block_scale", block_scale)
        self.register_buffer("weight_scale", weight_scale)
        global_scale = max(activation_amax / (FP4_E2M1_MAX * FP8_E4M3_MAX), _MIN_SCALE)
        self.register_buffer("input_scale", _bf16(global_scale, round_up=True))
        self.bias = linear.bias

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        output = nvfp4_linear(
            hidden, self.weight, self.block_scale, self.weight_scale, self.input_scale
        )
        return output if self.bias is None else output + self.bias


def apply(blocks: nn.ModuleList, scales: dict[str, float], quantization: str) -> dict[str, int]:
    """Replace the listed projections of ``blocks``; return how many went to each format."""
    if quantization not in SUPPORTED:
        raise ValueError(f"Helios quantization must be one of {SUPPORTED}, got {quantization!r}")
    names = projection_names(len(blocks))
    missing = [name for name in names if scales.get(name) is None]
    if missing:
        raise ValueError(
            f"Helios activation scales are missing for {len(missing)} projections, "
            f"e.g. {missing[:3]}"
        )
    counts = {"fp8": 0, "nvfp4": 0}
    for name in names:
        _, block, path = name.split(".", 2)
        parent = blocks[int(block)]
        *owners, leaf = path.split(".")
        for owner in owners:
            parent = parent[int(owner)] if owner.isdigit() else getattr(parent, owner)
        linear = parent[int(leaf)] if leaf.isdigit() else getattr(parent, leaf)
        if not isinstance(linear, nn.Linear):
            raise TypeError(f"{name} is not a linear layer")
        amax = float(scales[name]) * FP8_E4M3_MAX
        if quantization == "nvfp4" and path in NVFP4_PROJECTIONS:
            quantized, kind = Nvfp4Linear(linear, amax), "nvfp4"
        else:
            quantized, kind = Fp8Linear(linear, amax), "fp8"
        counts[kind] += 1
        if leaf.isdigit():
            parent[int(leaf)] = quantized
        else:
            setattr(parent, leaf, quantized)
    return counts

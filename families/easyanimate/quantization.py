# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 and NVFP4 self-quantization of the EasyAnimate V5.1 video denoiser.

``quantization="fp8"`` or ``"nvfp4"`` (BF16 builds only) quantizes the BF16 weights of the
transformer blocks at build time; no quantized weights are stored. The activation scales
are static per tensor; they were calibrated once offline with ``calibrate_fp8_scales.py``
(``max(abs(input))`` over all 50 guided denoising steps of real prompts, the statistic of
ModelOpt's max calibration) and are read from ``fp8_activation_scales.json``
(``amax / 448``) under the model config key. Users do not run calibration.

Recipe (no official quantized EasyAnimate checkpoint exists; the video DiT guideline of
ModelOpt and the public FP8 diffusion exports): the query, key and value projections of
both streams (``attn1.to_q/k/v``, ``attn1.add_q/k/v_proj``) and both feed-forward networks
(``ff``, ``txt_ff``) of all 48 blocks. The attention output projections stay BF16 (TensorRT
cannot compile an FP8 quantize right after fused attention), as do the adaptive-norm
modulation, the patch, text and time embeddings, the output layer, the text encoder and
the VAE decoder.

FP8 (e4m3), weight scale ``max(abs(weight)) / 448``; the exported graph keeps the BF16
weight behind a constant Quantize / Dequantize pair that TensorRT folds into an FP8
weight (TensorRT's ``trt::TRT_FP8QuantizeLinear`` / ``TRT_FP8DequantizeLinear`` with BF16
scales, so every Dequantize writes BF16)::

    activation -> Quantize -> Dequantize -> MatMul (BF16) -> + bias
    BF16 weight -> Quantize -> Dequantize --^

NVFP4 (e2m1, blocks of 16 with an e4m3 scale and one FP32 global scale) for the two
feed-forward networks (``NVFP4_PROJECTIONS``); the query, key and value projections stay
FP8. The activation takes TensorRT's FP4 dynamic quantize with the global scale
``amax / (6 x 448)``; the FP4 weight is placed into the parsed TensorRT network
(``rewrite_nvfp4``), because ONNX export cannot write FP4 initializers::

    activation -> FP4 dynamic quantize -> Dequantize -> MatMul
    FP4 weight -> Dequantize (block scale -> Dequantize (global scale)) ^
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn

FP8_E4M3_MAX = 448.0
ACTIVATION_SCALES_FILENAME = "fp8_activation_scales.json"
SUPPORTED = ("fp8", "nvfp4")
FP4_E2M1_MAX = 6.0
FP4_BLOCK = 16
FEED_FORWARD = ("ff.net.0.proj", "ff.net.2", "txt_ff.net.0.proj", "txt_ff.net.2")
PROJECTIONS = (
    "attn1.to_q",
    "attn1.to_k",
    "attn1.to_v",
    "attn1.add_q_proj",
    "attn1.add_k_proj",
    "attn1.add_v_proj",
    *FEED_FORWARD,
)
NVFP4_PROJECTIONS = FEED_FORWARD
_E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
# Midpoints between neighbouring e2m1 magnitudes; a tie rounds to the even code.
_E2M1_BOUNDS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
_MIN_SCALE = 1e-4 / FP8_E4M3_MAX


def scale_key(config) -> str:
    """Key of one model config in the activation-scale file."""
    hidden = config.attention_head_dim * config.num_attention_heads
    return f"easyanimate-h{hidden}-l{config.num_layers}-t{config.text_embed_dim}"


def projection_names(num_layers: int, projections=PROJECTIONS) -> list[str]:
    """Module names (relative to the transformer) of every quantized projection."""
    return [
        f"transformer_blocks.{block}.{name}" for block in range(num_layers) for name in projections
    ]


def load_activation_scales(key: str, path: Path | None = None) -> dict[str, float]:
    """Return the calibrated ``amax / 448`` of every projection input of one model config."""
    path = path or Path(__file__).with_name(ACTIVATION_SCALES_FILENAME)
    table = json.loads(path.read_text(encoding="utf-8"))
    if key not in table:
        raise NotImplementedError(
            f"no calibrated EasyAnimate activation scales for {key!r}; available: "
            f"{sorted(table)}. Run calibrate_fp8_scales.py for this model."
        )
    return table[key]


def bf16_scale(value: float) -> float:
    """``value`` rounded up to the nearest BF16 number (the type of every engine scale)."""
    exact = torch.tensor(float(value), dtype=torch.float32)
    rounded = exact.to(torch.bfloat16)
    if rounded.float() < exact:
        rounded = (rounded.view(torch.int16) + 1).view(torch.bfloat16)
    return float(rounded)


def fake_quantize(tensor: torch.Tensor, scale: float) -> torch.Tensor:
    """FP8 (e4m3) quantize then dequantize with a per-tensor scale, in the type of ``tensor``."""
    scaled = (tensor.float() / scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX)
    return (scaled.to(torch.float8_e4m3fn).float() * scale).to(tensor.dtype)


class _QuantizeDequantize(torch.autograd.Function):
    """FP8 Q/DQ that exports to TensorRT's FP8 quantize and dequantize ONNX operators."""

    @staticmethod
    def forward(ctx, tensor, scale):
        return fake_quantize(tensor, scale)

    @staticmethod
    def symbolic(g, tensor, scale):
        dtype = tensor.type().dtype()
        quantized = g.op(
            "trt::TRT_FP8QuantizeLinear",
            tensor,
            g.op("Constant", value_t=torch.tensor(scale, dtype=dtype)),
        ).setType(tensor.type().with_dtype(torch.uint8))
        return g.op(
            "trt::TRT_FP8DequantizeLinear",
            quantized,
            g.op("Constant", value_t=torch.tensor(scale, dtype=dtype)),
        ).setType(tensor.type())


class Fp8Linear(nn.Module):
    """``nn.Linear`` whose input and weight go through per-tensor FP8 Q/DQ."""

    def __init__(self, linear: nn.Linear, activation_amax: float) -> None:
        super().__init__()
        weight = linear.weight.detach()
        amax = float(weight.float().abs().max())
        if not amax > 0 or amax == float("inf"):
            raise ValueError("weight tensor has no finite positive amax to scale from")
        # Stored as [in, out] so the exported graph is Dequantize -> MatMul without a transpose.
        self.register_buffer("weight", weight.t().contiguous())
        self.register_buffer("bias", None if linear.bias is None else linear.bias.detach())
        self.weight_scale = bf16_scale(amax / FP8_E4M3_MAX)
        self.input_scale = bf16_scale(max(activation_amax / FP8_E4M3_MAX, _MIN_SCALE))

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        hidden = _QuantizeDequantize.apply(hidden, self.input_scale)
        output = torch.matmul(hidden, _QuantizeDequantize.apply(self.weight, self.weight_scale))
        return output if self.bias is None else output + self.bias


def _resolve(root: nn.Module, path: str):
    *owners, leaf = path.split(".")
    parent = root
    for owner in owners:
        parent = parent[int(owner)] if owner.isdigit() else getattr(parent, owner)
    return parent, leaf


def apply(
    transformer: nn.Module,
    scales: dict[str, float],
    projections=PROJECTIONS,
    quantization: str = "fp8",
    nvfp4_projections=NVFP4_PROJECTIONS,
) -> dict[str, int]:
    """Replace the listed projections of every block; return how many went to each format.

    ``quantization="nvfp4"`` puts ``nvfp4_projections`` in NVFP4 and the other listed
    projections in FP8.
    """
    if quantization not in SUPPORTED:
        raise ValueError(
            f"EasyAnimate quantization must be one of {SUPPORTED}, got {quantization!r}"
        )
    names = projection_names(len(transformer.transformer_blocks), projections)
    missing = [name for name in names if not scales.get(name)]
    if missing:
        raise ValueError(
            f"EasyAnimate activation scales are missing for {len(missing)} projections, "
            f"e.g. {missing[:3]}"
        )
    counts = {"fp8": 0, "nvfp4": 0}
    for name in names:
        parent, leaf = _resolve(transformer, name)
        linear = parent[int(leaf)] if leaf.isdigit() else getattr(parent, leaf)
        if not isinstance(linear, nn.Linear):
            raise TypeError(f"{name} is not a linear layer")
        if linear.weight.dtype != torch.bfloat16:
            raise ValueError("EasyAnimate quantizes a BF16 denoiser")
        amax = float(scales[name]) * FP8_E4M3_MAX
        if quantization == "nvfp4" and name.split(".", 2)[2] in nvfp4_projections:
            quantized, kind = Nvfp4Linear(linear, amax), "nvfp4"
        else:
            quantized, kind = Fp8Linear(linear, amax), "fp8"
        counts[kind] += 1
        if leaf.isdigit():
            parent[int(leaf)] = quantized
        else:
            setattr(parent, leaf, quantized)
    return counts


def _e2m1_codes(values: torch.Tensor) -> torch.Tensor:
    """Nearest e2m1 code (sign in bit 3) of every value, ties to the even code."""
    magnitude = values.abs().clamp(max=FP4_E2M1_MAX)
    bounds = torch.tensor(_E2M1_BOUNDS, dtype=magnitude.dtype, device=magnitude.device)
    index = torch.bucketize(magnitude, bounds)
    odd_bound = torch.zeros_like(index, dtype=torch.bool)
    for position in (1, 3, 5):  # these bounds sit between an odd and an even code: go up
        odd_bound |= magnitude == bounds[position]
    index = index + odd_bound.to(index.dtype)
    return (index | ((values < 0).to(index.dtype) << 3)).to(torch.uint8)


def _e2m1_values(codes: torch.Tensor) -> torch.Tensor:
    table = torch.tensor(_E2M1_VALUES + tuple(-value for value in _E2M1_VALUES))
    return table.to(codes.device)[codes.long()]


def quantize_nvfp4_weight(weight: torch.Tensor):
    """Quantize one ``[out, in]`` weight to NVFP4.

    Returns the packed e2m1 weight (two values per byte, first one in the low nibble,
    ``[out, in / 2]``), the e4m3 block scales ``[out, in / 16]`` and the FP32 global
    scale ``max(abs(weight)) / (6 x 448)``.
    """
    weight = weight.detach().float()
    rows, columns = weight.shape
    if columns % FP4_BLOCK:
        raise ValueError(f"NVFP4 needs an input width divisible by {FP4_BLOCK}, got {columns}")
    amax = float(weight.abs().max())
    if not amax > 0 or amax == float("inf"):
        raise ValueError("weight tensor has no finite positive amax to scale from")
    global_scale = float(torch.tensor(amax) * torch.tensor(1 / (FP4_E2M1_MAX * FP8_E4M3_MAX)))
    blocks = weight.view(rows, columns // FP4_BLOCK, FP4_BLOCK)
    block_scale = (blocks.abs().amax(-1) / FP4_E2M1_MAX / global_scale).clamp(max=FP8_E4M3_MAX)
    block_scale = block_scale.to(torch.float8_e4m3fn)
    divisor = block_scale.float() * global_scale
    divisor[divisor == 0] = 1.0
    codes = _e2m1_codes(blocks / divisor[..., None]).view(rows, columns)
    packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).contiguous()
    return packed, block_scale, global_scale


def dequantize_nvfp4_weight(packed, block_scale, global_scale) -> torch.Tensor:
    """FP32 values of an NVFP4 weight (inverse of ``quantize_nvfp4_weight``)."""
    codes = torch.stack((packed & 0xF, packed >> 4), dim=-1).view(packed.shape[0], -1)
    values = _e2m1_values(codes).view(packed.shape[0], -1, FP4_BLOCK)
    scale = block_scale.float() * global_scale
    return (values * scale[..., None]).view(packed.shape[0], -1)


def fake_quantize_nvfp4(tensor: torch.Tensor, global_scale: float) -> torch.Tensor:
    """Dynamic NVFP4 quantize then dequantize along the last axis (blocks of 16)."""
    shape = tensor.shape
    blocks = tensor.float().reshape(-1, shape[-1] // FP4_BLOCK, FP4_BLOCK)
    scales = (blocks.abs().amax(-1) / FP4_E2M1_MAX / global_scale).clamp(max=FP8_E4M3_MAX)
    scales = scales.to(torch.float8_e4m3fn).float() * global_scale
    divisor = torch.where(scales == 0, torch.ones_like(scales), scales)
    values = _e2m1_values(_e2m1_codes(blocks / divisor[..., None])) * scales[..., None]
    return values.reshape(shape).to(tensor.dtype)


class _DynamicQuantizeDequantize(torch.autograd.Function):
    """Dynamic NVFP4 activation Q/DQ exported as TensorRT's FP4 dynamic quantize."""

    @staticmethod
    def forward(ctx, tensor, global_scale):
        return fake_quantize_nvfp4(tensor, global_scale)

    @staticmethod
    def symbolic(g, tensor, global_scale):
        dtype = tensor.type().dtype()
        quantized, block_scales = g.op(
            "trt::TRT_FP4DynamicQuantize",
            tensor,
            g.op("Constant", value_t=torch.tensor(global_scale, dtype=torch.float32)),
            axis_i=-1,
            block_size_i=FP4_BLOCK,
            scale_type_i=17,  # onnx.TensorProto.FLOAT8E4M3FN
            outputs=2,
        )
        scales = g.op(
            "DequantizeLinear",
            block_scales,
            g.op("Constant", value_t=torch.tensor(global_scale, dtype=dtype)),
        )
        return g.op(
            "DequantizeLinear", quantized, scales, axis_i=-1, block_size_i=FP4_BLOCK
        ).setType(tensor.type())


class Nvfp4Linear(nn.Module):
    """``nn.Linear`` with an NVFP4 weight and a dynamic NVFP4 activation quantize.

    The exported graph multiplies by a BF16 placeholder of the weight; ``rewrite_nvfp4``
    replaces it in the parsed TensorRT network with the FP4 constant and its two
    Dequantize layers (ONNX export cannot write FP4 initializers).
    """

    def __init__(self, linear: nn.Linear, activation_amax: float) -> None:
        super().__init__()
        self.packed, self.block_scale, self.global_scale = quantize_nvfp4_weight(linear.weight)
        weight = dequantize_nvfp4_weight(self.packed, self.block_scale, self.global_scale)
        self.register_buffer("weight", weight.to(linear.weight.dtype).t().contiguous())
        self.register_buffer("bias", None if linear.bias is None else linear.bias.detach())
        self.input_scale = max(activation_amax / (FP4_E2M1_MAX * FP8_E4M3_MAX), _MIN_SCALE)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        hidden = _DynamicQuantizeDequantize.apply(hidden, self.input_scale)
        output = torch.matmul(hidden, self.weight)
        return output if self.bias is None else output + self.bias


def onnx_scope(name: str) -> str:
    """TorchScript ONNX node scope of a module path (``ff.net.0.proj`` -> ``ff/net.0/proj``)."""
    parts = []
    for part in name.split("."):
        if part.isdigit() and parts:
            parts[-1] += "." + part
        else:
            parts.append(part)
    return "/".join(parts)


def nvfp4_matmuls(transformer: nn.Module, prefix: str) -> dict:
    """``{TensorRT MatMul layer name: Nvfp4Linear}`` of every NVFP4 projection of ``transformer``.

    The text feed-forward of the last block is left out: its output is unused, so the
    ONNX export drops it.
    """
    unused = f"transformer_blocks.{len(transformer.transformer_blocks) - 1}.txt_ff."
    return {
        f"{prefix}/{onnx_scope(name)}/MatMul": child
        for name, child in transformer.named_modules()
        if isinstance(child, Nvfp4Linear) and not name.startswith(unused)
    }


def rewrite_nvfp4(network, matmuls: dict) -> list:
    """Give each named MatMul its FP4 weight; return the host buffers TensorRT must keep alive."""
    import numpy as np
    import tensorrt as trt

    keep_alive, found = [], set()
    for index in range(network.num_layers):
        layer = network.get_layer(index)
        linear = matmuls.get(layer.name)
        if linear is None:
            continue
        if layer.type != trt.LayerType.MATRIX_MULTIPLY:
            raise TypeError(f"{layer.name} is not a matrix multiply")
        layer.__class__ = trt.IMatrixMultiplyLayer
        found.add(layer.name)
        packed = linear.packed.numpy()
        block = linear.block_scale.view(torch.uint8).numpy()
        rows, columns = packed.shape[0], packed.shape[1] * 2
        scale = np.asarray([linear.global_scale], dtype=np.float32)
        keep_alive += [packed, block, scale]
        weight = network.add_constant(
            (rows, columns), trt.Weights(trt.DataType.FP4, packed.ctypes.data, rows * columns)
        ).get_output(0)
        blocks = network.add_constant(
            (rows, columns // FP4_BLOCK),
            trt.Weights(trt.DataType.FP8, block.ctypes.data, block.size),
        ).get_output(0)
        block_scale = network.add_dequantize(
            blocks, network.add_constant((1,), trt.Weights(scale)).get_output(0), trt.float32
        ).get_output(0)
        dequantize = network.add_dequantize(weight, block_scale, trt.float32)
        dequantize.axis = 1
        dense = network.add_cast(dequantize.get_output(0), layer.get_input(0).dtype).get_output(0)
        rank = len(layer.get_input(0).shape)
        if rank > 2:
            reshape = network.add_shuffle(dense)
            reshape.reshape_dims = (1,) * (rank - 2) + (rows, columns)
            dense = reshape.get_output(0)
        layer.set_input(1, dense)
        layer.op1 = trt.MatrixOperation.TRANSPOSE
    missing = sorted(set(matmuls) - found)
    if missing:
        raise RuntimeError(f"NVFP4 projections not found in the TensorRT network: {missing[:3]}")
    return keep_alive

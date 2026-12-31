# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Evolla-owned FP8 self-quantization of the language-model projections.

No FP8 or NVFP4 checkpoint of Evolla exists, so ``quantization="fp8"`` quantizes the
original checkpoint at build time; FP8 weights are never stored. Recipe (W8A8, per-tensor
scales): the q, k, v, o, gate, up and down projections of the 32 language decoder layers.
The SaProt protein encoder, the sequence compressor, the protein cross-attention aligners,
the token embedding, the language-model head and the norms are not quantized.

Each quantized ``nn.Linear`` is replaced before the ONNX export by a module that sends its
input and its weight through an FP8 Quantize/Dequantize pair::

    activation -> Quantize -> Dequantize(fp16) -> MatMul
    weight     -> Quantize -> Dequantize(fp16) --^

TensorRT folds the weight Quantize into an FP8 constant and runs an FP8 GEMM. The weight
scale is ``max(max(abs(weight)) / 448, 2**-24)`` (448 is the largest finite e4m3 value).
The activation scale of each projection input was calibrated once offline with
``calibrate_fp8_scales.py`` (max calibration over protein questions and their generated
answers) and is read from ``fp8_activation_scales.json``. Users do not run calibration. A
projection stored as ``null`` stays fp16; a checkpoint with no table, or a table whose
projections do not match the model, is an error.
"""

import json
from pathlib import Path

import torch

FP8_E4M3_MAX = 448.0
WEIGHT_SCALE_FLOOR = 2.0**-24
ACTIVATION_SCALES_FILENAME = "fp8_activation_scales.json"
CALIBRATION_TOOL = "python -m families.evolla.calibrate_fp8_scales"
OUTLIER_RATIO = 20.0
QUANTIZATIONS = ("fp8",)
PREFIX = "model.layers"
PROJECTIONS = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)
IDENTITY_VALUES = 8
_ONNX_TYPES = {"Float": torch.float32, "Half": torch.float16, "BFloat16": torch.bfloat16}


class _FP8QDQ(torch.autograd.Function):
    """FP8 e4m3 Quantize then Dequantize with one static scale."""

    @staticmethod
    def forward(ctx, value, scale):
        q = (value.float() / scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
        return (q.float() * scale).to(value.dtype)

    @staticmethod
    def symbolic(g, value, scale):
        from torch.onnx import symbolic_helper

        kind = value.type().scalarType()
        sizes = symbolic_helper._get_tensor_sizes(value)
        constant = g.op("Constant", value_t=torch.tensor(scale, dtype=_ONNX_TYPES[kind]))
        quantized = g.op("trt::TRT_FP8QuantizeLinear", value, constant).setType(
            value.type().with_dtype(torch.uint8).with_sizes(sizes)
        )
        constant = g.op("Constant", value_t=torch.tensor(scale, dtype=_ONNX_TYPES[kind]))
        return g.op("trt::TRT_FP8DequantizeLinear", quantized, constant).setType(
            value.type().with_dtype(_ONNX_TYPES[kind]).with_sizes(sizes)
        )


class FP8Linear(torch.nn.Module):
    """``nn.Linear`` with an FP8 input and an FP8 weight, both with per-tensor scales."""

    def __init__(self, linear, input_scale):
        super().__init__()
        weight = linear.weight.detach()
        self.in_features, self.out_features = linear.in_features, linear.out_features
        # The weight is stored [in, out] so the Dequantize feeds the MatMul directly.
        self.weight = torch.nn.Parameter(weight.t().contiguous(), requires_grad=False)
        self.bias = linear.bias
        self.weight_scale = max(
            float(weight.float().abs().max()) / FP8_E4M3_MAX, WEIGHT_SCALE_FLOOR
        )
        self.input_scale = float(input_scale)

    def forward(self, value):
        product = torch.matmul(
            _FP8QDQ.apply(value, self.input_scale), _FP8QDQ.apply(self.weight, self.weight_scale)
        )
        return product if self.bias is None else product + self.bias


def scale_key(config):
    """Key of this model config in the activation-scale file."""
    return f"evolla-h{config.hidden_size}-l{config.num_hidden_layers}-i{config.intermediate_size}"


def final_norm_head(norm) -> list[float]:
    """The first 8 values of the final norm weight (float32), which tell checkpoints apart."""
    values = norm.detach().float().reshape(-1)[:IDENTITY_VALUES]
    return [float(value) for value in values]


def projections(config):
    """Module names (under the causal-LM model) of every projection the recipe may quantize."""
    return [f"{PREFIX}.{i}.{stem}" for i in range(config.num_hidden_layers) for stem in PROJECTIONS]


def load_activation_scales(model):
    """The committed activation scales of this checkpoint, or raise."""
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8"))
    key = scale_key(model.config)
    entry = table.get(key)
    if entry is None or entry["final_norm_head"] != final_norm_head(model.model.norm.weight):
        raise NotImplementedError(
            f"evolla has no calibrated FP8 activation scales for this checkpoint ({key}); "
            f"calibrated configs: {sorted(table)}. Run {CALIBRATION_TOOL} for it."
        )
    return entry["scales"]


def quantize_model(model, table=None):
    """Replace every projection with a calibrated scale by ``FP8Linear``; return the count."""
    table = load_activation_scales(model) if table is None else table
    names = projections(model.config)
    missing, unused = sorted(set(names) - set(table)), sorted(set(table) - set(names))
    if missing or unused:
        raise ValueError(
            f"FP8 scale table {scale_key(model.config)!r} does not match the model: "
            f"{len(missing)} projections without an entry (first: {missing[:3]}), "
            f"{len(unused)} entries without a projection (first: {unused[:3]}). "
            f"Re-run {CALIBRATION_TOOL} for this model config."
        )
    modules = dict(model.named_modules())
    count = 0
    for name in names:
        value = table[name]
        if value is None:
            continue  # outlier projection, stays unquantized
        if isinstance(value, bool) or not (
            isinstance(value, (int, float)) and 0 < value < float("inf")
        ):
            raise ValueError(f"FP8 activation scale of {name!r} must be finite and positive")
        linear = modules.get(name)
        if not isinstance(linear, torch.nn.Linear):
            raise ValueError(f"evolla has no projection {name}")
        parent, _, child = name.rpartition(".")
        setattr(modules[parent], child, FP8Linear(linear, value))
        count += 1
    if not count:
        raise RuntimeError("evolla FP8 self-quantization matched no projection")
    return count

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Jais 2 FP8 TensorRT Q/DQ graph context.

This is self-quantization of the original BF16 checkpoint, because no FP8 checkpoint of
Jais-2-8B-Chat exists. Weights are quantized at build time, one projection at a time, while
the graph is built; quantized weights are never stored. The activation scale of each
projection input needs real data, so it was calibrated once offline with
``calibrate_fp8_scales.py`` (``max(abs(input)) / 448``, the ModelOpt ``FP8_DEFAULT_CFG`` max
statistic, over WikiText-2 training text) and is read from ``fp8_activation_scales.json``, one
table per model config. Users do not run calibration.

``quantization="fp8"``: the query, key, value, attention output and up projections of every
decoder layer (``LAYER_PROJECTIONS``), W8A8 with one scale per tensor:
``weight_scale = max(abs(weight)) / 448`` (floor ``2**-24``) and the stored static input scale.
Each projection becomes ``activation -> Quantize -> Dequantize -> MatMul`` with
``FP8 weight -> Dequantize`` on the other input; the Dequantize layers and the GEMM are BF16,
like the unquantized projections, so no output can overflow. The weight scale is rounded up to
the next BF16 value before the weight is quantized, so the BF16 Dequantize scale is exact. The
bias is added in FP32 after the GEMM, as in the BF16 build.

Not quantized: the down projection, whose input is the squared ReLU output (heavy tails: the
input maximum of a layer is 400 to 140,000; in FP8 it doubles the KL divergence to the
Transformers FP32 model, 0.011 to 0.019), the token embedding, the language head, the norms
and the attention matmuls. A projection whose calibrated input scale is ``null`` in the table
stays BF16. A model config with no table, or a projection with no entry in it, raises and names
the calibration tool: there is no silent fallback.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import tensorrt as trt

FP8_E4M3_MAX = 448.0
# Smallest FP8 weight scale: an all-zero weight would otherwise get scale 0 and NaN on 0/0.
WEIGHT_SCALE_FLOOR = 2.0**-24
ACTIVATION_SCALES_FILENAME = "fp8_activation_scales.json"
CALIBRATION_TOOL = "families/jais2/calibrate_fp8_scales.py"

# The projections of a decoder layer in the FP8 recipe; the scale table has an entry (or null)
# for each. The down projection is not in the recipe and stays BF16.
LAYER_PROJECTIONS = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.up_proj",
)
# A projection whose input scale exceeds this multiple of the median of its kind stays BF16.
OUTLIER_RATIO = 20.0


def quantize_fp8_weight(bits: np.ndarray) -> tuple[np.ndarray, float]:
    """Quantize one BF16 weight (raw ``uint16`` bits) to FP8 e4m3 with one scalar scale.

    Returns the FP8 bytes and ``scale = max(max(abs(weight)) / 448, 2**-24)`` rounded up to a
    BF16 value; the same scale is the BF16 Dequantize scale in the engine.
    """
    import torch

    weight = torch.from_numpy(np.ascontiguousarray(bits, dtype=np.uint16).view(np.int16))
    weight = weight.view(torch.bfloat16)
    if torch.cuda.is_available():
        weight = weight.cuda()
    weight = weight.float()
    amax = float(weight.abs().max())
    if not np.isfinite(amax):
        raise ValueError("weight tensor has no finite amax to scale from")
    scale = _bf16_at_least(max(amax / FP8_E4M3_MAX, WEIGHT_SCALE_FLOOR))
    scaled = (weight / scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX)
    packed = scaled.to(torch.float8_e4m3fn).view(torch.uint8).cpu().numpy()
    return np.ascontiguousarray(packed), scale


def _bf16_at_least(value: float) -> float:
    """The smallest BF16 value that is not below the positive ``value``."""
    import torch

    rounded = torch.tensor([value], dtype=torch.float32).bfloat16()
    if rounded.float().item() < value:
        rounded = (rounded.view(torch.int16) + 1).view(torch.bfloat16)
    return rounded.float().item()


def _scale(network, value: float) -> trt.ITensor:
    """One-element BF16 scale constant (a folded cast of an FP32 constant)."""
    scale = network.add_constant((1,), trt.Weights(np.asarray([value], np.float32)))
    return network.add_cast(scale.get_output(0), trt.bfloat16).get_output(0)


@dataclass
class Jais2QuantContext:
    """Static FP8 input scale per quantized projection; weights are quantized while building."""

    input_scales: dict[str, float]
    keep_alive: list = field(default_factory=list)

    def should_quantize(self, name: str) -> bool:
        """True when ``name`` (for example ``model.layers.3.mlp.up_proj``) is quantized."""
        return name in self.input_scales

    def matmul(self, network, activation, name: str, weight: np.ndarray):
        """``activation @ weight.T`` for the quantized projection ``name``, in BF16.

        ``activation`` is a BF16 tensor; ``weight`` is the checkpoint's ``[out, in]`` BF16 tensor
        as raw ``uint16`` bits.
        """
        if activation.dtype != trt.bfloat16:
            raise ValueError(f"jais2 fp8 needs BF16 activations, got {activation.dtype}")
        packed, weight_scale = quantize_fp8_weight(weight)
        # trt.Weights holds a raw pointer, so the buffer must outlive the build.
        self.keep_alive.append(packed)
        constant = network.add_constant(
            packed.shape, trt.Weights(trt.DataType.FP8, packed.ctypes.data, packed.size)
        ).get_output(0)
        weight_tensor = network.add_dequantize(
            constant, _scale(network, weight_scale), trt.bfloat16
        ).get_output(0)
        activation_scale = _scale(network, self.input_scales[name])
        quantized = network.add_quantize(activation, activation_scale, trt.DataType.FP8)
        activation = network.add_dequantize(
            quantized.get_output(0), activation_scale, trt.bfloat16
        ).get_output(0)
        return network.add_matrix_multiply(
            activation, trt.MatrixOperation.NONE, weight_tensor, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)


def scale_key(config) -> str:
    """Key of this model's table in the activation-scale file, from the checkpoint config."""
    return f"jais2-h{config.width}-l{config.layers}-i{config.intermediate}"


def projections(config) -> list[str]:
    """Checkpoint names (without ``.weight``) of every quantizable projection of the graph."""
    return [
        f"model.layers.{layer}.{stem}"
        for layer in range(config.layers)
        for stem in LAYER_PROJECTIONS
    ]


def load_activation_scales(config) -> dict[str, float | None]:
    """Return the committed activation scales for this model config, or raise when none exist."""
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    try:
        table = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise RuntimeError(f"jais2 fp8 build requires {path}, which was not found") from error
    key = scale_key(config)
    if key not in table:
        raise NotImplementedError(
            f"no calibrated activation scales for {key!r}; available: {sorted(table)}. "
            f"Run {CALIBRATION_TOOL} for this model config."
        )
    return table[key]


def make_quant_context(config, weights: dict) -> Jais2QuantContext:
    """Check the stored scales against the model config and the checkpoint tensors."""
    activation_scales = load_activation_scales(config)
    names = projections(config)
    missing = sorted(set(names) - set(activation_scales))
    unused = sorted(set(activation_scales) - set(names))
    if missing or unused:
        raise ValueError(
            f"scale table {scale_key(config)!r} does not match the model: "
            f"{len(missing)} projections without an entry (first: {missing[:3]}), "
            f"{len(unused)} entries without a projection (first: {unused[:3]}). "
            f"Re-run {CALIBRATION_TOOL} for this model config."
        )
    chosen: dict[str, float] = {}
    for name in names:
        value = activation_scales[name]
        if value is None:
            continue  # stays BF16
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"activation scale of {name!r} must be a number or null")
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"activation scale of {name!r} must be finite and positive")
        if f"{name}.weight" not in weights:
            raise ValueError(f"jais2 checkpoint has no {name}.weight")
        chosen[name] = float(value)
    if not chosen:
        raise RuntimeError("jais2 fp8 matched no projection in the checkpoint")
    return Jais2QuantContext(chosen)

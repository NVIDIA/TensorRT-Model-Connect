# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Dia-owned FP8 TensorRT Q/DQ graph context.

FP8 (``quantization="fp8"``) is self-quantization of the original checkpoint, because no
ModelOpt FP8 checkpoint exists for Dia. Weights are quantized at build time, one projection
at a time, while the graph is built: ``scale = max(abs(weight)) / 448`` (448 is the largest
finite e4m3 value) with a floor of ``2**-24``. FP8 weights are never stored. The activation
scale of each projection input was calibrated once offline with ``calibrate_fp8_scales.py``
(ModelOpt ``FP8_DEFAULT_CFG``, max calibration over greedy speech generation of real
sentences) and is read from ``fp8_activation_scales.json``, one table per model config.
Users do not run calibration. Each quantized projection becomes ``activation -> Quantize ->
Dequantize -> MatMul`` with ``FP8 weight -> Dequantize`` on the other input.

Recipe (public audio and encoder-decoder recipes: matmul weights only): the self-attention
query, key, value and output projections, the cross-attention projections and the two MLP
projections of every encoder and decoder layer. The byte and audio-token embeddings, the
norms, the attention matmuls, the multichannel logits head and the DAC codec are not
quantized. A projection whose calibrated input scale is more than 20 times the median of its
kind is stored as ``null`` in the table and is not quantized.

A model config with no table, or a projection with no entry in the table (a ``null`` entry is
an explicit entry), raises and names the calibration tool: there is no silent fallback.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import ml_dtypes
import numpy as np
import tensorrt as trt

FP8_E4M3_MAX = 448.0
WEIGHT_SCALE_FLOOR = 2.0**-24
ACTIVATION_SCALES_FILENAME = "fp8_activation_scales.json"
OUTLIER_RATIO = 20.0

ATTENTION = ("q_proj", "k_proj", "v_proj", "o_proj")
ENCODER_PROJECTIONS = tuple(f"self_attention.{n}" for n in ATTENTION) + (
    "mlp.gate_up_proj",
    "mlp.down_proj",
)
DECODER_PROJECTIONS = (
    tuple(f"self_attention.{n}" for n in ATTENTION)
    + tuple(f"cross_attention.{n}" for n in ATTENTION)
    + ("mlp.gate_up_proj", "mlp.down_proj")
)


def quantize_fp8_weight(weight_fp32: np.ndarray) -> tuple[np.ndarray, float]:
    """Raw e4m3 bytes of ``weight`` and ``scale = max(max(abs(weight)) / 448, 2**-24)``."""
    weight_fp32 = np.asarray(weight_fp32, dtype=np.float32)
    amax = float(np.abs(weight_fp32).max())
    if not np.isfinite(amax):
        raise ValueError("weight tensor has no finite amax to scale from")
    scale = max(amax / FP8_E4M3_MAX, WEIGHT_SCALE_FLOOR)
    scaled = np.clip(weight_fp32 / scale, -FP8_E4M3_MAX, FP8_E4M3_MAX)
    return np.ascontiguousarray(scaled.astype(ml_dtypes.float8_e4m3fn).view(np.uint8)), scale


def _scale(network, value: float, dtype):
    data = np.asarray([value], dtype=np.float16 if dtype == trt.float16 else np.float32)
    return network.add_constant((1,), trt.Weights(data)).get_output(0)


@dataclass
class DiaQuantContext:
    """Static activation scales per projection; weights are quantized while the graph is built."""

    input_scales: dict[str, float]
    keep_alive: list = field(default_factory=list)

    @property
    def has_fp8_weights(self) -> bool:
        return bool(self.input_scales)

    def should_quantize(self, name: str) -> bool:
        return name in self.input_scales

    def matmul(self, network, activation, name: str, weight: np.ndarray):
        """``activation @ weight.T`` with an FP8 weight and the static input scale of ``name``.

        The Dequantize layers and the matmul use the type of ``activation`` (the engine's
        work type), so no cast is added.
        """
        dtype = activation.dtype
        if dtype not in (trt.float16, trt.float32):
            raise ValueError(f"dia FP8 needs fp16 or fp32 activations, got {dtype}")
        packed, weight_scale = quantize_fp8_weight(weight)
        rows, columns = packed.shape
        shape = (1,) * max(0, len(activation.shape) - 2) + (rows, columns)
        self.keep_alive.append(packed)  # trt.Weights holds a raw pointer until the build ends
        weights = network.add_constant(
            shape, trt.Weights(trt.DataType.FP8, packed.ctypes.data, rows * columns)
        ).get_output(0)
        weights = network.add_dequantize(weights, _scale(network, weight_scale, dtype), dtype)
        scale = _scale(network, self.input_scales[name], dtype)
        value = network.add_quantize(activation, scale, trt.DataType.FP8).get_output(0)
        value = network.add_dequantize(value, scale, dtype).get_output(0)
        return network.add_matrix_multiply(
            value,
            trt.MatrixOperation.NONE,
            weights.get_output(0),
            trt.MatrixOperation.TRANSPOSE,
        ).get_output(0)


def scale_key(config: dict) -> str:
    """Key of this model's table in the activation-scale file."""
    e, d = config["encoder_config"], config["decoder_config"]
    return (
        f"dia-e{e['hidden_size']}x{e['num_hidden_layers']}-i{e['intermediate_size']}"
        f"-d{d['hidden_size']}x{d['num_hidden_layers']}-i{d['intermediate_size']}"
    )


def projections(config: dict) -> list[str]:
    """Checkpoint names (without ``.weight``) of every quantizable projection."""
    return [
        f"model.encoder.layers.{i}.{stem}"
        for i in range(config["encoder_config"]["num_hidden_layers"])
        for stem in ENCODER_PROJECTIONS
    ] + [
        f"model.decoder.layers.{i}.{stem}"
        for i in range(config["decoder_config"]["num_hidden_layers"])
        for stem in DECODER_PROJECTIONS
    ]


def load_activation_scales(config: dict) -> dict[str, float | None]:
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8"))
    key = scale_key(config)
    if key not in table:
        raise NotImplementedError(
            f"no calibrated FP8 activation scales for {key!r}; available: {sorted(table)}. "
            "Run families/dia/calibrate_fp8_scales.py for this model config."
        )
    return table[key]


def make_quant_context(weights: dict, config: dict, quantization: str) -> DiaQuantContext:
    """Check the stored scales against the model and the checkpoint."""
    if quantization != "fp8":
        raise NotImplementedError(f"dia supports quantization fp8 or none; got {quantization!r}")
    table = load_activation_scales(config)
    names = projections(config)
    missing = sorted(set(names) - set(table))
    unused = sorted(set(table) - set(names))
    if missing or unused:
        raise ValueError(
            f"FP8 scale table {scale_key(config)!r} does not match the model: "
            f"{len(missing)} projections without an entry (first: {missing[:3]}), "
            f"{len(unused)} entries without a projection (first: {unused[:3]}). "
            "Re-run families/dia/calibrate_fp8_scales.py for this model config."
        )
    if any(name.endswith(("weight_scale", "input_scale")) for name in weights):
        raise ValueError(
            "the dia checkpoint is already quantized; fp8 self-quantization needs the original "
            "checkpoint"
        )
    scales = {}
    for name in names:
        value = table[name]
        if value is None:
            continue
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"FP8 activation scale of {name!r} must be finite and positive")
        if f"{name}.weight" not in weights:
            raise ValueError(f"dia checkpoint has no {name}.weight")
        scales[name] = float(value)
    if not scales:
        raise RuntimeError("dia FP8 self-quantization matched no projection in the checkpoint")
    return DiaQuantContext(scales)

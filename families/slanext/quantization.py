# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SLANeXt-owned FP8 TensorRT Q/DQ graph context.

FP8 (``quantization="fp8"``) is self-quantization of the original checkpoint, because no
FP8 checkpoint of SLANeXt is published. Weights are quantized at build time, one
projection at a time, while the graph is built: ``scale = max(abs(weight)) / 448`` (448 is
the largest finite e4m3 value) with a floor of ``2**-24``. FP8 weights are never stored.
The input scale of each projection was calibrated once offline with
``calibrate_fp8_scales.py`` (max of ``abs(input)`` / 448 over wired table images) and
is read from ``fp8_activation_scales.json``, one table per model config. Users do not run
calibration. Each quantized projection becomes ``activation -> Quantize -> Dequantize ->
MatMul`` with ``FP8 weight -> Dequantize`` on the other input.

Recipe: the two MLP projections (``mlp.lin1``, ``mlp.lin2``) of every vision encoder block,
the largest GEMMs of the model. Quantizing the attention projections too (the public ViT
recipes of ModelOpt and TensorRT) made the encoder slower than fp16 on B200 and B300 with
TensorRT 11.5, so they stay fp16. The patch embedding, positions, layer norms, attention,
convolution neck, the post convolution and the whole structure decoder (attention cell,
GRU and generator, FP32) are not quantized. A ``null`` entry in the table keeps that projection unquantized.

A model config with no table, or a projection with no entry, raises and names the
calibration tool: there is no silent fallback. The Dequantize layers and the matmul run in
the work precision of the engine.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import ml_dtypes
import numpy as np
import tensorrt as trt

from .config import VISION_TOWER

FP8_E4M3_MAX = 448.0
WEIGHT_SCALE_FLOOR = 2.0**-24
ACTIVATION_SCALES_FILENAME = "fp8_activation_scales.json"
LAYER_PROJECTIONS = ("mlp.lin1", "mlp.lin2")


def quantize_fp8_weight(weight: np.ndarray) -> tuple[np.ndarray, float]:
    """Return raw e4m3 bytes of ``weight`` and its scalar scale ``max(amax / 448, 2**-24)``."""
    weight = np.asarray(weight, dtype=np.float32)
    amax = float(np.abs(weight).max())
    if not np.isfinite(amax):
        raise ValueError("weight tensor has no finite amax to scale from")
    scale = max(amax / FP8_E4M3_MAX, WEIGHT_SCALE_FLOOR)
    scaled = np.clip(weight / scale, -FP8_E4M3_MAX, FP8_E4M3_MAX)
    return np.ascontiguousarray(scaled.astype(ml_dtypes.float8_e4m3fn).view(np.uint8)), scale


def _scale_const(network, value: float, dtype: trt.DataType):
    data = np.asarray([value], dtype=np.float16 if dtype == trt.float16 else np.float32)
    return network.add_constant((1,), trt.Weights(data)).get_output(0)


@dataclass
class SlanextQuantContext:
    """Static input scales per projection; weights are quantized while the graph is built."""

    input_scales: dict[str, float]
    keep_alive: list = field(default_factory=list)

    def should_quantize(self, name: str) -> bool:
        """True when ``name`` (for example ``backbone.vision_tower.layers.3.mlp.lin1``) is quantized."""
        return name in self.input_scales

    def matmul(self, network, activation, name: str, weight: np.ndarray):
        """``activation @ weight.T`` with an FP8 weight and the static input scale of ``name``."""
        dtype = activation.dtype
        if dtype not in (trt.float16, trt.float32):
            raise ValueError(f"slanext FP8 needs fp16 or fp32 activations, got {dtype}")
        packed, weight_scale = quantize_fp8_weight(weight)
        rows, cols = packed.shape
        shape = (1,) * (len(tuple(activation.shape)) - 2) + (rows, cols)
        # trt.Weights holds a raw pointer, so the buffer must outlive the build.
        self.keep_alive.append(packed)
        weights = trt.Weights(trt.DataType.FP8, packed.ctypes.data, rows * cols)
        constant = network.add_constant(shape, weights).get_output(0)
        dequantized_weight = network.add_dequantize(
            constant, _scale_const(network, weight_scale, dtype), dtype
        ).get_output(0)
        scale = _scale_const(network, self.input_scales[name], dtype)
        quantized = network.add_quantize(activation, scale, trt.DataType.FP8).get_output(0)
        dequantized = network.add_dequantize(quantized, scale, dtype).get_output(0)
        return network.add_matrix_multiply(
            dequantized, trt.MatrixOperation.NONE, dequantized_weight, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)


def scale_key(cfg: dict) -> str:
    """Key of this model config's table in the activation-scale file."""
    return (
        f"slanext-h{cfg['hidden_size']}-l{cfg['num_hidden_layers']}"
        f"-i{cfg['mlp_dim']}-s{cfg['image_size']}-w{cfg['window_size']}"
    )


def projections(cfg: dict) -> list[str]:
    """Checkpoint names (without ``.weight``) of every quantizable projection."""
    return [
        f"{VISION_TOWER}layers.{layer}.{stem}"
        for layer in range(cfg["num_hidden_layers"])
        for stem in LAYER_PROJECTIONS
    ]


def make_quant_context(weights: dict, cfg: dict) -> SlanextQuantContext:
    """Check the stored scales against the model config and the checkpoint."""
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8"))
    key = scale_key(cfg)
    if key not in table:
        raise NotImplementedError(
            f"no calibrated FP8 activation scales for {key!r}; available: {sorted(table)}. "
            "Run families/slanext/calibrate_fp8_scales.py for this model config."
        )
    stored, names = table[key], projections(cfg)
    missing = sorted(set(names) - set(stored))
    unused = sorted(set(stored) - set(names))
    if missing or unused:
        raise ValueError(
            f"FP8 scale table {key!r} does not match the model: {len(missing)} projections "
            f"without an entry (first: {missing[:3]}), {len(unused)} entries without a "
            f"projection (first: {unused[:3]}). Re-run "
            "families/slanext/calibrate_fp8_scales.py for this model config."
        )
    if any(name.endswith(("weight_scale", "input_scale")) for name in weights):
        raise ValueError(
            "the slanext checkpoint is already quantized; fp8 self-quantization needs "
            "the original checkpoint"
        )
    scales = {}
    for name in names:
        value = stored[name]
        if value is None:
            continue
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"FP8 activation scale of {name!r} must be finite and positive")
        if f"{name}.weight" not in weights:
            raise ValueError(f"slanext checkpoint has no {name}.weight")
        scales[name] = float(value)
    if not scales:
        raise RuntimeError("slanext FP8 matched no projection in the checkpoint")
    return SlanextQuantContext(scales)

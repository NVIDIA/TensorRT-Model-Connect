# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ColQwen2-owned FP8 self-quantization and TensorRT Q/DQ graph context.

FP8 (``quantization="fp8"``) quantizes the original checkpoint at build time; no FP8
checkpoint exists for ColQwen2 and none is stored. Weights are quantized one projection
at a time: ``scale = max(max(abs(weight)) / 448, 2**-24)`` (448 is the largest finite e4m3
value; the floor keeps an all-zero weight from getting a zero scale). The activation scale
of each projection input needs real data, so it was calibrated once offline with
``calibrate_fp8_scales.py`` (max calibration over document pages and queries) and is read
from ``fp8_activation_scales.json`` under the model config key. Users do not run
calibration.

Each quantized projection becomes::

    activation -> Quantize -> Dequantize(work type) -> MatMul
    FP8 weight -> Dequantize(work type) --------------^

A projection whose calibrated input scale is more than 20x the median of its kind is an
outlier: the table stores ``null`` for it and it stays unquantized. A model config with no
table, or a table whose projections do not match the model, is an error: there is no
silent unquantized fallback.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import ml_dtypes
import numpy as np
import tensorrt as trt

FP8_E4M3_MAX = 448.0
# Smallest weight scale: keeps an all-zero (or nearly zero) weight finite after the division.
WEIGHT_SCALE_FLOOR = 2.0**-24
ACTIVATION_SCALES_FILENAME = "fp8_activation_scales.json"
CALIBRATION_TOOL = "python -m families.colqwen2.calibrate_fp8_scales"
# A projection input scale above this multiple of the median of its kind is an outlier.
OUTLIER_RATIO = 20.0
TEXT_PREFIX = "vlm.language_model.layers"
VISION_PREFIX = "vlm.visual.blocks"
TEXT_PROJECTIONS = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)
VISION_PROJECTIONS = ("attn.qkv", "attn.proj", "mlp.fc1", "mlp.fc2")
_SUPPORTED = ("fp8",)
_SCALE_TYPES = {trt.float32: np.float32, trt.bfloat16: ml_dtypes.bfloat16}


def quantize_fp8_weight(weight: np.ndarray) -> tuple[np.ndarray, float]:
    """Raw e4m3 bytes of ``weight`` and its scale ``max(amax / 448, 2**-24)``."""
    weight = np.asarray(weight, dtype=np.float32)
    amax = float(np.abs(weight).max())
    if not np.isfinite(amax):
        raise ValueError("weight tensor has no finite amax to scale from")
    scale = max(amax / FP8_E4M3_MAX, WEIGHT_SCALE_FLOOR)
    scaled = np.clip(weight / np.float32(scale), -FP8_E4M3_MAX, FP8_E4M3_MAX)
    return np.ascontiguousarray(scaled.astype(ml_dtypes.float8_e4m3fn).view(np.uint8)), scale


@dataclass
class ColQwen2QuantContext:
    """Static activation scales per projection; weights are quantized while the graph is built."""

    input_scales: dict[str, float]
    keep_alive: list = field(default_factory=list)

    @property
    def has_fp8_weights(self) -> bool:
        return bool(self.input_scales)

    def should_quantize(self, name: str) -> bool:
        return name in self.input_scales

    def _scale(self, network, value: float, dtype):
        data = np.asarray([value], dtype=_SCALE_TYPES[dtype])
        self.keep_alive.append(data)
        weights = trt.Weights(dtype, data.ctypes.data, 1)
        return network.add_constant((1,), weights).get_output(0)

    def matmul(self, network, activation, name: str, weight: np.ndarray):
        """``activation @ weight.T`` with an FP8 weight and the static input scale of ``name``."""
        dtype = activation.dtype
        if dtype not in _SCALE_TYPES:
            raise ValueError(f"colqwen2 FP8 needs fp32 or bf16 activations, got {dtype}")
        packed, weight_scale = quantize_fp8_weight(weight)
        rows, columns = packed.shape
        shape = (1,) * max(0, len(activation.shape) - 2) + (rows, columns)
        # trt.Weights holds a raw pointer, so the buffer must outlive the build.
        self.keep_alive.append(packed)
        constant = network.add_constant(
            shape, trt.Weights(trt.DataType.FP8, packed.ctypes.data, packed.size)
        ).get_output(0)
        weight_dq = network.add_dequantize(
            constant, self._scale(network, weight_scale, dtype), dtype
        ).get_output(0)
        scale = self._scale(network, self.input_scales[name], dtype)
        quantized = network.add_quantize(activation, scale, trt.DataType.FP8).get_output(0)
        activation_dq = network.add_dequantize(quantized, scale, dtype).get_output(0)
        return network.add_matrix_multiply(
            activation_dq, trt.MatrixOperation.NONE, weight_dq, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)


def scale_key(config: dict) -> str:
    """Key of this model's table in the activation-scale file."""
    t = config["vlm_config"]["text_config"]
    v = config["vlm_config"]["vision_config"]
    return (
        f"colqwen2-h{t['hidden_size']}-l{t['num_hidden_layers']}-i{t['intermediate_size']}"
        f"-v{v['embed_dim']}x{v['depth']}"
    )


def projections(config: dict, vision: bool = True) -> list[str]:
    """Checkpoint names (without ``.weight``) of every projection the recipe may quantize."""
    t = config["vlm_config"]["text_config"]
    names = [
        f"{TEXT_PREFIX}.{i}.{stem}"
        for i in range(t["num_hidden_layers"])
        for stem in TEXT_PROJECTIONS
    ]
    if vision:
        names += [
            f"{VISION_PREFIX}.{i}.{stem}"
            for i in range(config["vlm_config"]["vision_config"]["depth"])
            for stem in VISION_PROJECTIONS
        ]
    return names


def load_activation_scales(config: dict) -> dict[str, float | None]:
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    try:
        table = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise RuntimeError(f"colqwen2 FP8 build requires {path}, which was not found") from error
    key = scale_key(config)
    if key not in table:
        raise NotImplementedError(
            f"no calibrated FP8 activation scales for {key!r}; available: {sorted(table)}. "
            f"Run {CALIBRATION_TOOL} for this model config."
        )
    return table[key]


def make_quant_context(
    weights: dict, config: dict, quantization: str, table: dict | None = None
) -> ColQwen2QuantContext:
    """Check the stored scales against the model and the checkpoint."""
    if quantization not in _SUPPORTED:
        raise NotImplementedError(
            f"colqwen2 supports quantization {list(_SUPPORTED)} or none; got {quantization!r}"
        )
    if any(name.endswith(("weight_scale", "input_scale")) for name in weights):
        raise ValueError(
            "the colqwen2 checkpoint is already quantized; fp8 self-quantization needs the "
            "original checkpoint"
        )
    table = load_activation_scales(config) if table is None else table
    names = projections(config)
    missing = sorted(set(names) - set(table))
    unused = sorted(set(table) - set(names))
    if missing or unused:
        raise ValueError(
            f"FP8 scale table {scale_key(config)!r} does not match the model: "
            f"{len(missing)} projections without an entry (first: {missing[:3]}), "
            f"{len(unused)} entries without a projection (first: {unused[:3]}). "
            f"Re-run {CALIBRATION_TOOL} for this model config."
        )
    scales = {}
    for name in names:
        value = table[name]
        if value is None:
            continue  # outlier or recipe-excluded projection, stays unquantized
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"FP8 activation scale of {name!r} must be finite and positive")
        if f"{name}.weight" not in weights:
            raise ValueError(f"colqwen2 checkpoint has no {name}.weight")
        scales[name] = float(value)
    if not scales:
        raise RuntimeError("colqwen2 FP8 self-quantization matched no projection")
    return ColQwen2QuantContext(scales)

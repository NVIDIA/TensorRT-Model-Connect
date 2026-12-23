# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""TimesFM 2.5-owned FP8 TensorRT Q/DQ graph context.

FP8 (``quantization="fp8"``) is self-quantization of the original checkpoint, because no
ModelOpt FP8 checkpoint of TimesFM 2.5 exists. Weights are quantized at build time, one
projection at a time, while the graph is built: ``scale = max(abs(weight)) / 448`` (448 is
the largest finite e4m3 value) with a floor of ``2**-24`` so a near-zero weight never gets a
zero scale. FP8 weights are never stored. The activation scale of each projection input
needs real data, so it was calibrated once offline with ``calibrate_fp8_scales.py``
(ModelOpt ``FP8_DEFAULT_CFG``, max calibration over M4 weekly, monthly, quarterly and yearly
series) and is read from ``fp8_activation_scales.json``, one table per model config. Users do
not run calibration. Each quantized projection becomes ``activation -> Quantize ->
Dequantize -> MatMul`` with ``FP8 weight -> Dequantize`` on the other input; the Dequantize
layers use the compute type of the engine (fp16 or bf16).

Recipe (the dense-transformer recipe of ModelOpt): the query, key and value projections and the
two MLP projections of every transformer layer. The attention output projection, the input and
horizon residual blocks, the normalizations and the attention matmuls are not quantized. A
projection whose calibrated input scale is more than 20 times the median of its kind is stored
as ``null`` in the table and is not quantized.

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
# Smallest weight scale: a near-zero weight would otherwise get scale 0 and NaN on 0/0.
WEIGHT_SCALE_FLOOR = 2.0**-24
ACTIVATION_SCALES_FILENAME = "fp8_activation_scales.json"

_SUPPORTED = ("fp8",)
LAYER_PROJECTIONS = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "mlp.fc1", "mlp.fc2")
# A projection whose input scale exceeds this multiple of the median of its kind stays unquantized.
OUTLIER_RATIO = 20.0


def quantize_fp8_weight(weight_fp32: np.ndarray) -> tuple[np.ndarray, float]:
    """Quantize one weight to FP8 e4m3 with a single scalar scale.

    Returns the raw fp8 bytes and ``scale = max(max(abs(weight)) / 448, 2**-24)``; the same
    scale is the dequantize scale in the engine.
    """
    weight_fp32 = np.asarray(weight_fp32, dtype=np.float32)
    amax = float(np.abs(weight_fp32).max())
    if not np.isfinite(amax):
        raise ValueError("weight tensor has no finite amax to scale from")
    scale = max(amax / FP8_E4M3_MAX, WEIGHT_SCALE_FLOOR)
    scaled = np.clip(weight_fp32 / scale, -FP8_E4M3_MAX, FP8_E4M3_MAX)
    packed = scaled.astype(ml_dtypes.float8_e4m3fn).view(np.uint8)
    return np.ascontiguousarray(packed), scale


def _scale_const(network, value: float, dtype: trt.DataType):
    """One-element constant holding a Q/DQ scale in the Dequantize output type."""
    if dtype == trt.float16:
        data = np.asarray([value], dtype=np.float16)
        return network.add_constant((1,), trt.Weights(data)).get_output(0)
    data = np.asarray([value], dtype=np.float32)
    scale = network.add_constant((1,), trt.Weights(data)).get_output(0)
    return scale if dtype == trt.float32 else network.add_cast(scale, dtype).get_output(0)


@dataclass
class TimesFm25QuantContext:
    """Static activation scales per projection; weights are quantized while the graph is built."""

    input_scales: dict[str, float]
    keep_alive: list = field(default_factory=list)
    _weights: dict = field(default_factory=dict)

    def should_quantize(self, name: str) -> bool:
        """True when ``name`` (for example ``model.layers.3.mlp.fc1``) is quantized."""
        return name in self.input_scales

    def _weight(self, network, name: str, weight: np.ndarray, dtype):
        """Dequantized FP8 weight ``[out, in]``, built once per projection and engine type."""
        key = (name, int(dtype))
        if key not in self._weights:
            packed, weight_scale = quantize_fp8_weight(weight)
            # trt.Weights holds a raw pointer, so the buffer must outlive the build.
            self.keep_alive.append(packed)
            w_fp8 = trt.Weights(trt.DataType.FP8, packed.ctypes.data, packed.size)
            constant = network.add_constant(packed.shape, w_fp8).get_output(0)
            self._weights[key] = network.add_dequantize(
                constant, _scale_const(network, weight_scale, dtype), dtype).get_output(0)
        return self._weights[key]

    def matmul(self, network, activation, name: str, weight: np.ndarray):
        """``activation @ weight.T`` with an FP8 weight and the static scale of ``name``.

        ``activation`` is 2-D in the compute type; ``weight`` is the checkpoint's
        ``[out_features, in_features]`` float32 tensor.
        """
        dtype = activation.dtype
        if dtype not in (trt.float16, trt.bfloat16):
            raise ValueError(f"timesfm2_5 FP8 needs fp16 or bf16 activations, got {dtype}")
        act_scale = _scale_const(network, self.input_scales[name], dtype)
        a_quant = network.add_quantize(activation, act_scale, trt.DataType.FP8)
        a_dequant = network.add_dequantize(a_quant.get_output(0), act_scale, dtype)
        return network.add_matrix_multiply(
            a_dequant.get_output(0), trt.MatrixOperation.NONE,
            self._weight(network, name, weight, dtype), trt.MatrixOperation.TRANSPOSE,
        ).get_output(0)


def scale_key(config: dict) -> str:
    """Key of this model's table in the activation-scale file, from the checkpoint config."""
    return (f"timesfm2_5-h{config['hidden_size']}-l{config['num_hidden_layers']}"
            f"-i{config['intermediate_size']}-p{config['patch_length']}")


def projections(config: dict) -> list[str]:
    """Checkpoint names (without ``.weight``) of every quantizable projection the graph uses."""
    return [f"model.layers.{layer}.{stem}" for layer in range(config["num_hidden_layers"])
            for stem in LAYER_PROJECTIONS]


def load_activation_scales(config: dict) -> dict[str, float | None]:
    """Return the committed activation scales for this model config, or raise when none exist."""
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    try:
        table = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise RuntimeError(f"timesfm2_5 FP8 build requires {path}, which was not found") from error
    key = scale_key(config)
    if key not in table:
        raise NotImplementedError(
            f"no calibrated FP8 activation scales for {key!r}; available: {sorted(table)}. "
            "Run families/timesfm2_5/calibrate_fp8_scales.py for this model config."
        )
    return table[key]


def make_quant_context(weights: dict, config: dict, quantization: str) -> TimesFm25QuantContext:
    """Check the stored scales against the model and the checkpoint; weights stay float32 here."""
    if quantization not in _SUPPORTED:
        raise NotImplementedError(
            f"timesfm2_5 supports quantization {list(_SUPPORTED)} or none; got {quantization!r}")
    activation_scales = load_activation_scales(config)
    names = projections(config)
    missing = sorted(set(names) - set(activation_scales))
    unused = sorted(set(activation_scales) - set(names))
    if missing or unused:
        raise ValueError(
            f"FP8 scale table {scale_key(config)!r} does not match the model: "
            f"{len(missing)} projections without an entry (first: {missing[:3]}), "
            f"{len(unused)} entries without a projection (first: {unused[:3]}). "
            "Re-run families/timesfm2_5/calibrate_fp8_scales.py for this model config."
        )
    if any(name.endswith(("weight_scale", "input_scale")) for name in weights):
        raise ValueError(
            "the timesfm2_5 checkpoint is already quantized; fp8 self-quantization needs "
            "the original checkpoint")
    scales: dict[str, float] = {}
    for name in names:
        value = activation_scales[name]
        if value is None:
            continue  # outlier projection, stays unquantized
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"FP8 activation scale of {name!r} must be finite and positive")
        if f"{name}.weight" not in weights:
            raise ValueError(f"timesfm2_5 checkpoint has no {name}.weight")
        scales[name] = float(value)
    if not scales:
        raise RuntimeError("timesfm2_5 FP8 self-quantization matched no projection in the checkpoint")
    return TimesFm25QuantContext(scales)

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Granite-Speech-5-owned FP8 TensorRT Q/DQ projections.

FP8 (``quantization="fp8"``) is self-quantization of the original checkpoint, because no
ModelOpt FP8 checkpoint exists for this model. Weights are quantized at build time, one
projection at a time, while the graph is built: ``scale = max(abs(weight)) / 448`` (448 is
the largest finite e4m3 value) with a floor of ``2**-24`` so a near-zero weight never gets a
zero scale. FP8 weights are never stored. The activation scale of each projection input needs
real data, so it was calibrated once offline with ``calibrate_fp8_scales.py`` (ModelOpt
``FP8_DEFAULT_CFG``, max calibration over LibriSpeech validation clips) and is read from
``fp8_activation_scales.json``, one table per model config. Users do not run calibration.
Each quantized projection becomes ``activation -> Quantize -> Dequantize -> MatMul`` with
``FP8 weight -> Dequantize`` on the other input, in the engine's work type, and its bias is
added after the product.

Recipe (the public audio recipes: the encoder's matrix products): the two linears of both
feed-forward modules, the query, key, value and output projections of the self-attention and
the two pointwise linears of the convolution module, in every Conformer block. The front end,
``input_linear``, the depthwise convolution, the relative-position table, the norms, the
attention products, ``out_mid`` and the CTC head are not quantized. A projection whose
calibrated input scale is more than 20 times the median of its kind (the same projection in
every block) is stored as ``null`` in the table and is not quantized.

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
LAYER_PROJECTIONS = (
    "feed_forward1.linear1",
    "feed_forward1.linear2",
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "conv.pointwise_lin1",
    "conv.pointwise_lin2",
    "feed_forward2.linear1",
    "feed_forward2.linear2",
)
# A projection whose input scale exceeds this multiple of the median of its kind stays unquantized.
OUTLIER_RATIO = 20.0
_NUMPY = {trt.float32: np.float32, trt.float16: np.float16, trt.bfloat16: ml_dtypes.bfloat16}


def in_work_type(value: float, dtype: trt.DataType) -> float:
    """``value`` rounded to ``dtype``: Q/DQ scales are constants of the Dequantize output type."""
    return float(np.asarray(value, dtype=np.float32).astype(_NUMPY[dtype]).astype(np.float32))


def quantize_fp8_weight(weight_fp32: np.ndarray, dtype: trt.DataType = trt.float32):
    """Quantize one weight to FP8 e4m3 with a single scalar scale.

    Returns the raw fp8 bytes and ``scale = max(max(abs(weight)) / 448, 2**-24)`` rounded to
    ``dtype`` (the Dequantize scale), so the bytes are exact for the scale the engine applies.
    """
    weight_fp32 = np.asarray(weight_fp32, dtype=np.float32)
    amax = float(np.abs(weight_fp32).max())
    if not np.isfinite(amax):
        raise ValueError("weight tensor has no finite amax to scale from")
    scale = in_work_type(max(amax / FP8_E4M3_MAX, WEIGHT_SCALE_FLOOR), dtype)
    scaled = np.clip(weight_fp32 / scale, -FP8_E4M3_MAX, FP8_E4M3_MAX)
    packed = scaled.astype(ml_dtypes.float8_e4m3fn).view(np.uint8)
    return np.ascontiguousarray(packed), scale


@dataclass
class GraniteSpeech5QuantContext:
    """Static activation scales per projection; weights are quantized while the graph is built."""

    input_scales: dict[str, float]
    keep_alive: list = field(default_factory=list)

    @property
    def has_fp8_weights(self) -> bool:
        return bool(self.input_scales)

    def should_quantize(self, name: str) -> bool:
        """True when ``name`` (for example ``encoder.layers.3.self_attn.q_proj``) is quantized."""
        return name in self.input_scales

    def _scale(self, network, value: float, dtype: trt.DataType):
        data = np.asarray([value], dtype=np.float32).astype(_NUMPY[dtype])
        self.keep_alive.append(data)
        weights = trt.Weights(dtype, data.ctypes.data, 1)
        return network.add_constant((1,), weights).get_output(0)

    def matmul(self, network, activation, name: str, weight: np.ndarray):
        """``activation @ weight.T`` with an FP8 weight and the static scale of ``name``."""
        dtype = activation.dtype
        if dtype not in _NUMPY:
            raise ValueError(f"granite_speech5 FP8 needs a float activation, got {dtype}")
        packed, weight_scale = quantize_fp8_weight(weight, dtype)
        out_features, in_features = packed.shape
        rank = len(tuple(activation.shape))
        shape = (1,) * max(0, rank - 2) + (out_features, in_features)
        # trt.Weights holds a raw pointer, so the buffer must outlive the build.
        self.keep_alive.append(packed)
        w_fp8 = trt.Weights(trt.DataType.FP8, packed.ctypes.data, out_features * in_features)
        w_const = network.add_constant(shape, w_fp8).get_output(0)
        w_dequant = network.add_dequantize(
            w_const, self._scale(network, weight_scale, dtype), dtype
        )
        act_scale = self._scale(network, self.input_scales[name], dtype)
        a_quant = network.add_quantize(activation, act_scale, trt.DataType.FP8)
        a_dequant = network.add_dequantize(a_quant.get_output(0), act_scale, dtype)
        return network.add_matrix_multiply(
            a_dequant.get_output(0),
            trt.MatrixOperation.NONE,
            w_dequant.get_output(0),
            trt.MatrixOperation.TRANSPOSE,
        ).get_output(0)


def scale_key(cfg) -> str:
    """Key of this model's table in the activation-scale file, from the resolved config."""
    e = cfg.encoder
    return (
        f"granite_speech5-h{e.hidden_size}-l{e.num_layers}-i{e.intermediate_size}"
        f"-a{e.attention_width}-c{e.conv_channels}"
    )


def projections(cfg) -> list[str]:
    """Checkpoint names (without ``.weight``) of every quantizable projection."""
    return [
        f"encoder.layers.{layer}.{stem}"
        for layer in range(cfg.encoder.num_layers)
        for stem in LAYER_PROJECTIONS
    ]


def load_activation_scales(cfg) -> dict[str, float | None]:
    """Return the committed activation scales for this model config, or raise when none exist."""
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    try:
        table = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise RuntimeError(
            f"granite_speech5 FP8 build requires {path}, which was not found"
        ) from error
    key = scale_key(cfg)
    if key not in table:
        raise NotImplementedError(
            f"no calibrated FP8 activation scales for {key!r}; available: {sorted(table)}. "
            "Run families/granite_speech5/calibrate_fp8_scales.py for this model config."
        )
    return table[key]


def make_quant_context(names: set[str], cfg, quantization: str) -> GraniteSpeech5QuantContext:
    """Check the stored scales against the model and the checkpoint's tensor names."""
    if quantization not in _SUPPORTED:
        raise NotImplementedError(
            f"granite_speech5 supports quantization {list(_SUPPORTED)} or none; got {quantization!r}"
        )
    activation_scales = load_activation_scales(cfg)
    wanted = projections(cfg)
    missing = sorted(set(wanted) - set(activation_scales))
    unused = sorted(set(activation_scales) - set(wanted))
    if missing or unused:
        raise ValueError(
            f"FP8 scale table {scale_key(cfg)!r} does not match the model: "
            f"{len(missing)} projections without an entry (first: {missing[:3]}), "
            f"{len(unused)} entries without a projection (first: {unused[:3]}). "
            "Re-run families/granite_speech5/calibrate_fp8_scales.py for this model config."
        )
    if any(name.endswith(("weight_scale", "input_scale")) for name in names):
        raise ValueError(
            "the granite_speech5 checkpoint is already quantized; fp8 "
            "self-quantization needs the original checkpoint"
        )
    scales: dict[str, float] = {}
    for name in wanted:
        value = activation_scales[name]
        if value is None:
            continue  # outlier projection, stays unquantized
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"FP8 activation scale of {name!r} must be finite and positive")
        if f"{name}.weight" not in names:
            raise ValueError(f"granite_speech5 checkpoint has no {name}.weight")
        scales[name] = float(value)
    if not scales:
        raise RuntimeError("granite_speech5 FP8 self-quantization matched no projection")
    return GraniteSpeech5QuantContext(scales)

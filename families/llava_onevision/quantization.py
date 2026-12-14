# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""LLaVA-OneVision-owned FP8 TensorRT Q/DQ projections of the Qwen2 decoder.

FP8 (``quantization="fp8"``) is self-quantization of the original checkpoint, because no
ModelOpt FP8 checkpoint exists for this model. Weights are quantized at build time, one
projection at a time, while the graph is built: ``scale = max(abs(weight)) / 448`` (448 is the
largest finite e4m3 value) with a floor of ``2**-24`` so a near-zero weight never gets a zero
scale. FP8 weights are never stored. The activation scale of each projection input needs real
data, so it was calibrated once offline with ``calibrate_fp8_scales.py`` (ModelOpt
``FP8_DEFAULT_CFG``, max calibration over image-text requests generated through the
Transformers model) and is read from ``fp8_activation_scales.json``, one table per model
config. Users do not run calibration. Each quantized projection becomes ``activation ->
Quantize -> Dequantize -> MatMul`` with ``FP8 weight -> Dequantize`` on the other input; the
Dequantize layers and the product are fp16.

Recipe (every official NVIDIA, Qwen and RedHat VLM FP8 checkpoint): only the language model
is quantized, that is the query, key, value and output projections and the gate, up and down
projections of every decoder layer. The SigLIP vision tower, the multimodal projector, the
token embedding, the norms, the attention products and the tied vocabulary projection are not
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
# Smallest weight scale: a near-zero weight would otherwise get scale 0 and NaN on 0/0.
WEIGHT_SCALE_FLOOR = 2.0**-24
ACTIVATION_SCALES_FILENAME = "fp8_activation_scales.json"
TEXT = "language_model.model"

_SUPPORTED = ("fp8",)
LAYER_PROJECTIONS = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)
# A projection whose input scale exceeds this multiple of the median of its kind stays unquantized.
OUTLIER_RATIO = 20.0


def quantize_fp8_weight(weight_fp32: np.ndarray) -> tuple[np.ndarray, float]:
    """Quantize one weight to FP8 e4m3 with a single scalar scale.

    Returns the raw fp8 bytes and ``scale = max(max(abs(weight)) / 448, 2**-24)`` rounded to
    fp16 (the Dequantize scale), so the bytes are exact for the scale the engine applies.
    """
    weight_fp32 = np.asarray(weight_fp32, dtype=np.float32)
    amax = float(np.abs(weight_fp32).max())
    if not np.isfinite(amax):
        raise ValueError("weight tensor has no finite amax to scale from")
    scale = float(np.float16(max(amax / FP8_E4M3_MAX, WEIGHT_SCALE_FLOOR)))
    scaled = np.clip(weight_fp32 / scale, -FP8_E4M3_MAX, FP8_E4M3_MAX)
    packed = scaled.astype(ml_dtypes.float8_e4m3fn).view(np.uint8)
    return np.ascontiguousarray(packed), scale


def _scale_const(network, value: float):
    """One-element fp16 constant holding a Q/DQ scale."""
    data = np.asarray([value], dtype=np.float16)
    return network.add_constant((1,), trt.Weights(data)).get_output(0)


@dataclass
class LlavaOnevisionQuantContext:
    """Static activation scales per projection; weights are quantized while the graph is built."""

    input_scales: dict[str, float]
    keep_alive: list = field(default_factory=list)

    @property
    def has_fp8_weights(self) -> bool:
        """True when any projection is FP8 (selects the FP8 build options)."""
        return bool(self.input_scales)

    def should_quantize(self, name: str) -> bool:
        """True when ``name`` (for example ``language_model.model.layers.3.mlp.up_proj``) is FP8."""
        return name in self.input_scales

    def matmul(self, network, activation, name: str, weight: np.ndarray):
        """fp16 ``activation @ weight.T`` with an FP8 weight and the static scale of ``name``."""
        if activation.dtype not in (trt.float16, trt.float32):
            raise ValueError(
                f"llava_onevision FP8 needs a float activation, got {activation.dtype}"
            )
        packed, weight_scale = quantize_fp8_weight(weight)
        out_features, in_features = packed.shape
        rank = len(tuple(activation.shape))
        shape = (1,) * max(0, rank - 2) + (out_features, in_features)
        # trt.Weights holds a raw pointer, so the buffer must outlive the build.
        self.keep_alive.append(packed)
        w_fp8 = trt.Weights(trt.DataType.FP8, packed.ctypes.data, out_features * in_features)
        w_const = network.add_constant(shape, w_fp8).get_output(0)
        w_dequant = network.add_dequantize(
            w_const, _scale_const(network, weight_scale), trt.float16
        )
        if activation.dtype != trt.float16:
            activation = network.add_cast(activation, trt.float16).get_output(0)
        act_scale = _scale_const(network, self.input_scales[name])
        a_quant = network.add_quantize(activation, act_scale, trt.DataType.FP8)
        a_dequant = network.add_dequantize(a_quant.get_output(0), act_scale, trt.float16)
        return network.add_matrix_multiply(
            a_dequant.get_output(0),
            trt.MatrixOperation.NONE,
            w_dequant.get_output(0),
            trt.MatrixOperation.TRANSPOSE,
        ).get_output(0)


def scale_key(cfg) -> str:
    """Key of this model's table in the activation-scale file, from the resolved config."""
    text = cfg.text
    return (
        f"llava_onevision-h{text.hidden_size}-l{text.num_hidden_layers}"
        f"-i{text.intermediate_size}-n{text.num_attention_heads}-kv{text.num_key_value_heads}"
    )


def projections(cfg) -> list[str]:
    """Checkpoint names (without ``.weight``) of every quantizable decoder projection."""
    return [
        f"{TEXT}.layers.{layer}.{stem}"
        for layer in range(cfg.text.num_hidden_layers)
        for stem in LAYER_PROJECTIONS
    ]


def load_activation_scales(cfg) -> dict[str, float | None]:
    """Return the committed activation scales for this model config, or raise when none exist."""
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    try:
        table = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise RuntimeError(
            f"llava_onevision FP8 build requires {path}, which was not found"
        ) from error
    key = scale_key(cfg)
    if key not in table:
        raise NotImplementedError(
            f"no calibrated FP8 activation scales for {key!r}; available: {sorted(table)}. "
            "Run families/llava_onevision/calibrate_fp8_scales.py for this model config."
        )
    return table[key]


def make_quant_context(names, cfg, quantization: str) -> LlavaOnevisionQuantContext:
    """Check the stored scales against the model and the checkpoint's tensor names."""
    if quantization not in _SUPPORTED:
        raise NotImplementedError(
            f"llava_onevision supports quantization {list(_SUPPORTED)} or none; "
            f"got {quantization!r}"
        )
    names = set(names)
    activation_scales = load_activation_scales(cfg)
    wanted = projections(cfg)
    missing = sorted(set(wanted) - set(activation_scales))
    unused = sorted(set(activation_scales) - set(wanted))
    if missing or unused:
        raise ValueError(
            f"FP8 scale table {scale_key(cfg)!r} does not match the model: "
            f"{len(missing)} projections without an entry (first: {missing[:3]}), "
            f"{len(unused)} entries without a projection (first: {unused[:3]}). "
            "Re-run families/llava_onevision/calibrate_fp8_scales.py for this model config."
        )
    if any(name.endswith(("weight_scale", "input_scale")) for name in names):
        raise ValueError(
            "the llava_onevision checkpoint is already quantized; fp8 self-quantization needs "
            "the original checkpoint"
        )
    scales: dict[str, float] = {}
    for name in wanted:
        value = activation_scales[name]
        if value is None:
            continue  # outlier projection, stays unquantized
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"FP8 activation scale of {name!r} must be finite and positive")
        if f"{name}.weight" not in names:
            raise ValueError(f"llava_onevision checkpoint has no {name}.weight")
        scales[name] = float(np.float16(value))
    if not scales:
        raise RuntimeError("llava_onevision FP8 self-quantization matched no projection")
    return LlavaOnevisionQuantContext(scales)

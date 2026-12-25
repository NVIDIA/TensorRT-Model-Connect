# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 (e4m3) W8A8 quantization of the GOT-OCR 2.0 Qwen2 decoder projections.

The q, k, v, gate, up and down projections of all 24 decoder layers run as
``activation -> Quantize -> Dequantize(fp16) -> MatMul`` with a static per-tensor activation scale from
``fp8_activation_scales.json`` and a per-tensor weight scale ``amax / 448`` computed from the original weights while
the engine is built. The vision tower, the projector, the attention output projection, the embedding table and the
LM head stay fp16. FP8 weights are never stored. The scales were calibrated with ``calibrate_scales.py``.
"""

import json
from pathlib import Path

import ml_dtypes
import numpy as np
import tensorrt as trt

from .checkpoint import LANGUAGE
from .config import TEXT

SCALES_PATH = Path(__file__).with_name("fp8_activation_scales.json")
FP8_MAX = 448.0
MIN_SCALE = 2.0**-24
PROJECTIONS = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)
IDENTITY = LANGUAGE + "norm.weight"
IDENTITY_VALUES = 8


def projection_names():
    """Graph names (without ``.weight``) of every quantized projection."""
    return [
        f"{LANGUAGE}layers.{layer}.{projection}"
        for layer in range(TEXT["num_hidden_layers"])
        for projection in PROJECTIONS
    ]


def fingerprint(model_type):
    """The scale-table key: the checkpoint kind and the decoder model config."""
    return (
        f"{model_type}-h{TEXT['hidden_size']}-l{TEXT['num_hidden_layers']}"
        f"-i{TEXT['intermediate_size']}"
    )


def identity(weights):
    """The first values of the final decoder norm tell checkpoints of the same model config apart."""
    return [float(value) for value in np.asarray(weights[IDENTITY], np.float32)[:IDENTITY_VALUES]]


def _positive(value):
    return type(value) in (int, float) and bool(np.isfinite(value)) and value > 0


def load_scales(model_type, weights, path=SCALES_PATH):
    """Activation scales of the calibrated checkpoint; another checkpoint raises."""
    key = fingerprint(model_type)
    entry = json.loads(Path(path).read_text()).get(key)
    if entry is None:
        raise ValueError(
            f"GOT-OCR 2.0 has no FP8 activation scales for {key}; "
            "run families/got_ocr2/calibrate_scales.py for this checkpoint"
        )
    if [np.float32(value) for value in entry["identity"]] != [
        np.float32(value) for value in identity(weights)
    ]:
        raise ValueError(
            f"GOT-OCR 2.0 FP8 activation scales of {key} belong to another checkpoint; "
            "run families/got_ocr2/calibrate_scales.py for this checkpoint"
        )
    scales = entry["scales"]
    for name in projection_names():
        if not _positive(scales.get(name)):
            raise ValueError(
                f"GOT-OCR 2.0 FP8 activation scale of {name} is missing or not a positive number"
            )
    return {name: scales[name] for name in projection_names()}


def quantize_weight(weight):
    """Per-tensor e4m3 weight bytes and their scale ``amax / 448`` (at least 2^-24)."""
    weight = np.asarray(weight, np.float32)
    if not np.isfinite(weight).all():
        raise ValueError("GOT-OCR 2.0 cannot quantize a non-finite weight")
    scale = max(float(np.abs(weight).max()) / FP8_MAX, MIN_SCALE)
    values = np.clip(weight / np.float32(scale), -FP8_MAX, FP8_MAX).astype(ml_dtypes.float8_e4m3fn)
    return np.ascontiguousarray(values.view(np.uint8)), scale


class QuantContext:
    """Builds the FP8 projections of one decoder network."""

    def __init__(self, scales):
        self.scales = scales

    def linear(self, graph, value, name, *, bias, dtype):
        """``value @ weight.T (+ bias)`` with FP8 activations and weights, Dequantize to fp16."""
        network, work = graph.net, graph.dtype
        packed, weight_scale = quantize_weight(graph.weights[name + ".weight"])
        graph.buffers.append(packed)
        weight = network.add_constant(
            packed.shape, trt.Weights(trt.DataType.FP8, packed.ctypes.data, packed.size)
        )
        weight = network.add_dequantize(
            weight.get_output(0), graph.const(np.float32([weight_scale])), work
        ).get_output(0)
        scale = graph.const(np.float32([self.scales[name]]))
        quantized = network.add_quantize(
            graph.cast(value, work), scale, trt.DataType.FP8
        ).get_output(0)
        activation = network.add_dequantize(quantized, scale, work).get_output(0)
        rank = len(value.shape)
        if rank > 2:
            weight = graph.reshape(weight, (1,) * (rank - 2) + packed.shape)
        result = graph.matmul(activation, weight, transpose_right=True)
        if bias:
            result = graph.add(
                result,
                graph.reshape(
                    graph.weight(name + ".bias", graph.np_dtype), (1,) * (rank - 1) + (-1,)
                ),
            )
        return graph.cast(result, dtype)

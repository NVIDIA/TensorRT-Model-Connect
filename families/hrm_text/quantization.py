# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 (e4m3) W8A8 quantization of the HRM-Text projections.

Every projection of both recurrent stacks (attention gate, q, k, v and output; MLP gate, up and down) runs as
``activation -> Quantize -> Dequantize(fp16) -> MatMul`` with a static per-tensor activation scale from
``fp8_activation_scales.json`` and a per-tensor weight scale ``amax / 448`` computed from the original weights while
the engine is built. The embedding table, the LM head, the norms and the recurrent state stay unquantized. FP8 weights
are never stored. The scales were calibrated with ``calibrate_scales.py``.
"""

import json
from pathlib import Path

import ml_dtypes
import numpy as np
import tensorrt as trt

SCALES_PATH = Path(__file__).with_name("fp8_activation_scales.json")
FP8_MAX = 448.0
MIN_SCALE = 2.0**-24
STACKS = ("L_module", "H_module")
PROJECTIONS = (
    "self_attn.gate_proj",
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)
IDENTITY_VALUES = 8


def projection_names(config, layers):
    """Weight names (without ``.weight``) of every quantized projection."""
    return [
        f"model.{stack}.layers.{layer}.{projection}"
        for stack in STACKS
        for layer in range(layers)
        for projection in PROJECTIONS
    ]


def fingerprint(config, layers):
    """The model config key of the scale table."""
    return (
        f"hrm_text-h{config['hidden_size']}-l{layers}-i{config['intermediate_size']}"
        f"-c{config['H_cycles']}x{config['L_cycles']}"
    )


def identity(weights):
    """The first values of ``z_L_init`` tell checkpoints of the same model config apart."""
    return [
        float(value)
        for value in np.asarray(weights["model.z_L_init"], np.float32)[:IDENTITY_VALUES]
    ]


def _positive(value):
    return type(value) in (int, float) and np.isfinite(value) and value > 0


def load_scales(config, layers, weights, path=SCALES_PATH):
    """Activation scales of the calibrated checkpoint; another model or checkpoint raises."""
    key = fingerprint(config, layers)
    entry = json.loads(Path(path).read_text()).get(key)
    if entry is None:
        raise ValueError(
            f"hrm_text has no FP8 activation scales for model config {key}; "
            "run families/hrm_text/calibrate_scales.py for this checkpoint"
        )
    if [np.float32(value) for value in entry["identity"]] != [
        np.float32(value) for value in identity(weights)
    ]:
        raise ValueError(
            f"hrm_text FP8 activation scales of {key} belong to another checkpoint; "
            "run families/hrm_text/calibrate_scales.py for this checkpoint"
        )
    scales = entry["scales"]
    for name in projection_names(config, layers):
        if not _positive(scales.get(name)):
            raise ValueError(
                f"hrm_text FP8 activation scale of {name} is missing or not a positive number"
            )
    return scales


def quantize_weight(weight):
    """Per-tensor e4m3 weight bytes and their scale ``amax / 448`` (at least 2^-24)."""
    weight = np.asarray(weight, np.float32)
    if not np.isfinite(weight).all():
        raise ValueError("hrm_text cannot quantize a non-finite weight")
    scale = max(float(np.abs(weight).max()) / FP8_MAX, MIN_SCALE)
    values = np.clip(weight / np.float32(scale), -FP8_MAX, FP8_MAX).astype(ml_dtypes.float8_e4m3fn)
    return np.ascontiguousarray(values.view(np.uint8)), scale


class QuantContext:
    """Builds the FP8 projections of one network."""

    def __init__(self, scales):
        self.scales = scales
        self.weights = {}

    def linear(self, graph, x, name):
        """``x @ weight.T`` with FP8 activations and weights, Dequantize to fp16."""
        network, dtype = graph.n, graph.dtype
        if name not in self.weights:
            packed, scale = quantize_weight(graph.w[name + ".weight"])
            graph.constants.append(packed)
            weight = network.add_constant(
                packed.shape, trt.Weights(trt.DataType.FP8, packed.ctypes.data, packed.size)
            )
            self.weights[name] = network.add_dequantize(
                weight.get_output(0), graph.constant([scale]), dtype
            ).get_output(0)
        scale = graph.constant([self.scales[name]])
        quantized = network.add_quantize(graph.cast(x, dtype), scale, trt.DataType.FP8).get_output(
            0
        )
        activation = network.add_dequantize(quantized, scale, dtype).get_output(0)
        return network.add_matrix_multiply(
            activation, trt.MatrixOperation.NONE, self.weights[name], trt.MatrixOperation.TRANSPOSE
        ).get_output(0)

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly typed graph for a single unpadded sequence.

The encoder runs in fp16 (default) or fp32. The token IDs input and the ``logits`` output keep
their types at both precisions; the RMS norms take their statistics in float32 and the
classifier head runs in float32.
"""

from __future__ import annotations

import numpy as np
import tensorrt as trt

from .config import ModelConfig

INPUT_NAME = "input_ids"
OUTPUT_NAME = "logits"
# Work type and numpy storage type of the encoder constants per build precision.
PRECISIONS = {"fp16": (trt.float16, np.float16), "fp32": (trt.float32, np.float32)}


class _Graph:
    def __init__(self, network: trt.INetworkDefinition, precision: str = "fp16", quant=None):
        self.network = network
        self.work, self.work_numpy = PRECISIONS[precision]
        self.quant = quant
        self.constants: list[np.ndarray] = []

    def constant(self, values, dtype=None):
        """A constant (of numpy type ``dtype`` if given); the buffer lives as long as the graph."""
        values = np.ascontiguousarray(values, dtype=dtype)
        self.constants.append(values)
        return self.network.add_constant(values.shape, trt.Weights(values)).get_output(0)

    def work_constant(self, values):
        return self.constant(values, self.work_numpy)

    def cast(self, tensor, dtype):
        return (
            tensor if tensor.dtype == dtype else self.network.add_cast(tensor, dtype).get_output(0)
        )

    def concat(self, tensors, axis):
        layer = self.network.add_concatenation(tensors)
        layer.axis = axis
        return layer.get_output(0)

    def reshape(self, tensor, dims, transpose=None):
        layer = self.network.add_shuffle(tensor)
        layer.reshape_dims = dims
        if transpose is not None:
            layer.second_transpose = transpose
        return layer.get_output(0)

    def slice(self, tensor, start, dims):
        layer = self.network.add_slice(tensor, start, (1,) * len(start), (1,) * len(start))
        layer.set_input(2, self.concat(dims, 0))
        return layer.get_output(0)

    def add(self, lhs, rhs):
        return self.network.add_elementwise(lhs, rhs, trt.ElementWiseOperation.SUM).get_output(0)

    def mul(self, lhs, rhs):
        return self.network.add_elementwise(lhs, rhs, trt.ElementWiseOperation.PROD).get_output(0)

    def linear(self, tensor, weights, name=None):
        """``tensor @ weights.T``; a projection named in the quantization context runs in FP8."""
        fp8_matmul = self.quant.matmul(name) if self.quant is not None and name else None
        if fp8_matmul is not None:
            return fp8_matmul(self.network, tensor)
        return self.network.add_matrix_multiply(
            tensor,
            trt.MatrixOperation.NONE,
            self.constant(weights, np.float16 if tensor.dtype == trt.float16 else np.float32),
            trt.MatrixOperation.TRANSPOSE,
        ).get_output(0)

    def rms(self, tensor, weight, eps, dtype=None):
        """RMS norm with float32 statistics; the output has type ``dtype`` (default: work type)."""
        tensor = self.cast(tensor, trt.float32)
        mean_square = self.network.add_reduce(
            self.mul(tensor, tensor), trt.ReduceOperation.AVG, 1 << 1, True
        ).get_output(0)
        variance = self.add(mean_square, self.constant(np.array([[eps]], dtype=np.float32)))
        inverse = self.network.add_unary(variance, trt.UnaryOperation.SQRT).get_output(0)
        inverse = self.network.add_unary(inverse, trt.UnaryOperation.RECIP).get_output(0)
        normed = self.mul(self.mul(tensor, inverse), self.constant(weight[None, :], np.float32))
        return self.cast(normed, self.work if dtype is None else dtype)


def _rope_tables(config: ModelConfig, max_length: int) -> tuple[np.ndarray, np.ndarray]:
    exponent = np.arange(0, config.head_dim, 2, dtype=np.float32) / config.head_dim
    inv_freq = np.reciprocal(np.power(np.float32(config.rope_theta), exponent))
    phase = np.arange(max_length, dtype=np.float32)[:, None] * inv_freq
    phase = np.concatenate((phase, phase), axis=1)
    return np.cos(phase)[None, :, :], np.sin(phase)[None, :, :]


def build_network(
    network, config: ModelConfig, weights, max_length: int, precision: str = "fp16", quant=None
) -> _Graph:
    graph = _Graph(network, precision, quant)
    ids = network.add_input(INPUT_NAME, trt.int32, (-1,))
    length = network.add_shape(ids).get_output(0)
    hidden = network.add_gather(graph.work_constant(weights["model.embed_tokens.weight"]), ids, 0)
    hidden = hidden.get_output(0)
    heads, dim = config.num_attention_heads, config.head_dim
    dim_part = graph.constant(np.array([dim], dtype=np.int64))
    half_part = graph.constant(np.array([dim // 2], dtype=np.int64))
    head_part = graph.constant(np.array([heads], dtype=np.int64))
    one = graph.constant(np.array([1], dtype=np.int64))
    cos, sin = (
        graph.slice(graph.work_constant(table), (0, 0, 0), (one, length, dim_part))
        for table in _rope_tables(config, max_length)
    )
    q_scale = graph.work_constant(np.full((1, 1, 1), dim**-0.5))

    def rotary(tensor):
        half_dims = (head_part, length, half_part)
        first = graph.slice(tensor, (0, 0, 0), half_dims)
        second = graph.slice(tensor, (0, 0, dim // 2), half_dims)
        neg_second = network.add_unary(second, trt.UnaryOperation.NEG).get_output(0)
        rotated = graph.concat([neg_second, first], 2)
        return graph.add(graph.mul(tensor, cos), graph.mul(rotated, sin))

    for index in range(config.num_hidden_layers):
        prefix = f"model.layers.{index}."
        normed = graph.rms(hidden, weights[prefix + "input_layernorm.weight"], config.rms_norm_eps)
        query, key, value = (
            graph.reshape(
                graph.linear(
                    normed,
                    weights[prefix + f"self_attn.{projection}_proj.weight"],
                    prefix + f"self_attn.{projection}_proj",
                ),
                (0, heads, dim),
                (1, 0, 2),
            )
            for projection in ("q", "k", "v")
        )
        query, key = graph.mul(rotary(query), q_scale), rotary(key)
        attention = network.add_attention(
            graph.reshape(query, (1, heads, -1, dim)),
            graph.reshape(key, (1, heads, -1, dim)),
            graph.reshape(value, (1, heads, -1, dim)),
            trt.AttentionNormalizationOp.SOFTMAX,
            False,
        )
        attention.decomposable = True
        rows = graph.reshape(attention.get_output(0), (heads, -1, dim), (1, 0, 2))
        projected = graph.linear(
            graph.reshape(rows, (0, config.hidden_size)),
            weights[prefix + "self_attn.o_proj.weight"],
            prefix + "self_attn.o_proj",
        )
        hidden = graph.add(hidden, projected)
        normed = graph.rms(
            hidden, weights[prefix + "post_attention_layernorm.weight"], config.rms_norm_eps
        )
        gate = graph.linear(
            normed, weights[prefix + "mlp.gate_proj.weight"], prefix + "mlp.gate_proj"
        )
        sigmoid = network.add_activation(gate, trt.ActivationType.SIGMOID).get_output(0)
        up = graph.linear(normed, weights[prefix + "mlp.up_proj.weight"], prefix + "mlp.up_proj")
        down = graph.linear(
            graph.mul(graph.mul(gate, sigmoid), up),
            weights[prefix + "mlp.down_proj.weight"],
            prefix + "mlp.down_proj",
        )
        hidden = graph.add(hidden, down)

    # The final norm and the small classifier head run in float32 at every precision.
    hidden = graph.rms(hidden, weights["model.norm.weight"], config.rms_norm_eps, trt.float32)
    logits = graph.add(
        graph.linear(hidden, weights["classifier.weight"]),
        graph.constant(weights["classifier.bias"][None, :], np.float32),
    )
    logits.name = OUTPUT_NAME
    network.mark_output(logits)
    return graph

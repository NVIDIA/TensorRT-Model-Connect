# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly typed single-token Cohere2 MoE decoder."""

import math

import numpy as np
import tensorrt as trt

from .checkpoint import BF16
from .config import SLIDING


EW = trt.ElementWiseOperation
M = trt.MatrixOperation
# GEMM operand type per build precision. Both keep BF16 weights and FP32 GEMM results.
PRECISIONS = {"bf16": trt.bfloat16, "fp32": trt.float32}


class Graph:
    def __init__(self, network, precision="fp32"):
        self.net = network
        self.arrays = []
        self.gemm = PRECISIONS[precision]

    def constant(self, array):
        array = np.ascontiguousarray(array)
        self.arrays.append(array)
        weights = (
            trt.Weights(trt.bfloat16, array.ctypes.data, array.size)
            if array.dtype == BF16
            else trt.Weights(array)
        )
        return self.net.add_constant(array.shape, weights).get_output(0)

    def scalar(self, value, rank, dtype=np.float32):
        return self.constant(np.full((1,) * rank, value, dtype=dtype))

    def cast(self, tensor, dtype):
        if tensor.dtype == dtype:
            return tensor
        return self.net.add_cast(tensor, dtype).get_output(0)

    def binary(self, left, right, op):
        return self.net.add_elementwise(left, right, op).get_output(0)

    def reduce(self, tensor, operation, axis, keep_dims=True):
        return self.net.add_reduce(tensor, operation, 1 << axis, keep_dims).get_output(0)

    def reshape(self, tensor, shape, transpose=None):
        layer = self.net.add_shuffle(tensor)
        layer.reshape_dims = shape
        if transpose is not None:
            layer.second_transpose = trt.Permutation(transpose)
        return layer.get_output(0)

    def matmul(self, left, right, operation=M.TRANSPOSE):
        """``left @ right`` with both operands in the GEMM type; the product is FP32."""
        product = self.net.add_matrix_multiply(
            self.cast(left, self.gemm), M.NONE, self.cast(right, self.gemm), operation
        ).get_output(0)
        return self.cast(product, trt.float32)

    def linear(self, tensor, weight):
        return self.matmul(tensor, self.constant(weight))

    def select(self, condition, yes, no):
        return self.net.add_select(condition, yes, no).get_output(0)

    def rms(self, tensor, weight, epsilon):
        tensor = self.cast(tensor, trt.float32)
        abs_value = self.net.add_unary(tensor, trt.UnaryOperation.ABS).get_output(0)
        peak = self.reduce(abs_value, trt.ReduceOperation.MAX, 1)
        scale = self.binary(peak, self.scalar(math.sqrt(epsilon), 2), EW.MAX)
        scaled = self.binary(tensor, scale, EW.DIV)
        mean_square = self.reduce(self.binary(scaled, scaled, EW.PROD), trt.ReduceOperation.AVG, 1)
        scaled_eps = self.binary(self.binary(self.scalar(epsilon, 2), scale, EW.DIV), scale, EW.DIV)
        inv = self.net.add_unary(
            self.binary(mean_square, scaled_eps, EW.SUM), trt.UnaryOperation.SQRT
        ).get_output(0)
        normalized = self.binary(scaled, inv, EW.DIV)
        gamma = self.cast(self.constant(weight.reshape(1, -1)), trt.float32)
        return self.binary(normalized, gamma, EW.PROD)

    def sigmoid(self, tensor):
        return self.net.add_activation(tensor, trt.ActivationType.SIGMOID).get_output(0)

    def swiglu(self, gate, up):
        return self.binary(self.binary(gate, self.sigmoid(gate), EW.PROD), up, EW.PROD)

    def output(self, name, tensor):
        tensor.name = name
        self.net.mark_output(tensor)


def _tables(g, cfg, length, position):
    exponents = np.arange(0, cfg.head_dim, 2, dtype=np.float32) / np.float32(cfg.head_dim)
    inverse = np.power(np.float32(cfg.rope_theta), -exponents)
    angle = np.arange(length, dtype=np.float32)[:, None] * inverse[None, :]
    return tuple(
        g.net.add_gather(g.constant(table), position, 0).get_output(0)
        for table in (np.cos(angle), np.sin(angle))
    )


def _rope(g, tensor, heads, head_dim, tables):
    pairs = g.reshape(tensor, (heads, head_dim // 2, 2))
    even = g.net.add_slice(pairs, (0, 0, 0), (heads, head_dim // 2, 1), (1, 1, 1)).get_output(0)
    odd = g.net.add_slice(pairs, (0, 0, 1), (heads, head_dim // 2, 1), (1, 1, 1)).get_output(0)
    cosine, sine = (g.reshape(t, (1, head_dim // 2, 1)) for t in tables)
    real = g.binary(g.binary(even, cosine, EW.PROD), g.binary(odd, sine, EW.PROD), EW.SUB)
    imag = g.binary(g.binary(odd, cosine, EW.PROD), g.binary(even, sine, EW.PROD), EW.SUM)
    joined = g.net.add_concatenation([real, imag])
    joined.axis = 2
    return g.reshape(joined.get_output(0), (1, heads * head_dim))


def _attention(g, cfg, index, weights, x, length, indices, position, tables):
    layer = f"model.layers.{index}.self_attn"
    q, k, v = (g.linear(x, weights.tensor(f"{layer}.{kind}_proj.weight")) for kind in "qkv")
    if cfg.uses_rope(index):
        q = _rope(g, q, cfg.heads, cfg.head_dim, tables)
        k = _rope(g, k, cfg.kv_heads, cfg.head_dim, tables)

    current = g.reshape(g.binary(indices, position, EW.EQUAL), (length, 1))
    valid = g.binary(indices, position, EW.LESS)
    valid = g.binary(valid, g.reshape(current, (length,)), EW.OR)
    if cfg.layer_types[index] == SLIDING:
        left_edge = g.binary(position, g.scalar(cfg.sliding_window, 1, np.int32), EW.SUB)
        valid = g.binary(valid, g.binary(indices, left_edge, EW.GREATER), EW.AND)
    mask = g.reshape(valid, (1, 1, 1, length))

    cache = []
    for name, value in (("k", k), ("v", v)):
        value = g.cast(value, trt.bfloat16)
        old = g.net.add_input(f"cache_{name}_{index}", trt.bfloat16, (length, cfg.kv_width))
        # An identity keeps the fresh row usable by attention as well as a network output.
        present = g.net.add_identity(value).get_output(0)
        g.output(f"present_{name}_{index}", present)
        filled = g.select(current, value, old)
        if name == "v":
            filled = g.select(
                g.reshape(valid, (length, 1)), filled, g.cast(g.scalar(0, 2), trt.bfloat16)
            )
        cache.append(
            g.reshape(
                g.reshape(filled, (length, cfg.kv_heads, cfg.head_dim), (1, 0, 2)),
                (cfg.kv_heads, 1, length, cfg.head_dim),
            )
        )

    q = g.reshape(q, (cfg.kv_heads, cfg.heads // cfg.kv_heads, 1, cfg.head_dim))
    q = g.binary(q, g.scalar(cfg.head_dim**-0.5, 4), EW.PROD)
    dots = g.matmul(q, cache[0])
    masked = g.select(mask, dots, g.scalar(-np.inf, 4))
    softmax = g.net.add_softmax(masked)
    softmax.axes = 1 << 3
    context = g.matmul(softmax.get_output(0), cache[1], M.NONE)
    return g.linear(
        g.reshape(context, (1, cfg.attention_width)), weights.tensor(f"{layer}.o_proj.weight")
    )


def _dense(g, x, weights, layer):
    gate = g.linear(x, weights.tensor(f"{layer}.gate_proj.weight"))
    up = g.linear(x, weights.tensor(f"{layer}.up_proj.weight"))
    return g.linear(g.swiglu(gate, up), weights.tensor(f"{layer}.down_proj.weight"))


def _routed(g, cfg, index, x, weights):
    logits = g.linear(x, weights.tensor(f"model.layers.{index}.mlp.gate.weight"))
    selected = g.net.add_topk(logits, trt.TopKOperation.MAX, cfg.top_k, 1 << 1)
    routes = g.reshape(g.sigmoid(selected.get_output(0)), (cfg.top_k, 1, 1))
    ids = g.reshape(selected.get_output(1), (cfg.top_k,))
    packed, down = tuple(
        g.net.add_gather(g.constant(weight), ids, 0).get_output(0)
        for weight in weights.experts(index)
    )
    projected = g.matmul(g.reshape(x, (1, 1, cfg.hidden_size)), packed)
    inner = cfg.intermediate_size
    gate, up = tuple(
        g.net.add_slice(projected, (0, 0, offset), (cfg.top_k, 1, inner), (1, 1, 1)).get_output(0)
        for offset in (0, inner)
    )
    expert_outputs = g.matmul(g.swiglu(gate, up), down)
    weighted = g.binary(expert_outputs, routes, EW.PROD)
    return g.reduce(weighted, trt.ReduceOperation.SUM, 0, keep_dims=False)


def define_network(network, cfg, weights, length, precision="bf16"):
    """Build the decoder; ``precision`` sets the GEMM operand type.

    Normalization, rotary phase, softmax, routing and the residual stream stay FP32 and the KV
    cache stays BF16 in both precisions, so the engine inputs and outputs do not change.
    """
    g = Graph(network, precision)
    token = network.add_input("token_id", trt.int32, (1,))
    position = network.add_input("position_id", trt.int32, (1,))
    indices = g.constant(np.arange(length, dtype=np.int32))
    tables = _tables(g, cfg, length, position)
    embedding = g.constant(weights.tensor("model.embed_tokens.weight"))
    hidden = g.cast(network.add_gather(embedding, token, 0).get_output(0), trt.float32)
    for index in range(len(cfg.layer_types)):
        prefix = f"model.layers.{index}"
        x = g.rms(hidden, weights.tensor(f"{prefix}.input_layernorm.weight"), cfg.rms_norm_eps)
        attention = _attention(g, cfg, index, weights, x, length, indices, position, tables)
        if index < cfg.dense_layers:
            mlp = _dense(g, x, weights, f"{prefix}.mlp")
        else:
            mlp = _routed(g, cfg, index, x, weights)
        hidden = g.binary(g.binary(hidden, attention, EW.SUM), mlp, EW.SUM)
    normalized = g.rms(hidden, weights.tensor("model.norm.weight"), cfg.rms_norm_eps)
    logits = g.binary(g.matmul(normalized, embedding), g.scalar(cfg.logit_scale, 2), EW.PROD)
    g.output("logits", logits)
    return g

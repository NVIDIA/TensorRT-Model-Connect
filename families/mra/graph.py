# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly typed fp16 or FP32 graph for the MRA masked language model."""

import math

import numpy as np
import tensorrt as trt

from .checkpoint import BLOCK_SIZE, HEADS, LAYERS, SELECTED_BLOCKS, SEQUENCE, WIDTH
from .support import PRECISIONS

EW = trt.ElementWiseOperation
REDUCE = trt.ReduceOperation
MATMUL = trt.MatrixOperation


class _Graph:
    def __init__(self, network, precision):
        self.net = network
        self.constants = []
        # GEMM precision: projections, attention products, GELU and the vocabulary
        # projection. Block selection, exponentials, normalization, layer norms and
        # the residual stream stay FP32.
        self.dtype = trt.float16 if precision == "fp16" else trt.float32
        self.np_dtype = np.float16 if precision == "fp16" else np.float32

    def constant(self, value, dtype=np.float32):
        data = np.ascontiguousarray(value, dtype=dtype)
        self.constants.append(data)
        return self.net.add_constant(data.shape, data).get_output(0)

    def scalar(self, value, rank, dtype=np.float32):
        return self.constant(np.full((1,) * rank, value), dtype)

    def cast(self, value, dtype):
        return value if value.dtype == dtype else self.net.add_cast(value, dtype).get_output(0)

    def low(self, value):
        """Cast to the GEMM precision."""
        return self.cast(value, self.dtype)

    def high(self, value):
        return self.cast(value, trt.float32)

    def ew(self, op, first, second):
        return self.net.add_elementwise(first, second, op).get_output(0)

    def add(self, first, second):
        return self.ew(EW.SUM, first, second)

    def sub(self, first, second):
        return self.ew(EW.SUB, first, second)

    def mul(self, first, second):
        return self.ew(EW.PROD, first, second)

    def div(self, first, second):
        return self.ew(EW.DIV, first, second)

    def exp(self, value):
        return self.net.add_unary(value, trt.UnaryOperation.EXP).get_output(0)

    def reduce(self, operation, value, axis, keepdims=True):
        return self.net.add_reduce(value, operation, 1 << axis, keepdims).get_output(0)

    def reshape(self, value, dims, *, before=None, after=None):
        layer = self.net.add_shuffle(value)
        if before is not None:
            layer.first_transpose = before
        layer.reshape_dims = dims
        if after is not None:
            layer.second_transpose = after
        return layer.get_output(0)

    def select(self, condition, yes, no):
        return self.net.add_select(condition, yes, no).get_output(0)

    def mm(self, first, second, *, transpose=False):
        mode = MATMUL.TRANSPOSE if transpose else MATMUL.NONE
        return self.net.add_matrix_multiply(first, MATMUL.NONE, second, mode).get_output(0)

    def linear(self, value, weights, prefix):
        """Return the projection in the GEMM precision."""
        weight = self.constant(weights[f"{prefix}.weight"], self.np_dtype)
        bias = self.constant(weights[f"{prefix}.bias"].reshape(1, -1), self.np_dtype)
        return self.add(self.mm(self.low(value), weight, transpose=True), bias)

    def norm(self, value, weights, prefix, epsilon):
        value = self.high(value)
        width = value.shape[-1]
        scale = self.constant(weights[f"{prefix}.weight"].reshape(1, width))
        bias = self.constant(weights[f"{prefix}.bias"].reshape(1, width))
        layer = self.net.add_normalization(value, scale, bias, 1 << 1)
        layer.epsilon = epsilon
        return layer.get_output(0)

    def gelu(self, value):
        dtype = self.np_dtype
        root_half = self.scalar(math.sqrt(0.5), 2, dtype)
        scaled = self.mul(value, root_half)
        erf = self.net.add_unary(scaled, trt.UnaryOperation.ERF).get_output(0)
        return self.mul(self.mul(value, self.scalar(0.5, 2, dtype)), self.add(erf, self.scalar(1, 2, dtype)))


def _project(graph, hidden, weights, prefix, mask):
    head_width = WIDTH // HEADS
    value = graph.linear(hidden, weights, prefix)
    value = graph.reshape(value, (SEQUENCE, HEADS, head_width), after=(1, 0, 2))
    return graph.mul(graph.high(value), mask)


def _attention(graph, projected, keep, keep_column):
    query, key, value = projected
    blocks = SEQUENCE // BLOCK_SIZE
    head_width = WIDTH // HEADS
    scale = graph.scalar(1 / math.sqrt(head_width), 3)
    minimum = graph.scalar(-np.finfo(np.float32).max, 3)

    mask_blocks = graph.reshape(keep, (1, blocks, BLOCK_SIZE))
    count = graph.reduce(REDUCE.SUM, mask_blocks, 2)
    denominator = graph.add(count, graph.scalar(1e-6, 3))
    centers = []
    for tensor in projected:
        grouped = graph.reshape(tensor, (HEADS, blocks, BLOCK_SIZE, head_width))
        centers.append(graph.div(graph.reduce(REDUCE.SUM, grouped, 2, False), denominator))
    coarse_query, coarse_key, coarse_value = centers

    coarse = graph.mul(graph.mm(coarse_query, coarse_key, transpose=True), scale)
    coarse_max = graph.reduce(REDUCE.MAX, coarse, 2)
    pair_count = graph.mul(count, graph.reshape(count, (1, 1, blocks)))
    empty = graph.ew(EW.LESS, pair_count, graph.scalar(0.5, 3))
    coarse = graph.select(empty, graph.sub(coarse, graph.scalar(1e4, 3)), coarse)
    normalized = graph.sub(coarse, coarse_max)

    flattened = graph.reshape(normalized, (HEADS, blocks * blocks))
    top = graph.net.add_topk(flattened, trt.TopKOperation.MAX, SELECTED_BLOCKS, 1 << 1)
    cutoff = graph.reduce(REDUCE.MIN, top.get_output(0), 1)
    below_cutoff = graph.ew(EW.LESS, flattened, cutoff)
    coarse_keep = graph.reshape(below_cutoff, (HEADS, blocks, blocks))

    # A tied cutoff suppresses every tied coarse block. Only the actual TopK
    # indices contribute fine scores, so substituting the cutoff mask is wrong.
    zeros = graph.constant(np.zeros((HEADS, blocks * blocks), dtype=np.int32), np.int32)
    ones = graph.constant(np.ones((HEADS, SELECTED_BLOCKS), dtype=np.int32), np.int32)
    scatter = graph.net.add_scatter(zeros, top.get_output(1), ones, trt.ScatterMode.ELEMENT)
    scatter.axis = 1
    fine_blocks = graph.net.add_cast(scatter.get_output(0), trt.bool).get_output(0)
    fine_blocks = graph.reshape(fine_blocks, (HEADS, blocks, 1, blocks, 1))
    dense = graph.mul(graph.high(graph.mm(graph.low(query), graph.low(key), transpose=True)), scale)
    grouped = graph.reshape(dense, (HEADS, blocks, BLOCK_SIZE, blocks, BLOCK_SIZE))
    selected = graph.select(fine_blocks, grouped, graph.scalar(-np.finfo(np.float32).max, 5))
    selected = graph.reshape(selected, (HEADS, SEQUENCE, SEQUENCE))
    fine_max = graph.reduce(REDUCE.MAX, selected, 2)

    # Merge both resolutions under one normalization. Subtract the shared max
    # before exponentiation, so neither exponent can overflow.
    per_block_max = graph.reshape(coarse_max, (HEADS, blocks, 1, 1))
    per_token_max = graph.reshape(
        graph.add(per_block_max, graph.constant(np.zeros((1, 1, BLOCK_SIZE, 1)))),
        (HEADS, SEQUENCE, 1),
    )
    maximum = graph.ew(EW.MAX, fine_max, per_token_max)
    key_keep = graph.ew(EW.GREATER, graph.reshape(keep, (1, 1, SEQUENCE)), graph.scalar(0, 3))
    fine = graph.exp(graph.sub(graph.select(key_keep, selected, minimum), maximum))

    count_by_key = graph.reshape(count, (1, 1, 1, blocks))
    coarse = graph.select(coarse_keep, coarse, minimum)
    coarse = graph.reshape(coarse, (HEADS, blocks, 1, blocks))
    maximum = graph.reshape(maximum, (HEADS, blocks, BLOCK_SIZE, 1))
    low = graph.mul(graph.exp(graph.sub(coarse, maximum)), count_by_key)
    low = graph.reshape(low, (HEADS, SEQUENCE, blocks))
    fine_values = graph.high(graph.mm(graph.low(fine), graph.low(value)))
    numerator = graph.add(fine_values, graph.mm(low, coarse_value))
    total = graph.add(graph.reduce(REDUCE.SUM, fine, 2), graph.reduce(REDUCE.SUM, low, 2))
    context = graph.mul(graph.div(numerator, graph.add(total, graph.scalar(1e-6, 3))), keep_column)
    return graph.reshape(context, (SEQUENCE, WIDTH), before=(1, 0, 2))


def build_network(network, weights, epsilon, precision="fp32"):
    if precision not in PRECISIONS:
        raise ValueError(f"MRA builds precision {PRECISIONS}, received {precision!r}")
    graph = _Graph(network, precision)
    tokens = network.add_input("input_ids", trt.int32, (SEQUENCE,))
    mask = network.add_input("attention_mask", trt.int32, (SEQUENCE,))
    keep = network.add_cast(mask, trt.float32).get_output(0)
    keep_column = graph.reshape(keep, (1, SEQUENCE, 1))

    prefix = "mra.embeddings"
    embedding = graph.constant(weights[f"{prefix}.word_embeddings.weight"], graph.np_dtype)
    hidden = graph.high(network.add_gather(embedding, tokens, 0).get_output(0))
    token_type = graph.constant(weights[f"{prefix}.token_type_embeddings.weight"])
    positions = graph.constant(weights[f"{prefix}.position_embeddings.weight"][2:])
    hidden = graph.norm(graph.add(graph.add(hidden, token_type), positions),
                        weights, f"{prefix}.LayerNorm", epsilon)
    for index in range(LAYERS):
        prefix = f"mra.encoder.layer.{index}"
        projected = [
            _project(graph, hidden, weights, f"{prefix}.attention.self.{name}", keep_column)
            for name in ("query", "key", "value")
        ]
        attention = _attention(graph, projected, keep, keep_column)
        projected_attention = graph.high(
            graph.linear(attention, weights, f"{prefix}.attention.output.dense")
        )
        hidden = graph.norm(graph.add(hidden, projected_attention),
                            weights, f"{prefix}.attention.output.LayerNorm", epsilon)
        intermediate = graph.gelu(graph.linear(hidden, weights, f"{prefix}.intermediate.dense"))
        output = graph.high(graph.linear(intermediate, weights, f"{prefix}.output.dense"))
        hidden = graph.norm(graph.add(hidden, output), weights, f"{prefix}.output.LayerNorm", epsilon)

    prefix = "cls.predictions"
    hidden = graph.gelu(graph.linear(hidden, weights, f"{prefix}.transform.dense"))
    hidden = graph.norm(hidden, weights, f"{prefix}.transform.LayerNorm", epsilon)
    bias = graph.constant(weights[f"{prefix}.bias"].reshape(1, -1), graph.np_dtype)
    output = graph.high(graph.add(graph.mm(graph.low(hidden), embedding, transpose=True), bias))
    output.name = "prediction_logits"
    network.mark_output(output)
    return graph.constants

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Build Larry Turbo's reverse-block online softmax using native TensorRT layers."""

import math

import numpy as np

from . import rtx_graph_ops as op
import tensorrt as trt


_BLOCK = 64


def _reshape(network, tensor, dims):
    layer = network.add_shuffle(tensor)
    layer.reshape_dims = dims
    return layer.get_output(0)


def _key_blocks(network, loop, rows, padded, heads, dim):
    width = heads * dim
    pad = network.add_slice(rows, (0, 0), (1, width), (1, 1))
    pad.mode = trt.SampleMode.FILL
    pad.set_input(2, op._shape_vector(network, (padded, width)))
    blocks = _reshape(network, pad.get_output(0), (-1, _BLOCK, heads, dim))
    tile = loop.add_iterator(blocks, 0, True).get_output(0)
    layout = network.add_shuffle(tile)
    layout.first_transpose = (1, 0, 2)
    layout.reshape_dims = (1, heads, _BLOCK, dim)
    return op.cast(network, layout.get_output(0), trt.float32)


def online_attention(network, q, k, v, *, heads, head_dim, name):
    """Accumulate scores and softmax state in FP32, and round value weights to BF16.

    Each iteration consumes one key tile, starting at the end of the sequence.
    This bounds the score workspace to 64 columns for every supported video length.
    """

    def binary(x, y, operation):
        return network.add_elementwise(x, y, operation).get_output(0)

    def reduce(x, operation):
        return network.add_reduce(x, operation, 8, True).get_output(0)

    def mm(x, y, transpose=False):
        right = trt.MatrixOperation.TRANSPOSE if transpose else trt.MatrixOperation.NONE
        return network.add_matrix_multiply(x, trt.MatrixOperation.NONE, y, right).get_output(0)

    def exp(x):
        return network.add_unary(x, trt.UnaryOperation.EXP).get_output(0)

    def scalar(value):
        return op.constant(network, np.full((1, 1, 1, 1), value, dtype=np.float32))

    e = trt.ElementWiseOperation
    size = op._shape_dim(network, k, 0)
    tile_size = op.constant(network, [_BLOCK], dtype=np.int64)
    count = binary(
        binary(size, op.constant(network, [_BLOCK - 1], dtype=np.int64), e.SUM),
        tile_size,
        e.FLOOR_DIV,
    )
    padded = binary(count, tile_size, e.PROD)
    loop = network.add_loop()
    trip = loop.add_trip_limit(
        _reshape(network, op.cast(network, count, trt.int32), ()), trt.TripLimit.COUNT
    )
    trip.name = name + ".online_softmax"
    key = _key_blocks(network, loop, k, padded, heads, head_dim)
    value = _key_blocks(network, loop, v, padded, heads, head_dim)

    # The last partial tile is visited first. Padded keys must never enter the denominator.
    lanes = op.constant(
        network, np.arange(_BLOCK, dtype=np.int32).reshape(1, 1, 1, _BLOCK), dtype=np.int32
    )
    i32_count = _reshape(network, op.cast(network, count, trt.int32), (1, 1, 1, 1))
    one = op.constant(network, np.ones((1, 1, 1, 1), np.int32), dtype=np.int32)
    index = loop.add_recurrence(binary(i32_count, one, e.SUB))
    index.set_input(1, binary(index.get_output(0), one, e.SUB))
    stride = op.constant(network, np.full((1, 1, 1, 1), _BLOCK, np.int32), dtype=np.int32)
    position = binary(binary(index.get_output(0), stride, e.PROD), lanes, e.SUM)
    valid = binary(
        position, _reshape(network, op.cast(network, size, trt.int32), (1, 1, 1, 1)), e.LESS
    )

    query = op.cast(network, op.rows_to_heads(network, q, heads, head_dim), trt.float32)
    zero = binary(query, scalar(0.0), e.PROD)
    row_zero = reduce(zero, trt.ReduceOperation.MAX)
    maximum = loop.add_recurrence(binary(row_zero, scalar(-np.inf), e.SUM))
    numerator = loop.add_recurrence(zero)
    denominator = loop.add_recurrence(row_zero)
    score = mm(query, key, transpose=True)
    score = network.add_select(valid, score, scalar(-np.inf)).get_output(0)
    next_max = binary(maximum.get_output(0), reduce(score, trt.ReduceOperation.MAX), e.MAX)
    scale = scalar(1.0 / math.sqrt(head_dim))
    prob = exp(binary(binary(score, scale, e.PROD), binary(next_max, scale, e.PROD), e.SUB))
    old_scale = exp(binary(binary(maximum.get_output(0), next_max, e.SUB), scale, e.PROD))
    weights = op.cast(network, op.cast(network, prob, trt.bfloat16), trt.float32)
    numerator.set_input(
        1, binary(binary(numerator.get_output(0), old_scale, e.PROD), mm(weights, value), e.SUM)
    )
    denominator.set_input(
        1,
        binary(
            binary(denominator.get_output(0), old_scale, e.PROD),
            reduce(prob, trt.ReduceOperation.SUM),
            e.SUM,
        ),
    )
    maximum.set_input(1, next_max)
    total = loop.add_loop_output(numerator.get_output(0), trt.LoopOutput.LAST_VALUE, 0).get_output(
        0
    )
    norm = loop.add_loop_output(denominator.get_output(0), trt.LoopOutput.LAST_VALUE, 0).get_output(
        0
    )
    output = op.cast(network, binary(total, norm, e.DIV), trt.bfloat16)
    return op.heads_to_rows(network, output, heads * head_dim)

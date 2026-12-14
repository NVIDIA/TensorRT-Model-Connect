# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly typed FP32 Data2Vec Audio CTC graph with a dynamic waveform length."""

import numpy as np
import tensorrt as trt

from . import config as c


def _constant(network, values):
    data = np.ascontiguousarray(values, dtype=np.float32)
    return network.add_constant(data.shape, data).get_output(0)


def _binary(network, left, right, operation):
    return network.add_elementwise(left, right, operation).get_output(0)


def _sum(network, left, right):
    return _binary(network, left, right, trt.ElementWiseOperation.SUM)


def _gelu(network, tensor):
    return network.add_activation(tensor, trt.ActivationType.GELU_ERF).get_output(0)


def _linear(network, tensor, weights, name):
    product = network.add_matrix_multiply(
        tensor, trt.MatrixOperation.NONE,
        _constant(network, weights[name + ".weight"]), trt.MatrixOperation.TRANSPOSE,
    ).get_output(0)
    return _sum(network, product, _constant(network, weights[name + ".bias"][None, :]))


def _norm(network, tensor, axis, weights=None, name=None):
    # Normalize across channels for each frame, using centered FP32 variance.
    axes = 1 << axis
    mean = network.add_reduce(tensor, trt.ReduceOperation.AVG, axes, True).get_output(0)
    centered = _binary(network, tensor, mean, trt.ElementWiseOperation.SUB)
    squared = _binary(network, centered, centered, trt.ElementWiseOperation.PROD)
    variance = network.add_reduce(squared, trt.ReduceOperation.AVG, axes, True).get_output(0)
    variance = _sum(network, variance, _constant(network, np.full((1,) * len(tensor.shape), c.EPS)))
    deviation = network.add_unary(variance, trt.UnaryOperation.SQRT).get_output(0)
    result = _binary(network, centered, deviation, trt.ElementWiseOperation.DIV)
    if weights is None:
        return result
    gamma = weights[name + ".weight"]
    shape = tuple(gamma.size if dim == axis else 1 for dim in range(len(tensor.shape)))
    scaled = _binary(
        network, result, _constant(network, gamma.reshape(shape)), trt.ElementWiseOperation.PROD,
    )
    return _sum(network, scaled, _constant(network, weights[name + ".bias"].reshape(shape)))


def _conv(network, tensor, weights, name, *, stride=1, padding=0, groups=1):
    weight = weights[name + ".weight"]
    width, _, kernel = weight.shape
    bias = weights.get(name + ".bias")
    layer = network.add_convolution_nd(
        tensor, width, (1, kernel), trt.Weights(np.ascontiguousarray(weight[:, :, None, :])),
        trt.Weights(bias) if bias is not None else trt.Weights(),
    )
    layer.stride_nd = (1, stride)
    layer.padding_nd = (0, padding)
    layer.num_groups = groups
    return layer.get_output(0)


def _to_rows(network, convolution, width):
    layer = network.add_shuffle(convolution)
    layer.first_transpose = (0, 3, 1, 2)
    layer.reshape_dims = (-1, width)
    return layer.get_output(0)


def _positional(network, rows, weights):
    layout = network.add_shuffle(rows)
    layout.first_transpose = (1, 0)
    layout.reshape_dims = (1, c.WIDTH, 1, -1)
    position = layout.get_output(0)
    for index in range(c.POS_LAYERS):
        name = f"{c.PREFIX}encoder.pos_conv_embed.layers.{index}.conv"
        position = _conv(network, position, weights, name, padding=c.POS_KERNEL // 2, groups=c.POS_GROUPS)
        position = _gelu(network, _norm(network, position, 1))
    return _sum(network, rows, _to_rows(network, position, c.WIDTH))


def _attention(network, tensor, weights, name):
    head_dim = c.WIDTH // c.HEADS
    projections = []
    for projection in ("q_proj", "k_proj", "v_proj"):
        heads = network.add_shuffle(_linear(network, tensor, weights, name + projection))
        heads.reshape_dims = (-1, c.HEADS, head_dim)
        heads.second_transpose = (1, 0, 2)
        projections.append(heads.get_output(0))

    query, key, value = projections
    scale = _constant(network, np.full((1, 1, 1), head_dim ** -0.5))
    query = _binary(network, query, scale, trt.ElementWiseOperation.PROD)
    scores = network.add_matrix_multiply(
        query, trt.MatrixOperation.NONE, key, trt.MatrixOperation.TRANSPOSE,
    ).get_output(0)
    softmax = network.add_softmax(scores)
    softmax.axes = 1 << 2
    context = network.add_matrix_multiply(
        softmax.get_output(0), trt.MatrixOperation.NONE, value, trt.MatrixOperation.NONE,
    ).get_output(0)
    merge = network.add_shuffle(context)
    merge.first_transpose = (1, 0, 2)
    merge.reshape_dims = (-1, c.WIDTH)
    return _linear(network, merge.get_output(0), weights, name + "out_proj")


def forward(network, waveform, weights):
    features = waveform
    for index, stride in enumerate(c.STRIDES):
        name = f"{c.PREFIX}feature_extractor.conv_layers.{index}."
        features = _conv(network, features, weights, name + "conv", stride=stride)
        features = _gelu(network, _norm(network, features, 1, weights, name + "layer_norm"))

    rows = _to_rows(network, features, c.CONV_CHANNELS)
    name = c.PREFIX + "feature_projection."
    rows = _norm(network, rows, 1, weights, name + "layer_norm")
    rows = _linear(network, rows, weights, name + "projection")
    rows = _norm(network, _positional(network, rows, weights), 1, weights, c.PREFIX + "encoder.layer_norm")
    for index in range(c.BLOCKS):
        name = f"{c.PREFIX}encoder.layers.{index}."
        attended = _attention(network, rows, weights, name + "attention.")
        rows = _norm(network, _sum(network, rows, attended), 1, weights, name + "layer_norm")
        hidden = _gelu(network, _linear(network, rows, weights, name + "feed_forward.intermediate_dense"))
        hidden = _linear(network, hidden, weights, name + "feed_forward.output_dense")
        rows = _norm(network, _sum(network, rows, hidden), 1, weights, name + "final_layer_norm")
    return _linear(network, rows, weights, "lm_head")

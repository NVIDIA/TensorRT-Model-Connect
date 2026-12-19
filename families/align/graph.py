# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly typed FP32 TensorRT graphs for ALIGN's two encoder towers."""

import math

import numpy as np
import tensorrt as trt

from .config import blocks

_EW = trt.ElementWiseOperation
_MM = trt.MatrixOperation
_REDUCE = trt.ReduceOperation


class Graph:
    def __init__(self, network, weights):
        self.net = network
        self.weights = weights
        self.constants = []

    def buffer(self, values):
        data = np.ascontiguousarray(values)
        self.constants.append(data)
        return data

    def constant(self, values):
        data = self.buffer(values)
        return self.net.add_constant(data.shape, data).get_output(0)

    def weight(self, name, shape):
        weight = self.weights[name]
        if weight.shape != shape or weight.dtype != np.float32:
            raise ValueError(f"Unexpected ALIGN tensor {name}: {weight.shape} {weight.dtype}")
        return weight

    def element(self, left, right, op):
        return self.net.add_elementwise(left, right, op).get_output(0)

    def reshape(self, x, shape, permutation=None):
        layer = self.net.add_shuffle(x)
        layer.reshape_dims = shape
        if permutation is not None:
            layer.second_transpose = permutation
        return layer.get_output(0)

    def conv(self, x, name, outputs, *, kernel=1, stride=1, pre=0, post=0, groups=1, bias=False):
        weight = self.weight(name + ".weight", (outputs, x.shape[1] // groups, kernel, kernel))
        offset = (
            trt.Weights(self.buffer(self.weight(name + ".bias", (outputs,))))
            if bias
            else trt.Weights()
        )
        layer = self.net.add_convolution_nd(
            x, outputs, (kernel, kernel), trt.Weights(self.buffer(weight)), offset
        )
        layer.name = name
        layer.stride_nd = (stride, stride)
        layer.pre_padding = (pre, pre)
        layer.post_padding = (post, post)
        layer.num_groups = groups
        return layer.get_output(0)

    def batch_norm(self, x, name, epsilon):
        size = (x.shape[1],)
        gamma = self.weight(name + ".weight", size).astype(np.float64)
        beta = self.weight(name + ".bias", size)
        mean = self.weight(name + ".running_mean", size)
        variance = self.weight(name + ".running_var", size).astype(np.float64)
        scale = gamma / np.sqrt(variance + epsilon)
        shift = beta - mean * scale
        layer = self.net.add_scale(
            x,
            trt.ScaleMode.CHANNEL,
            trt.Weights(self.buffer(shift.astype(np.float32))),
            trt.Weights(self.buffer(scale.astype(np.float32))),
        )
        layer.name = name
        return layer.get_output(0)

    def swish(self, x):
        sigmoid = self.net.add_activation(x, trt.ActivationType.SIGMOID).get_output(0)
        return self.element(x, sigmoid, _EW.PROD)

    def spatial_mean(self, x):
        axes = (1 << 2) | (1 << 3)
        return self.net.add_reduce(x, _REDUCE.AVG, axes, True).get_output(0)

    def linear(self, x, name, width):
        weight = self.constant(self.weight(name + ".weight", (width, x.shape[-1])))
        bias = self.constant(self.weight(name + ".bias", (width,)).reshape(1, width))
        layer = self.net.add_matrix_multiply(x, _MM.NONE, weight, _MM.TRANSPOSE)
        layer.name = name
        return self.element(layer.get_output(0), bias, _EW.SUM)

    def layer_norm(self, x, name, epsilon):
        size = (x.shape[-1],)
        gamma = self.constant(self.weight(name + ".weight", size).reshape(1, -1))
        beta = self.constant(self.weight(name + ".bias", size).reshape(1, -1))
        layer = self.net.add_normalization_v2(x, gamma, beta, 1 << 1)
        layer.name = name
        layer.epsilon = epsilon
        return layer.get_output(0)


def vision(graph, image, cfg, projection):
    prefix = "vision_model.embeddings."
    stages = blocks(cfg)
    epsilon = cfg["batch_norm_eps"]
    x = graph.conv(image, prefix + "convolution", stages[0].inputs, kernel=3, stride=2, post=1)
    x = graph.swish(graph.batch_norm(x, prefix + "batchnorm", epsilon))
    for index, block in enumerate(stages):
        base = f"vision_model.encoder.blocks.{index}."
        residual = x
        if block.expanded != block.inputs:
            x = graph.conv(x, base + "expansion.expand_conv", block.expanded)
            x = graph.swish(graph.batch_norm(x, base + "expansion.expand_bn", epsilon))
        depth = base + "depthwise_conv."
        x = graph.conv(
            x,
            depth + "depthwise_conv",
            block.expanded,
            kernel=block.kernel,
            stride=block.stride,
            pre=block.pre_padding,
            post=block.post_padding,
            groups=block.expanded,
        )
        x = graph.swish(graph.batch_norm(x, depth + "depthwise_norm", epsilon))
        gate = graph.conv(
            graph.spatial_mean(x), base + "squeeze_excite.reduce", block.squeeze, bias=True
        )
        gate = graph.conv(
            graph.swish(gate), base + "squeeze_excite.expand", block.expanded, bias=True
        )
        gate = graph.net.add_activation(gate, trt.ActivationType.SIGMOID).get_output(0)
        x = graph.element(x, gate, _EW.PROD)
        x = graph.conv(x, base + "projection.project_conv", block.outputs)
        x = graph.batch_norm(x, base + "projection.project_bn", epsilon)
        if block.residual:
            x = graph.element(x, residual, _EW.SUM)
    return graph.reshape(graph.spatial_mean(x), (1, projection))


def _attention(graph, x, mask, prefix, length, heads, width):
    head_dim = width // heads
    shape = (length, heads, head_dim)
    q, k, v = (
        graph.reshape(graph.linear(x, prefix + ".self." + name, width), shape, (1, 0, 2))
        for name in ("query", "key", "value")
    )
    scale = graph.constant(np.full((1, 1, 1), 1 / math.sqrt(head_dim), dtype=np.float32))
    q = graph.element(q, scale, _EW.PROD)
    logits = graph.net.add_matrix_multiply(q, _MM.NONE, k, _MM.TRANSPOSE).get_output(0)
    softmax = graph.net.add_softmax(graph.element(logits, mask, _EW.SUM))
    softmax.axes = 1 << 2
    context = graph.net.add_matrix_multiply(
        softmax.get_output(0), _MM.NONE, v, _MM.NONE
    ).get_output(0)
    shuffle = graph.net.add_shuffle(context)
    shuffle.first_transpose = (1, 0, 2)
    shuffle.reshape_dims = (length, width)
    return graph.linear(shuffle.get_output(0), prefix + ".output.dense", width)


def text(graph, ids, mask, cfg, length, projection):
    width = cfg["hidden_size"]
    epsilon = cfg["layer_norm_eps"]
    prefix = "text_model.embeddings."
    table = graph.constant(
        graph.weight(prefix + "word_embeddings.weight", (cfg["vocab_size"], width))
    )
    positions = graph.weight(
        prefix + "position_embeddings.weight", (cfg["max_position_embeddings"], width)
    )[:length]
    token_type = graph.weight(
        prefix + "token_type_embeddings.weight", (cfg["type_vocab_size"], width)
    )[0]
    x = graph.net.add_gather(table, ids, 0).get_output(0)
    x = graph.element(x, graph.constant(token_type.reshape(1, width)), _EW.SUM)
    x = graph.element(x, graph.constant(positions), _EW.SUM)
    x = graph.layer_norm(x, prefix + "LayerNorm", epsilon)
    for index in range(cfg["num_hidden_layers"]):
        base = f"text_model.encoder.layer.{index}."
        attended = _attention(
            graph, x, mask, base + "attention", length, cfg["num_attention_heads"], width
        )
        x = graph.layer_norm(
            graph.element(x, attended, _EW.SUM), base + "attention.output.LayerNorm", epsilon
        )
        hidden = graph.linear(x, base + "intermediate.dense", cfg["intermediate_size"])
        hidden = graph.net.add_activation(hidden, trt.ActivationType.GELU_ERF).get_output(0)
        hidden = graph.linear(hidden, base + "output.dense", width)
        x = graph.layer_norm(graph.element(x, hidden, _EW.SUM), base + "output.LayerNorm", epsilon)
    cls = graph.net.add_slice(x, (0, 0), (1, width), (1, 1)).get_output(0)
    return graph.linear(cls, "text_projection", projection)

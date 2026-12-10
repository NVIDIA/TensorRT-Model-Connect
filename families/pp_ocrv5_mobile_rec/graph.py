# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly typed FP32 PP-LCNetV3 and SVTR graphs."""

import numpy as np
import tensorrt as trt

from .support import BLOCKS, CLASSES, FEATURES
from .weights import normalized_conv, read_tensor, rep_conv


class _Graph:
    def __init__(self, network, weights):
        self.network = network
        self.weights = weights
        self.constants = []

    def weight(self, key, shape):
        return read_tensor(self.weights, key, shape)

    def constant(self, value):
        array = np.ascontiguousarray(value)
        self.constants.append(array)
        return self.network.add_constant(array.shape, array).get_output(0)

    def conv(self, x, kernel_bias, stride=(1, 1), groups=1):
        kernel, bias = (np.ascontiguousarray(x) for x in kernel_bias)
        self.constants.extend((kernel, bias))
        layer = self.network.add_convolution_nd(x, kernel.shape[0], kernel.shape[2:], kernel, bias)
        layer.stride_nd = stride
        layer.padding_nd = tuple(size // 2 for size in kernel.shape[2:])
        layer.num_groups = groups
        return layer.get_output(0)

    def combine(self, x, y, operation=trt.ElementWiseOperation.SUM):
        return self.network.add_elementwise(x, y, operation).get_output(0)

    def multiply(self, x, y):
        return self.combine(x, y, trt.ElementWiseOperation.PROD)

    def activate(self, x, kind, hard=False):
        layer = self.network.add_activation(x, kind)
        if hard:
            layer.alpha = 1.0 / 6.0
            layer.beta = 0.5
        return layer.get_output(0)

    def silu(self, x):
        return self.multiply(x, self.activate(x, trt.ActivationType.SIGMOID))

    def squeeze_excitation(self, x, path, channels):
        avg = self.network.add_reduce(x, trt.ReduceOperation.AVG, 0b1100, True).get_output(0)
        narrow = channels // 4
        k0 = self.weight(path + ".0.weight", (narrow, channels, 1, 1))
        b0 = self.weight(path + ".0.bias", (narrow,))
        k2 = self.weight(path + ".2.weight", (channels, narrow, 1, 1))
        b2 = self.weight(path + ".2.bias", (channels,))
        gate = self.activate(self.conv(avg, (k0, b0)), trt.ActivationType.RELU)
        gate = self.activate(self.conv(gate, (k2, b2)), trt.ActivationType.HARD_SIGMOID, hard=True)
        return self.multiply(x, gate)

    def rep_layer(self, x, path, shape, stride, groups):
        identity = shape[0] == shape[1] * groups and stride == 1
        kernel_bias = rep_conv(self.weights, path, shape, identity)
        x = self.conv(
            x, kernel_bias, (stride, stride) if isinstance(stride, int) else tuple(stride), groups
        )
        if stride == 2:
            return x
        # Hardswish uses the same gate as squeeze-excitation, followed by a learned affine.
        hardswish = self.multiply(x, self.activate(x, trt.ActivationType.HARD_SIGMOID, hard=True))
        scale = self.constant(self.weight(path + ".act.lab.scale", (1,)).reshape(1, 1, 1, 1))
        bias = self.constant(self.weight(path + ".act.lab.bias", (1,)).reshape(1, 1, 1, 1))
        return self.combine(self.multiply(hardswish, scale), bias)

    def backbone_block(self, x, path, specification):
        size, in_channels, out_channels, stride, use_se = specification
        in_channels = _channels(in_channels)
        out_channels = _channels(out_channels)
        x = self.rep_layer(
            x, path + ".depthwise_convolution", (in_channels, 1, size, size), stride, in_channels
        )
        if use_se:
            x = self.squeeze_excitation(
                x, path + ".squeeze_excitation_module.convolutions", in_channels
            )
        return self.rep_layer(
            x, path + ".pointwise_convolution", (out_channels, in_channels, 1, 1), 1, 1
        )

    def backbone(self, pixels):
        prefix = "model.backbone.encoder"
        pixels = self.conv(
            pixels,
            normalized_conv(self.weights, prefix + ".convolution", (16, 3, 3, 3)),
            stride=(2, 2),
        )
        for stage, blocks in enumerate(BLOCKS):
            for index, specification in enumerate(blocks):
                path = f"{prefix}.blocks.{stage}.layers.{index}"
                pixels = self.backbone_block(pixels, path, specification)
        pool = self.network.add_pooling_nd(pixels, trt.PoolingType.AVERAGE, (3, 2))
        pool.stride_nd = (3, 2)
        return pool.get_output(0)

    def reshape(self, x, shape, *, first=None, second=None):
        layer = self.network.add_shuffle(x)
        if first is not None:
            layer.first_transpose = first
        layer.reshape_dims = shape
        if second is not None:
            layer.second_transpose = second
        return layer.get_output(0)

    def linear(self, x, path, in_channels, out_channels):
        weight = self.constant(
            self.weight(path + ".weight", (out_channels, in_channels))[None, ...]
        )
        bias = self.constant(self.weight(path + ".bias", (out_channels,))[None, None, :])
        product = self.matmul(x, weight, transpose=True)
        return self.combine(product, bias)

    def matmul(self, x, y, transpose=False):
        op = trt.MatrixOperation.TRANSPOSE if transpose else trt.MatrixOperation.NONE
        return self.network.add_matrix_multiply(x, trt.MatrixOperation.NONE, y, op).get_output(0)

    def norm(self, x, path):
        scale = self.constant(self.weight(path + ".weight", (120,))[None, None, :])
        bias = self.constant(self.weight(path + ".bias", (120,))[None, None, :])
        layer = self.network.add_normalization(x, scale, bias, 1 << 2)
        layer.epsilon = 1e-6
        return layer.get_output(0)

    def attention(self, x, path):
        packed = self.reshape(self.linear(x, path + ".qkv", 120, 360), (1, -1, 3, 8, 15))
        heads = []
        for index in range(3):
            selector = self.constant(np.array([index], dtype=np.int32))
            value = self.network.add_gather(packed, selector, 2).get_output(0)
            heads.append(self.reshape(value, (1, -1, 8, 15), second=(0, 2, 1, 3)))
        query, key, value = heads
        score = self.matmul(query, key, transpose=True)
        score = self.multiply(score, self.constant(np.full((1, 1, 1, 1), 15**-0.5, np.float32)))
        softmax = self.network.add_softmax(score)
        softmax.axes = 1 << 3
        context = self.matmul(softmax.get_output(0), value)
        context = self.reshape(context, (1, -1, 120), first=(0, 2, 1, 3))
        return self.linear(context, path + ".projection", 120, 120)

    def svtr_block(self, x, path):
        attention = self.attention(self.norm(x, path + ".layer_norm1"), path + ".self_attn")
        x = self.combine(x, attention)
        dense = self.norm(x, path + ".layer_norm2")
        dense = self.silu(self.linear(dense, path + ".mlp.fc1", 120, 240))
        return self.combine(x, self.linear(dense, path + ".mlp.fc2", 240, 120))

    def head_conv(self, x, index, shape):
        path = f"head.encoder.conv_block.{index}"
        return self.silu(self.conv(x, normalized_conv(self.weights, path, shape)))

    def recognize(self, backbone):
        x = self.head_conv(backbone, 0, (60, FEATURES, 1, 3))
        x = self.head_conv(x, 1, (120, 60, 1, 1))
        x = self.reshape(x, (1, 120, -1), second=(0, 2, 1))
        for index in range(2):
            x = self.svtr_block(x, f"head.encoder.svtr_block.{index}")
        x = self.norm(x, "head.encoder.norm")
        x = self.reshape(x, (1, 120, 1, -1), first=(0, 2, 1))
        x = self.head_conv(x, 2, (FEATURES, 120, 1, 1))
        merged = self.network.add_concatenation([backbone, x])
        merged.axis = 1
        x = self.head_conv(merged.get_output(0), 3, (60, 2 * FEATURES, 1, 3))
        x = self.head_conv(x, 4, (120, 60, 1, 1))
        x = self.reshape(x, (1, 120, -1), second=(0, 2, 1))
        return self.linear(x, "head.head", 120, CLASSES)


def _channels(original):
    scaled = original * 0.95
    rounded = max(16, int(scaled + 8) // 16 * 16)
    return rounded + 16 if rounded < 0.9 * scaled else rounded


def add_graph(network, pixels, weights, recognize):
    graph = _Graph(network, weights)
    features = graph.backbone(pixels)
    if recognize:
        output = graph.recognize(features)
    else:
        output = graph.reshape(features, (1, FEATURES, -1), second=(0, 2, 1))
    return output, graph.constants

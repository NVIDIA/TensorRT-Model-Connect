# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly typed TensorRT graph for SwiftFormer XS."""

import numpy as np
import tensorrt as trt

from .checkpoint import (
    CLASSES,
    DEPTHS,
    ENCODER,
    IMAGE_SIZE,
    STEM,
    WIDTHS,
    _float32,
    batch_norm_affine,
    fold_batch_norm,
)

CHANNEL_AXIS = 1 << 1
SPATIAL_AXES = (1 << 2) | (1 << 3)
ADD = trt.ElementWiseOperation.SUM
MUL = trt.ElementWiseOperation.PROD


def _output(layer):
    if layer is None:
        raise RuntimeError("TensorRT rejected a SwiftFormer layer")
    tensor = layer.get_output(0)
    if tensor.dtype != trt.float32:
        raise RuntimeError("SwiftFormer requires FP32 intermediates")
    return tensor


class _Graph:
    def __init__(self, network, weights):
        self.network = network
        self.weights = weights
        self.buffers: list[np.ndarray] = []

    def constant(self, value):
        array = np.ascontiguousarray(value, dtype=np.float32).reshape(1, -1, 1, 1)
        self.buffers.append(array)
        return _output(self.network.add_constant(array.shape, array))

    def binary(self, left, right, operation):
        return _output(self.network.add_elementwise(left, right, operation))

    def unary(self, value, operation):
        return _output(self.network.add_unary(value, operation))

    def reduce(self, value, operation, axes):
        return _output(self.network.add_reduce(value, operation, axes, True))

    def conv(self, value, name, *, norm=None, stride=1, padding=0, groups=1):
        if norm is None:
            kernel = self.weights[f"{name}.weight"]
            bias = self.weights[f"{name}.bias"]
        else:
            kernel, bias = fold_batch_norm(self.weights, name, norm)
        # A channel-linear map applies the same projection independently at every pixel.
        if kernel.ndim == 2:
            kernel = kernel[:, :, None, None]
        self.buffers.extend((kernel, bias))
        layer = self.network.add_convolution_nd(
            value, kernel.shape[0], kernel.shape[2:], kernel, bias
        )
        if layer is None:
            raise RuntimeError(f"TensorRT rejected SwiftFormer convolution {name}")
        layer.name = name
        layer.stride_nd = (stride, stride)
        layer.padding_nd = (padding, padding)
        layer.num_groups = groups
        return _output(layer)

    def normalize(self, value, name):
        gain, bias = batch_norm_affine(self.weights, name)
        scaled = self.binary(value, self.constant(_float32(gain)), MUL)
        return self.binary(scaled, self.constant(_float32(bias)), ADD)

    def gelu(self, value):
        argument = self.binary(value, self.constant(2**-0.5), MUL)
        gate = self.binary(self.unary(argument, trt.UnaryOperation.ERF), self.constant(1), ADD)
        return self.binary(self.binary(value, self.constant(0.5), MUL), gate, MUL)

    def residual(self, value, delta, scale):
        correction = self.binary(delta, self.constant(self.weights[scale]), MUL)
        return self.binary(value, correction, ADD)

    def local(self, value, name, width):
        hidden = self.conv(
            value, f"{name}.depth_wise_conv", norm=f"{name}.norm", padding=1, groups=width
        )
        hidden = self.gelu(self.conv(hidden, f"{name}.point_wise_conv1"))
        hidden = self.conv(hidden, f"{name}.point_wise_conv2")
        return self.residual(value, hidden, f"{name}.layer_scale")

    def unit_channels(self, value):
        square = self.binary(value, value, MUL)
        energy = self.reduce(square, trt.ReduceOperation.SUM, CHANNEL_AXIS)
        norm = self.unary(energy, trt.UnaryOperation.SQRT)
        denominator = self.binary(norm, self.constant(1e-12), trt.ElementWiseOperation.MAX)
        return self.binary(value, denominator, trt.ElementWiseOperation.DIV)

    def attention_block(self, value, name, width):
        value = self.local(value, f"{name}.local_representation", width)
        attention = f"{name}.attn"
        query = self.unit_channels(self.conv(value, f"{attention}.to_query"))
        key = self.unit_channels(self.conv(value, f"{attention}.to_key"))
        # Transformers softmaxes query @ w_g on the singleton feature axis.
        # Its weight is one at each spatial position, so the global query is a sum.
        global_query = self.reduce(query, trt.ReduceOperation.SUM, SPATIAL_AXES)
        interaction = self.binary(global_query, key, MUL)
        projected = self.binary(self.conv(interaction, f"{attention}.proj"), query, ADD)
        attended = self.conv(projected, f"{attention}.final")
        value = self.residual(value, attended, f"{name}.layer_scale_1")
        mlp = self.normalize(value, f"{name}.linear.norm1")
        mlp = self.gelu(self.conv(mlp, f"{name}.linear.fc1"))
        mlp = self.conv(mlp, f"{name}.linear.fc2")
        return self.residual(value, mlp, f"{name}.layer_scale_2")

    def classifier(self, pixels):
        value = pixels
        for conv, norm in ((0, 1), (3, 4)):
            value = self.conv(value, f"{STEM}.{conv}", norm=f"{STEM}.{norm}", stride=2, padding=1)
            value = _output(self.network.add_activation(value, trt.ActivationType.RELU))
        for index, (width, depth) in enumerate(zip(WIDTHS, DEPTHS, strict=True)):
            if index:
                down = f"{ENCODER}.{2 * index - 1}"
                value = self.conv(value, f"{down}.proj", norm=f"{down}.norm", stride=2, padding=1)
            stage = f"{ENCODER}.{2 * index}.blocks"
            for block in range(depth - 1):
                value = self.local(value, f"{stage}.{block}", width)
            value = self.attention_block(value, f"{stage}.{depth - 1}", width)
        pooled = self.reduce(self.normalize(value, "norm"), trt.ReduceOperation.AVG, SPATIAL_AXES)
        head = self.binary(self.conv(pooled, "head"), self.constant(0.5), MUL)
        distillation = self.binary(self.conv(pooled, "dist_head"), self.constant(0.5), MUL)
        return self.binary(head, distillation, ADD)


def build_engine(weights, verbose):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    # TensorRT 11 networks are strongly typed by default.
    network = builder.create_network()
    config = builder.create_builder_config()
    config.builder_optimization_level = 3
    config.clear_flag(trt.BuilderFlag.TF32)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    pixels = network.add_input("pixel_values", trt.float32, (1, 3, IMAGE_SIZE, IMAGE_SIZE))
    if pixels is None:
        raise RuntimeError("TensorRT rejected SwiftFormer input")
    # Keep temporary weight buffers alive until TensorRT has serialized the plan.
    graph = _Graph(network, weights)
    value = graph.classifier(pixels)
    reshape = network.add_shuffle(value)
    if reshape is None:
        raise RuntimeError("TensorRT rejected SwiftFormer output shape")
    reshape.reshape_dims = (1, CLASSES)
    logits = _output(reshape)
    logits.name = "logits"
    network.mark_output(logits)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("TensorRT could not serialize SwiftFormer XS")
    return bytes(plan)

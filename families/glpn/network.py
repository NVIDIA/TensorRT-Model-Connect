# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Strongly typed GLPN encoder network."""

import numpy as np
import tensorrt as trt

from .model import DEPTHS, HEADS, LAYER_NORM_EPSILON, PATCHES, REDUCTIONS, STRIDES


class EncoderGraph:
    def __init__(self, network, weights):
        self.network = network
        self.weights = weights
        self.constants = []

    def constant(self, values):
        array = np.ascontiguousarray(values, dtype=np.float32)
        self.constants.append(array)
        return self.network.add_constant(array.shape, trt.Weights(array)).get_output(0)

    def scalar(self, value, rank):
        return self.constant(np.full((1,) * rank, value, dtype=np.float32))

    def binary(self, left, right, operation):
        return self.network.add_elementwise(left, right, operation).get_output(0)

    def add(self, left, right):
        return self.binary(left, right, trt.ElementWiseOperation.SUM)

    def multiply(self, left, right):
        return self.binary(left, right, trt.ElementWiseOperation.PROD)

    def matmul(self, left, right, *, transpose_right=False):
        op = trt.MatrixOperation
        return self.network.add_matrix_multiply(
            left, op.NONE, right, op.TRANSPOSE if transpose_right else op.NONE
        ).get_output(0)

    def affine(self, source, name):
        weight = self.constant(self.weights[name + ".weight"][None])
        bias = self.constant(self.weights[name + ".bias"][None, None])
        return self.add(self.matmul(source, weight, transpose_right=True), bias)

    def normalization(self, source, name):
        scale = self.constant(self.weights[name + ".weight"][None, None])
        bias = self.constant(self.weights[name + ".bias"][None, None])
        layer = self.network.add_normalization(source, scale, bias, 1 << 2)
        layer.epsilon = LAYER_NORM_EPSILON
        return layer.get_output(0)

    def convolution(self, source, name, stride=1, padding=0, groups=1):
        weight = self.weights[name + ".weight"]
        bias = self.weights[name + ".bias"]
        layer = self.network.add_convolution_nd(
            source, weight.shape[0], weight.shape[2:], trt.Weights(weight), trt.Weights(bias)
        )
        layer.stride_nd = (stride, stride)
        layer.padding_nd = (padding, padding)
        layer.num_groups = groups
        return layer.get_output(0)

    def reshape(self, source, shape, *, first=None, second=None):
        layer = self.network.add_shuffle(source)
        if first is not None:
            layer.first_transpose = first
        layer.reshape_dims = shape
        if second is not None:
            layer.second_transpose = second
        return layer.get_output(0)

    def to_tokens(self, source):
        _, channels, height, width = source.shape
        return self.reshape(source, (1, height * width, channels), first=(0, 2, 3, 1))

    def to_grid(self, source, height, width):
        return self.reshape(source, (1, height, width, source.shape[-1]), second=(0, 3, 1, 2))

    def attention(self, tokens, prefix, heads, reduction, height, width):
        name = prefix + ".self"
        channels = tokens.shape[-1]
        head_size = channels // heads

        def project_heads(source, projection):
            projected = self.affine(source, f"{name}.{projection}")
            return self.reshape(
                projected, (1, source.shape[1], heads, head_size), second=(0, 2, 1, 3)
            )

        query = project_heads(tokens, "query")
        sequence = tokens
        if reduction > 1:
            spatial = self.to_grid(tokens, height, width)
            reduced = self.convolution(spatial, name + ".sr", stride=reduction)
            sequence = self.normalization(self.to_tokens(reduced), name + ".layer_norm")
        key = project_heads(sequence, "key")
        value = project_heads(sequence, "value")
        context = self.attention_context(query, key, value, head_size)
        rows = self.reshape(context, tuple(tokens.shape), first=(0, 2, 1, 3))
        return self.affine(rows, prefix + ".output.dense")

    def attention_context(self, query, key, value, head_size):
        # The network and both matrix products are FP32, including the softmax reduction.
        logits = self.matmul(query, key, transpose_right=True)
        scaled = self.multiply(logits, self.scalar(head_size ** -0.5, 4))
        softmax = self.network.add_softmax(scaled)
        softmax.axes = 1 << 3
        return self.matmul(softmax.get_output(0), value)

    def gelu(self, source):
        rank = len(source.shape)
        scaled = self.multiply(source, self.scalar(2 ** -0.5, rank))
        cdf = self.network.add_unary(scaled, trt.UnaryOperation.ERF).get_output(0)
        cdf = self.multiply(self.add(cdf, self.scalar(1, rank)), self.scalar(0.5, rank))
        return self.multiply(source, cdf)

    def block(self, tokens, name, heads, reduction, height, width):
        normalized = self.normalization(tokens, name + ".layer_norm_1")
        attended = self.attention(normalized, name + ".attention", heads, reduction, height, width)
        residual = self.add(tokens, attended)
        normalized = self.normalization(residual, name + ".layer_norm_2")
        expanded = self.affine(normalized, name + ".mlp.dense1")
        mixed = self.convolution(
            self.to_grid(expanded, height, width),
            name + ".mlp.dwconv.dwconv",
            padding=1,
            groups=expanded.shape[-1],
        )
        return self.add(residual, self.affine(self.gelu(self.to_tokens(mixed)), name + ".mlp.dense2"))

    def stage(self, source, index, height, width):
        stem = f"patch_embeddings.{index}"
        patch = PATCHES[index]
        image = self.convolution(source, stem + ".proj", STRIDES[index], padding=patch // 2)
        tokens = self.normalization(self.to_tokens(image), stem + ".layer_norm")
        for block in range(DEPTHS[index]):
            tokens = self.block(tokens, f"block.{index}.{block}", HEADS[index],
                                REDUCTIONS[index], height, width)
        tokens = self.normalization(tokens, f"layer_norm.{index}")
        return self.to_grid(tokens, height, width)


def build_plan(weights, height, width, shapes, *, verbose=False):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    config = builder.create_builder_config()
    config.builder_optimization_level = 3
    config.clear_flag(trt.BuilderFlag.TF32)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 8 * 1024 ** 3)
    graph = EncoderGraph(network, weights)
    source = network.add_input("pixel_values", trt.float32, (1, 3, height, width))
    for index, expected in enumerate(shapes):
        source = graph.stage(source, index, expected[2], expected[3])
        if tuple(source.shape) != expected or source.dtype != trt.float32:
            raise RuntimeError(f"GLPN stage {index + 1} has invalid TensorRT output geometry or dtype")
        source.name = f"stage_{index + 1}"
        network.mark_output(source)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("GLPN TensorRT engine build failed")
    return bytes(plan)

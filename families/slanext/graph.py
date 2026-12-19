# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP32 tensor operators for the SLANeXt encoder and decoder."""

import numpy as np
import tensorrt as trt


class Graph:
    """Family-owned mathematical operators and constant-buffer lifetimes."""

    def __init__(self, network, weights):
        self.net, self.weights = network, weights
        self.buffers, self.constants = [], {}

    def const(self, values):
        shape = np.asarray(values).shape
        values = np.ascontiguousarray(values)
        self.buffers.append(values)
        return self.net.add_constant(shape, trt.Weights(values)).get_output(0)

    def weight(self, name):
        if name not in self.constants:
            self.constants[name] = self.const(np.asarray(self.weights[name], dtype=np.float32))
        return self.constants[name]

    def op(self, left, right, kind):
        return self.net.add_elementwise(left, right, kind).get_output(0)

    def scalar(self, value, factor):
        return self.op(
            value,
            self.const(np.full((1,) * len(value.shape), factor, np.float32)),
            trt.ElementWiseOperation.PROD,
        )

    def add(self, left, right):
        return self.op(left, right, trt.ElementWiseOperation.SUM)

    def reshape(self, value, shape):
        layer = self.net.add_shuffle(value)
        layer.reshape_dims = shape
        return layer.get_output(0)

    def transpose(self, value, order):
        layer = self.net.add_shuffle(value)
        layer.second_transpose = order
        return layer.get_output(0)

    def gather(self, value, indices, axis=0):
        if isinstance(indices, (int, np.ndarray)):
            indices = self.const(np.asarray(indices, dtype=np.int32))
        return self.net.add_gather(value, indices, axis).get_output(0)

    def linear(self, value, name, *, bias=False):
        weight = self.weight(name + ".weight")
        rank = len(value.shape)
        weight = self.reshape(weight, (1,) * (rank - 2) + tuple(weight.shape))
        result = self.matmul(value, weight, transpose_right=True)
        if bias:
            result = self.add(
                result, self.reshape(self.weight(name + ".bias"), (1,) * (rank - 1) + (-1,))
            )
        return result

    def matmul(self, left, right, *, transpose_right=False):
        right_op = trt.MatrixOperation.TRANSPOSE if transpose_right else trt.MatrixOperation.NONE
        return self.net.add_matrix_multiply(
            left, trt.MatrixOperation.NONE, right, right_op
        ).get_output(0)

    def gelu(self, value):
        scaled = self.scalar(value, 2.0**-0.5)
        erf = self.net.add_unary(scaled, trt.UnaryOperation.ERF).get_output(0)
        offset = self.add(erf, self.const(np.ones((1,) * len(value.shape), np.float32)))
        return self.op(self.scalar(value, 0.5), offset, trt.ElementWiseOperation.PROD)

    def mark(self, value, name):
        value.name = name
        self.net.mark_output(value)


def build_engine(weights, define, *, verbose):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    settings = builder.create_builder_config()
    settings.builder_optimization_level = 3
    settings.clear_flag(trt.BuilderFlag.TF32)
    settings.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    graph = Graph(network, weights)
    define(graph)
    serialized = builder.build_serialized_network(network, settings)
    if serialized is None:
        raise RuntimeError("SLANeXt TensorRT engine build failed")
    return bytes(serialized)

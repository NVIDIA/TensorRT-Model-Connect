# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tensor operators for the SLANeXt encoder (fp16 or FP32) and FP32 decoder."""

import numpy as np
import tensorrt as trt


class Graph:
    """Family-owned mathematical operators and constant-buffer lifetimes."""

    def __init__(self, network, weights, dtype=np.float32, quant=None):
        self.net, self.weights, self.dtype = network, weights, np.dtype(dtype)
        self.quant = quant
        self.trt_dtype = trt.float16 if self.dtype == np.float16 else trt.float32
        self.buffers, self.constants = [], {}

    def const(self, values):
        shape = np.asarray(values).shape
        values = np.ascontiguousarray(values)
        self.buffers.append(values)
        return self.net.add_constant(shape, trt.Weights(values)).get_output(0)

    def weight(self, name):
        if name not in self.constants:
            self.constants[name] = self.const(np.asarray(self.weights[name], dtype=self.dtype))
        return self.constants[name]

    def op(self, left, right, kind):
        return self.net.add_elementwise(left, right, kind).get_output(0)

    def scalar(self, value, factor):
        return self.op(
            value,
            self.const(np.full((1,) * len(value.shape), factor, self.dtype)),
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
        rank = len(value.shape)
        if self.quant is not None and self.quant.should_quantize(name):
            result = self.quant.matmul(self.net, value, name, self.weights[name + ".weight"])
        else:
            weight = self.weight(name + ".weight")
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
        offset = self.add(erf, self.const(np.ones((1,) * len(value.shape), self.dtype)))
        return self.op(self.scalar(value, 0.5), offset, trt.ElementWiseOperation.PROD)

    def cast(self, value, dtype):
        if value.dtype == dtype:
            return value
        return self.net.add_cast(value, dtype).get_output(0)

    def mark(self, value, name):
        value.name = name
        self.net.mark_output(value)


def build_engine(weights, define, *, dtype=np.float32, quant=None, verbose):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    settings = builder.create_builder_config()
    settings.builder_optimization_level = 3
    settings.clear_flag(trt.BuilderFlag.TF32)
    settings.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    if quant is not None:
        # Kernel names in the plan show that the projections run as FP8 GEMMs.
        settings.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    graph = Graph(network, weights, dtype, quant)
    define(graph)
    serialized = builder.build_serialized_network(network, settings)
    if serialized is None:
        raise RuntimeError("SLANeXt TensorRT engine build failed")
    return bytes(serialized)

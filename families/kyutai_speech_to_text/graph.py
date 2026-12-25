# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly typed graph operations used by the two Kyutai engines.

Every activation is FP32. With a bf16 work type the projection weights, the embedding table and
the projection products are bf16: ``linear`` casts its FP32 input to bf16 and its product back to
FP32, so norms, rotary, attention, the residual stream and every engine input and output keep
the FP32 range and precision.
"""

import ml_dtypes
import numpy as np
import tensorrt as trt

# Build precision -> TensorRT type of the projection weights and products.
WORK_TYPES = {"fp32": trt.float32, "bf16": trt.bfloat16}


class Graph:
    def __init__(self, net, weights, work=trt.float32, quant=None):
        self.net = net
        self.weights = weights
        self.constants = []
        self.work = work
        # FP8 projections (quantization.KyutaiQuantContext) or None.
        self.quant = quant

    def constant(self, value):
        value = np.ascontiguousarray(value)
        self.constants.append(value)
        return self.net.add_constant(value.shape, value).get_output(0)

    def work_constant(self, value):
        """A constant of FP32 values in the work type."""
        if self.work == trt.float32:
            return self.constant(np.asarray(value, dtype=np.float32))
        value = np.ascontiguousarray(value, dtype=ml_dtypes.bfloat16)
        self.constants.append(value)
        weights = trt.Weights(trt.bfloat16, value.ctypes.data, value.size)
        return self.net.add_constant(value.shape, weights).get_output(0)

    def cast(self, x, dtype):
        if x.dtype == dtype:
            return x
        return self.net.add_cast(x, dtype).get_output(0)

    def reshape(self, tensor, shape, transpose=None):
        layer = self.net.add_shuffle(tensor)
        if transpose is not None:
            layer.first_transpose = transpose
        layer.reshape_dims = shape
        return layer.get_output(0)

    def op(self, a, b, name):
        return self.net.add_elementwise(a, b, getattr(trt.ElementWiseOperation, name)).get_output(0)

    def unary(self, x, name):
        return self.net.add_unary(x, getattr(trt.UnaryOperation, name)).get_output(0)

    def activate(self, x, name):
        layer = self.net.add_activation(x, getattr(trt.ActivationType, name))
        if name == "ELU":
            layer.alpha = 1.0
        return layer.get_output(0)

    def sum(self, x, axis, keep=False):
        return self.net.add_reduce(x, trt.ReduceOperation.SUM, 1 << axis, keep).get_output(0)

    def slice(self, x, start, size):
        return self.net.add_slice(x, start, size, (1,) * len(start)).get_output(0)

    def concat(self, tensors, axis):
        layer = self.net.add_concatenation(tensors)
        layer.axis = axis
        return layer.get_output(0)

    def gather(self, table, ids, axis=0):
        return self.net.add_gather(table, ids, axis).get_output(0)

    def parameter(self, key, shape):
        return self.constant(self.weights[key].reshape(shape))

    def matmul(self, x, y, *, transpose=False):
        right = trt.MatrixOperation.TRANSPOSE if transpose else trt.MatrixOperation.NONE
        return self.net.add_matrix_multiply(x, trt.MatrixOperation.NONE, y, right).get_output(0)

    def linear(self, x, key):
        """``x @ weight.T`` in the work type, with FP32 input and output."""
        weight = self.weights[key + ".weight"]
        x = self.cast(x, self.work)
        if self.quant is not None and self.quant.should_quantize(key):
            product = self.quant.matmul(self.net, x, key, weight)
        else:
            product = self.matmul(x, self.work_constant(weight), transpose=True)
        return self.cast(product, trt.float32)

    def rms_norm(self, x, key, epsilon):
        width = x.shape[-1]
        rank = len(x.shape)
        scalar = (1,) * rank
        squares = self.op(x, x, "PROD")
        mean = self.net.add_reduce(squares, trt.ReduceOperation.AVG, 1 << (rank - 1), True).get_output(0)
        inv = self.unary(self.op(mean, self.constant(np.full(scalar, epsilon, dtype=np.float32)), "SUM"),
                         "SQRT")
        normalized = self.op(x, inv, "DIV")
        return self.op(normalized, self.parameter(key + ".weight", (*scalar[:-1], width)), "PROD")

    def layer_norm(self, x, key, epsilon):
        width = x.shape[-1]
        scale = self.parameter(key + ".weight", (1, width))
        bias = self.parameter(key + ".bias", (1, width))
        layer = self.net.add_normalization(x, scale, bias, 1 << 1)
        layer.epsilon = epsilon
        return layer.get_output(0)

    def rotary(self, x, cos, sin):
        heads, frames, width = x.shape
        low = self.slice(x, (0, 0, 0), (heads, frames, width // 2))
        high = self.slice(x, (0, 0, width // 2), (heads, frames, width // 2))
        rotated = self.concat([self.unary(high, "NEG"), low], axis=2)
        return self.op(self.op(x, cos, "PROD"), self.op(rotated, sin, "PROD"), "SUM")

    def attention(self, q, k, v, mask):
        scale = self.constant(np.full((1, 1, 1), 1 / np.sqrt(q.shape[-1]), np.float32))
        scores = self.matmul(self.op(q, scale, "PROD"), k, transpose=True)
        masked = self.op(scores, mask, "SUM")
        softmax = self.net.add_softmax(masked)
        softmax.axes = 1 << 2
        return self.matmul(softmax.get_output(0), v)

    def output(self, name, tensor):
        tensor.name = name
        self.net.mark_output(tensor)


def rotary_tables(length, width, theta):
    frequencies = np.float32(1) / np.power(np.float32(theta), np.arange(0, width, 2, dtype=np.float32) / width)
    angles = np.arange(length, dtype=np.float32)[:, None] * frequencies[None, :]
    angles = np.concatenate([angles, angles], axis=1)
    return np.cos(angles), np.sin(angles)


def compile_plan(weights, verbose, make_network, work=trt.float32, quant=None):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.clear_flag(trt.BuilderFlag.TF32)
    options.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 * 2**30)
    if quant is not None:
        # Kernel names in the plan show that the projections run as FP8 GEMMs.
        options.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    graph = Graph(net, weights, work, quant)
    make_network(graph)
    plan = builder.build_serialized_network(net, options)
    if plan is None:
        raise RuntimeError("TensorRT failed to build a Kyutai engine")
    return memoryview(plan)

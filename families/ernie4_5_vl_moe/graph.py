# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Precision boundaries for the ERNIE VL TensorRT graphs."""

import math

import ml_dtypes
import numpy as np
import tensorrt as trt


class Graph:
    def __init__(self, network):
        self.network = network
        self._constants = []

    def constant(self, value):
        array = np.asarray(value)
        if not array.flags.c_contiguous:
            array = np.ascontiguousarray(array)
        self._constants.append(array)
        if array.dtype == np.dtype(ml_dtypes.bfloat16):
            weights = trt.Weights(trt.bfloat16, array.ctypes.data, array.size)
        else:
            weights = trt.Weights(array)
        return self.network.add_constant(array.shape, weights).get_output(0)

    def scalar(self, value, rank):
        return self.constant(np.full((1,) * rank, value, dtype=np.float32))

    def cast(self, value, dtype):
        if value.dtype == dtype:
            return value
        return self.network.add_cast(value, dtype).get_output(0)

    def reshape(self, value, dimensions):
        layer = self.network.add_shuffle(value)
        layer.reshape_dims = dimensions
        return layer.get_output(0)

    def transpose(self, value, axes):
        layer = self.network.add_shuffle(value)
        layer.first_transpose = trt.Permutation(axes)
        return layer.get_output(0)

    def binary(self, a, b, op):
        return self.network.add_elementwise(a, b, op).get_output(0)

    def add(self, a, b):
        return self.binary(a, b, trt.ElementWiseOperation.SUM)

    def mul(self, a, b):
        return self.binary(a, b, trt.ElementWiseOperation.PROD)

    def select(self, condition, yes, no):
        return self.network.add_select(condition, yes, no).get_output(0)

    def unary(self, value, operation):
        return self.network.add_unary(value, operation).get_output(0)

    def reduce(self, value, operation, axis, *, keep_dims=True):
        return self.network.add_reduce(value, operation, 1 << axis, keep_dims).get_output(0)

    def gather(self, value, indices, axis):
        return self.network.add_gather(value, indices, axis).get_output(0)

    def slice(self, value, start, size, stride):
        return self.network.add_slice(value, start, size, stride).get_output(0)

    def concat(self, values, axis):
        operation = self.network.add_concatenation(values)
        operation.axis = axis
        return operation.get_output(0)

    def projection(self, lhs, rhs, *, transpose_rhs):
        """Accumulate matrix products in FP32, with weights stored at native precision."""
        return self.network.add_matrix_multiply(
            self.cast(lhs, trt.float32),
            trt.MatrixOperation.NONE,
            self.cast(rhs, trt.float32),
            trt.MatrixOperation.TRANSPOSE if transpose_rhs else trt.MatrixOperation.NONE,
        ).get_output(0)

    def linear(self, value, weight, bias=None, *, dtype=trt.bfloat16):
        result = self.projection(value, self.constant(weight), transpose_rhs=True)
        if bias is not None:
            shape = (1,) * (len(result.shape) - 1) + (-1,)
            result = self.add(result, self.cast(self.constant(bias.reshape(shape)), trt.float32))
        return self.cast(result, dtype)

    def softmax(self, value, axis):
        layer = self.network.add_softmax(self.cast(value, trt.float32))
        layer.axes = 1 << axis
        return layer.get_output(0)

    def layer_norm(self, value, weight, bias, eps):
        axis = len(value.shape) - 1
        scaled, epsilon = self._statistics_input(value, weight.size, eps)
        mean = self.reduce(scaled, trt.ReduceOperation.AVG, axis)
        centered = self.binary(scaled, mean, trt.ElementWiseOperation.SUB)
        normalized = self._normalize_moment(centered, epsilon, axis)
        shape = (1,) * axis + (-1,)
        gamma = self.cast(self.constant(weight.reshape(shape)), trt.float32)
        beta = self.cast(self.constant(bias.reshape(shape)), trt.float32)
        return self.cast(self.add(self.mul(normalized, gamma), beta), value.dtype)

    def rms_norm(self, value, weight, eps):
        axis = len(value.shape) - 1
        scaled, epsilon = self._statistics_input(value, weight.size, eps)
        normalized = self._normalize_moment(scaled, epsilon, axis)
        gamma = self.constant(weight.reshape((1,) * axis + (-1,)))
        return self.mul(self.cast(normalized, value.dtype), gamma)

    def _statistics_input(self, value, width, eps):
        wide = self.cast(value, trt.float32)
        rank = len(value.shape)
        axis = rank - 1
        absolute_max = self.reduce(
            self.unary(wide, trt.UnaryOperation.ABS), trt.ReduceOperation.MAX, axis
        )
        threshold = math.sqrt(float(np.finfo(np.float32).max) / width) / 4
        large = self.binary(
            absolute_max, self.scalar(threshold, rank), trt.ElementWiseOperation.GREATER
        )
        # The small scale keeps the sum of squares in range for finite BF16 inputs.
        scale = self.select(large, self.scalar(2**-80, rank), self.scalar(1, rank))
        scaled = self.mul(wide, scale)
        epsilon = self.select(large, self.scalar(0, rank), self.scalar(eps, rank))
        return scaled, epsilon

    def _normalize_moment(self, scaled, epsilon, axis):
        mean = self.reduce(self.mul(scaled, scaled), trt.ReduceOperation.AVG, axis)
        divisor = self.unary(self.add(mean, epsilon), trt.UnaryOperation.SQRT)
        rank = len(scaled.shape)
        # A constant row can have zero centered variance after scaling.
        degenerate = self.binary(divisor, self.scalar(0, rank), trt.ElementWiseOperation.EQUAL)
        safe_divisor = self.select(degenerate, self.scalar(1, rank), divisor)
        return self.binary(scaled, safe_divisor, trt.ElementWiseOperation.DIV)

    def _overflowed(self, tensor):
        return self.binary(
            self.unary(tensor, trt.UnaryOperation.ABS),
            self.scalar(float(np.finfo(np.float32).max), len(tensor.shape)),
            trt.ElementWiseOperation.GREATER,
        )

    def round_or_keep(self, tensor, dtype):
        narrowed = self.cast(self.cast(tensor, dtype), trt.float32)
        return self.select(self._overflowed(narrowed), tensor, narrowed)

    def swi_glu_down(self, gate, up, down):
        rank = len(gate.shape)
        wide = self.cast(gate, trt.float32)
        sigmoid = self.network.add_activation(wide, trt.ActivationType.SIGMOID).get_output(0)
        silu = self.cast(self.cast(self.mul(wide, sigmoid), gate.dtype), trt.float32)
        right = self.cast(up, trt.float32)
        product = self.mul(silu, right)
        rounded = self.round_or_keep(product, gate.dtype)
        overflow = self._overflowed(product)
        zero = self.scalar(0, rank)
        ordinary = self.select(overflow, zero, rounded)

        # Project overflow channels separately to preserve small channels in the same row.
        downscale = self.scalar(2.0**-64, rank)
        scaled = self.mul(self.mul(silu, downscale), self.mul(right, downscale))
        projection = self.projection(self.select(overflow, scaled, zero), down, transpose_rhs=True)
        factor = self.scalar(2.0**64, rank)
        recovered = self.mul(self.mul(projection, factor), factor)
        projected = self.projection(ordinary, down, transpose_rhs=True)
        return self.cast(self.add(projected, recovered), gate.dtype)

    def attention_scores(self, query, key, scale):
        projected = self.projection(query, key, transpose_rhs=True)
        rounded = self.round_or_keep(projected, query.dtype)
        factor = self.scalar(scale, len(query.shape))
        scaled = self.mul(rounded, factor)
        # Keep the pre-scaling boundary explicit. An FP32-only scale can be
        # fused into the projection's output scale, after the dot overflows.
        fallback_query = self.cast(self.mul(self.cast(query, trt.float32), factor), query.dtype)
        prescaled = self.projection(fallback_query, key, transpose_rhs=True)
        scores = self.select(self._overflowed(projected), prescaled, scaled)
        return self.round_or_keep(scores, query.dtype)

    def quick_gelu(self, value):
        wide = self.cast(value, trt.float32)
        scaled = self.mul(wide, self.scalar(1.702, len(value.shape)))
        scaled = self.cast(self.cast(scaled, value.dtype), trt.float32)
        sigmoid = self.network.add_activation(scaled, trt.ActivationType.SIGMOID).get_output(0)
        return self.mul(value, self.cast(sigmoid, value.dtype))

    def output(self, tensor, name):
        tensor.name = name
        self.network.mark_output(tensor)


class _PlanStream(trt.IStreamWriter):
    def __init__(self, section):
        super().__init__()
        self.section = section

    def write(self, data):
        return self.section.write(data)


def write_plan(writer, section_name, populate, *, verbose=False, workspace_mib=4096):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    flag = 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    network = builder.create_network(flag)
    graph = Graph(network)
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.clear_flag(trt.BuilderFlag.TF32)
    options.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_mib * 2**20)
    populate(graph, builder, options)
    with writer.open_section(section_name) as section:
        if not builder.build_serialized_network_to_stream(network, options, _PlanStream(section)):
            raise RuntimeError(f"TensorRT could not build ERNIE VL section {section_name}")

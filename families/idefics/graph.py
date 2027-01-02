# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Strongly typed TensorRT operations for the original IDEFICS model."""

import math

import ml_dtypes
import numpy as np
import tensorrt as trt


BF16 = np.dtype(ml_dtypes.bfloat16)
EW = trt.ElementWiseOperation
UNARY = trt.UnaryOperation
MATRIX = trt.MatrixOperation


class Graph:
    """Own the arrays referenced by TensorRT constants until serialization.

    ``quant`` (a ``quantization.QuantContext``) replaces the matrix product of the
    projections it lists.
    """

    def __init__(self, network, weights, quant=None):
        self.net = network
        self.weights = weights
        self.quant = quant
        self.storage = []

    def constant(self, array, shape=None):
        array = np.ascontiguousarray(array)
        self.storage.append(array)
        weights = (
            trt.Weights(trt.bfloat16, array.ctypes.data, array.size)
            if array.dtype == BF16
            else trt.Weights(array)
        )
        layer = self.net.add_constant(array.shape if shape is None else shape, weights)
        return layer.get_output(0)

    def scalar(self, x, value):
        scalar = self.constant(np.full((1,) * len(x.shape), value, dtype=np.float32))
        return self.cast(scalar, x.dtype)

    def cast(self, x, dtype):
        return x if x.dtype == dtype else self.net.add_cast(x, dtype).get_output(0)

    def binary(self, first, second, op):
        return self.net.add_elementwise(first, second, op).get_output(0)

    def unary(self, x, op):
        return self.net.add_unary(x, op).get_output(0)

    def activation(self, x, kind):
        return self.net.add_activation(x, kind).get_output(0)

    def reduce_last(self, x, op):
        return self.net.add_reduce(x, op, 1 << (len(x.shape) - 1), True).get_output(0)

    def reshape(self, x, shape, *, before=None, after=None):
        layer = self.net.add_shuffle(x)
        if before is not None:
            layer.first_transpose = trt.Permutation(before)
        layer.reshape_dims = shape
        if after is not None:
            layer.second_transpose = trt.Permutation(after)
        return layer.get_output(0)

    def concat(self, tensors, axis):
        layer = self.net.add_concatenation(tensors)
        layer.axis = axis
        return layer.get_output(0)

    def matrix(self, x, y, y_op=MATRIX.NONE):
        return self.net.add_matrix_multiply(x, MATRIX.NONE, y, y_op).get_output(0)

    def parameter(self, name, rank, *, suffix=".weight"):
        values = self.weights(name + suffix)
        if values.ndim > rank:
            raise ValueError(f"Invalid IDEFICS weight rank for {name}{suffix}")
        return self.constant(values, (1,) * (rank - values.ndim) + values.shape)

    def linear(self, x, name, *, bias=False):
        rank = len(x.shape)
        if self.quant is not None and self.quant.quantized(name):
            value = self.quant.project(self.net, x, self.weights(name + ".weight"), name)
        else:
            weights = self.parameter(name, rank)
            value = self.matrix(x, weights, MATRIX.TRANSPOSE)
        if bias:
            value = self.binary(value, self.parameter(name, rank, suffix=".bias"), EW.SUM)
        return value

    def norm(self, x, name, eps, *, centered=False):
        x32 = self.cast(x, trt.float32)
        peak = self.reduce_last(self.unary(x32, UNARY.ABS), trt.ReduceOperation.MAX)
        scale = self.binary(peak, self.scalar(x32, math.sqrt(eps)), EW.MAX)
        normalized = self.binary(x32, scale, EW.DIV)
        if centered:
            mean = self.reduce_last(normalized, trt.ReduceOperation.AVG)
            normalized = self.binary(normalized, mean, EW.SUB)
        sq = self.binary(normalized, normalized, EW.PROD)
        variance = self.reduce_last(sq, trt.ReduceOperation.AVG)
        scaled_epsilon = self.binary(self.scalar(x32, eps), scale, EW.DIV)
        scaled_epsilon = self.binary(scaled_epsilon, scale, EW.DIV)
        shifted = self.binary(variance, scaled_epsilon, EW.SUM)
        # For a constant, very large centered row, the rescaled epsilon can underflow.
        floor = self.scalar(x32, np.finfo(np.float32).tiny)
        denominator = self.unary(self.binary(shifted, floor, EW.MAX), UNARY.SQRT)
        normalized = self.binary(normalized, denominator, EW.DIV)
        rank = len(x.shape)
        gamma = self.parameter(name, rank)
        if centered:
            result = self.binary(normalized, self.cast(gamma, trt.float32), EW.PROD)
            bias = self.cast(self.parameter(name, rank, suffix=".bias"), trt.float32)
            return self.cast(self.binary(result, bias, EW.SUM), x.dtype)
        # The reference rounds the normalized value before RMSNorm's affine scale.
        return self.binary(self.cast(normalized, x.dtype), gamma, EW.PROD)

    def heads(self, x, count, width):
        return self.reshape(x, (-1, count, width), after=(1, 0, 2))

    def rows(self, x, width):
        return self.reshape(x, (-1, width), before=(1, 0, 2))

    def attention(self, q, k, v, head_dim, mask=None):
        q32 = self.cast(q, trt.float32)
        q32 = self.binary(q32, self.scalar(q32, head_dim**-0.5), EW.PROD)
        scores = self.matrix(q32, self.cast(k, trt.float32), MATRIX.TRANSPOSE)
        if mask is not None:
            scores = self.binary(scores, mask, EW.SUM)
        layer = self.net.add_softmax(scores)
        layer.axes = 1 << (len(scores.shape) - 1)
        output = self.matrix(layer.get_output(0), self.cast(v, trt.float32))
        return self.cast(output, v.dtype)

    def output(self, x, name):
        x.name = name
        self.net.mark_output(x)

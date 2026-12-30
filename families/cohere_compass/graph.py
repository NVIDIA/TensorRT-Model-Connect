# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly typed TensorRT primitives for the inference graphs."""

import math

import numpy as np
import tensorrt as trt

from .checkpoint import BF16


EW = trt.ElementWiseOperation
MM = trt.MatrixOperation


class Graph:
    def __init__(self, network, weights, quant=None):
        self.net = network
        self.weights = weights
        self.quant = quant
        self._constants = []

    def constant(self, values):
        array = np.ascontiguousarray(values)
        self._constants.append(array)
        weights = (
            trt.Weights(trt.bfloat16, array.ctypes.data, array.size)
            if array.dtype == BF16
            else trt.Weights(array)
        )
        return self.net.add_constant(array.shape, weights).get_output(0)

    def scalar(self, value, rank):
        return self.constant(np.full((1,) * rank, value, dtype=np.float32))

    def cast(self, x, precision):
        if x.dtype == precision:
            return x
        return self.net.add_cast(x, precision).get_output(0)

    def bf16(self, x):
        return self.cast(x, trt.bfloat16)

    def fp32(self, x):
        return self.cast(x, trt.float32)

    def binary(self, x, y, op):
        return self.net.add_elementwise(x, y, op).get_output(0)

    def multiply(self, x, y):
        return self.binary(x, y, EW.PROD)

    def add(self, x, y):
        return self.binary(x, y, EW.SUM)

    def reshape(self, x, shape):
        layer = self.net.add_shuffle(x)
        layer.reshape_dims = shape
        return layer.get_output(0)

    def transpose(self, x, order):
        layer = self.net.add_shuffle(x)
        layer.first_transpose = trt.Permutation(order)
        return layer.get_output(0)

    def gather(self, x, axis, indices):
        return self.net.add_gather(x, indices, axis).get_output(0)

    def columns(self, x, start, end):
        return self.gather(x, 1, self.constant(np.arange(start, end, dtype=np.int32)))

    def matmul(self, x, y, transpose=False):
        # BF16 operands with FP32 accumulation, as in the BF16 reference.
        operation = MM.TRANSPOSE if transpose else MM.NONE
        return self.net.add_matrix_multiply(
            self.bf16(x), MM.NONE, self.bf16(y), operation
        ).get_output(0)

    def linear(self, x, name, *, bias=True, flatten=False):
        weight = self.weights(name + ".weight")
        if flatten:
            weight = weight.reshape(weight.shape[0], -1)
        if self.quant is not None and self.quant.should_quantize(name):
            result = self.quant.matmul(self.net, self.bf16(x), name, weight)
        else:
            result = self.matmul(x, self.constant(weight), transpose=True)
        if bias:
            b = self.weights(name + ".bias")
            result = self.add(self.fp32(result), self.fp32(self.constant(b.reshape(1, -1))))
        return self.bf16(result)

    def reduce(self, x, op, axis, keep=True):
        return self.net.add_reduce(x, op, 1 << axis, keep).get_output(0)

    def activate(self, x, op):
        return self.bf16(self.net.add_activation(self.fp32(x), op).get_output(0))

    def output(self, name, tensor):
        tensor.name = name
        self.net.mark_output(tensor)


def layer_norm(g, x, name, epsilon, *, bias=True):
    x = g.fp32(x)
    magnitude = g.net.add_unary(x, trt.UnaryOperation.ABS).get_output(0)
    peak = g.reduce(magnitude, trt.ReduceOperation.MAX, 1)
    scale = g.binary(peak, g.scalar(math.sqrt(epsilon), 2), EW.MAX)
    scaled = g.binary(x, scale, EW.DIV)
    mean = g.reduce(scaled, trt.ReduceOperation.AVG, 1)
    centered = g.binary(scaled, mean, EW.SUB)
    variance = g.reduce(g.multiply(centered, centered), trt.ReduceOperation.AVG, 1)
    scaled_epsilon = g.binary(g.binary(g.scalar(epsilon, 2), scale, EW.DIV), scale, EW.DIV)
    denominator_sq = g.add(variance, scaled_epsilon)
    nonzero = g.binary(denominator_sq, g.scalar(0, 2), EW.GREATER)
    denominator_sq = g.net.add_select(nonzero, denominator_sq, g.scalar(1, 2)).get_output(0)
    denominator = g.net.add_unary(denominator_sq, trt.UnaryOperation.SQRT).get_output(0)
    gamma = g.fp32(g.constant(g.weights(name + ".weight").reshape(1, -1)))
    normalized = g.multiply(g.binary(centered, denominator, EW.DIV), gamma)
    maximum = g.reduce(x, trt.ReduceOperation.MAX, 1)
    minimum = g.reduce(x, trt.ReduceOperation.MIN, 1)
    constant_row = g.binary(maximum, minimum, EW.EQUAL)
    normalized = g.net.add_select(constant_row, g.scalar(0, 2), normalized).get_output(0)
    if bias:
        beta = g.fp32(g.constant(g.weights(name + ".bias").reshape(1, -1)))
        normalized = g.add(normalized, beta)
    return g.bf16(normalized)


def rotary(g, x, cos, sin, head_dim, *, round_products):
    half = head_dim // 2
    paired = np.r_[half:head_dim, :half].astype(np.int32)
    rotated = g.fp32(g.gather(x, 2, g.constant(paired)))
    signs = np.ones((1, 1, head_dim), dtype=np.float32)
    signs[..., :half] = -1
    first = g.multiply(g.fp32(x), cos)
    second = g.multiply(g.multiply(rotated, g.constant(signs)), sin)
    if round_products:
        first = g.fp32(g.bf16(first))
        second = g.fp32(g.bf16(second))
    return g.bf16(g.add(first, second))


def attention(g, q, k, v, head_dim, mask=None):
    q, k, v = (g.transpose(x, (1, 0, 2)) for x in (q, k, v))
    scores = g.fp32(g.matmul(q, k, transpose=True))
    scores = g.multiply(scores, g.scalar(head_dim**-0.5, 3))
    if mask is not None:
        scores = g.add(scores, mask)
    softmax = g.net.add_softmax(scores)
    softmax.axes = 1 << 2
    weights = g.bf16(softmax.get_output(0))
    return g.transpose(g.matmul(weights, v), (1, 0, 2))


def rotary_input(g, prefix, head_dim):
    def add(name):
        x = g.net.add_input(prefix + name, trt.float32, (-1, head_dim))
        return g.reshape(x, (0, 1, head_dim))

    return add("_cos"), add("_sin")


def profile_rows(profile, names_and_columns, rows):
    for name, columns in names_and_columns.items():
        profile.set_shape(name, *((count, columns) for count in rows))

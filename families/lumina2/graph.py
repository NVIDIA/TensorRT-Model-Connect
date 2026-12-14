# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP32 operations for the strongly typed Lumina 2 component engines."""

import numpy as np
import tensorrt as trt


class Graph:
    def __init__(self, net):
        self.net = net
        self.weights = []

    def constant(self, value):
        array = np.ascontiguousarray(value, dtype=np.float32)
        self.weights.append(array)
        return self.net.add_constant(array.shape, array).get_output(0)

    def scalar(self, value, like):
        return self.constant(np.full((1,) * len(like.shape), value, dtype=np.float32))

    def reshape(self, x, shape):
        layer = self.net.add_shuffle(x)
        layer.reshape_dims = shape
        return layer.get_output(0)

    def transpose(self, x, order):
        layer = self.net.add_shuffle(x)
        layer.first_transpose = trt.Permutation(order)
        return layer.get_output(0)

    def concat(self, tensors, axis):
        layer = self.net.add_concatenation(tensors)
        layer.axis = axis
        return layer.get_output(0)

    def slice(self, x, axis, start, size):
        offsets = [0] * len(x.shape)
        shape = list(x.shape)
        offsets[axis] = start
        shape[axis] = size
        return self.net.add_slice(x, offsets, shape, (1,) * len(shape)).get_output(0)

    def add(self, a, b):
        return self.net.add_elementwise(a, b, trt.ElementWiseOperation.SUM).get_output(0)

    def sub(self, a, b):
        return self.net.add_elementwise(a, b, trt.ElementWiseOperation.SUB).get_output(0)

    def mul(self, a, b):
        return self.net.add_elementwise(a, b, trt.ElementWiseOperation.PROD).get_output(0)

    def unary(self, x, op):
        return self.net.add_unary(x, op).get_output(0)

    def mean(self, x):
        return self.net.add_reduce(x, trt.ReduceOperation.AVG, 1 << (len(x.shape) - 1), True).get_output(0)

    def silu(self, x):
        sigmoid = self.net.add_activation(x, trt.ActivationType.SIGMOID).get_output(0)
        return self.mul(x, sigmoid)

    def normalize(self, x, eps, *, center):
        values = self.sub(x, self.mean(x)) if center else x
        variance = self.mean(self.mul(values, values))
        root = self.unary(self.add(variance, self.scalar(eps, variance)), trt.UnaryOperation.SQRT)
        return self.net.add_elementwise(values, root, trt.ElementWiseOperation.DIV).get_output(0)

    def linear(self, x, weight, bias=None):
        out_width, in_width = weight.shape
        if x.shape[-1] != in_width:
            raise ValueError(f"linear input width {x.shape[-1]} differs from weight width {in_width}")
        rank = len(x.shape)
        matrix = self.constant(weight.reshape((1,) * (rank - 2) + weight.shape))
        product = self.net.add_matrix_multiply(
            x, trt.MatrixOperation.NONE, matrix, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        if bias is None:
            return product
        return self.add(product, self.constant(bias.reshape((1,) * (rank - 1) + (out_width,))))

    def attention(self, q, k, v, *, scale=1.0, mask=None):
        if scale != 1.0:
            q = self.mul(q, self.scalar(scale, q))
        # Explicit FP32 softmax and matrix products avoid reduced-precision
        # attention fallback for wide heads and preserve the additive mask.
        scores = self.net.add_matrix_multiply(
            q, trt.MatrixOperation.NONE, k, trt.MatrixOperation.TRANSPOSE,
        ).get_output(0)
        if mask is not None:
            scores = self.add(scores, mask)
        softmax = self.net.add_softmax(scores)
        softmax.axes = 1 << (len(scores.shape) - 1)
        return self.net.add_matrix_multiply(
            softmax.get_output(0), trt.MatrixOperation.NONE, v, trt.MatrixOperation.NONE,
        ).get_output(0)

    def output(self, x, name):
        x.name = name
        self.net.mark_output(x)

    def int_constant(self, value):
        array = np.ascontiguousarray(value, dtype=np.int32)
        self.weights.append(array)
        return self.net.add_constant(array.shape, array).get_output(0)

    def act(self, x, kind):
        return self.net.add_activation(x, kind).get_output(0)

    def rms(self, x, weight, eps, *, offset=0.0):
        scale = weight + np.float32(offset)
        return self.mul(self.normalize(x, eps, center=False),
                        self.constant(scale.reshape((1,) * (len(x.shape) - 1) + scale.shape)))

    def rope(self, x, cos, sin, *, interleaved):
        shape = tuple(x.shape)
        half = shape[-1] // 2
        if interleaved:
            halves = self.transpose(self.reshape(x, (*shape[:-1], half, 2)), (0, 1, 2, 4, 3))
            x = self.reshape(halves, shape)
        real = self.slice(x, 3, 0, half)
        imag = self.slice(x, 3, half, half)
        rotate_real = self.sub(self.mul(real, cos), self.mul(imag, sin))
        rotate_imag = self.add(self.mul(imag, cos), self.mul(real, sin))
        result = self.concat([rotate_real, rotate_imag], 3)
        if interleaved:
            result = self.transpose(self.reshape(result, (*shape[:-1], 2, half)), (0, 1, 2, 4, 3))
            result = self.reshape(result, shape)
        return result

    def repeat_heads(self, x, q_heads):
        _, heads, _, _ = x.shape
        indices = self.int_constant(np.repeat(np.arange(heads), q_heads // heads))
        return self.net.add_gather(x, indices, 1).get_output(0)

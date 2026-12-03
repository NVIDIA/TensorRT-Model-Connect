# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly typed graph operations for the image-editing components."""

import math

import ml_dtypes
import numpy as np
import tensorrt as trt


class Graph:
    def __init__(self, network, weights):
        self.net = network
        self.weights = weights
        self.keep = []

    def constant(self, array, dtype=trt.float32):
        host_type = {trt.float32: np.float32, trt.bfloat16: ml_dtypes.bfloat16, trt.int32: np.int32}[dtype]
        array = np.ascontiguousarray(array, dtype=host_type)
        self.keep.append(array)
        weight = trt.Weights(dtype, array.ctypes.data, array.size)
        return self.net.add_constant(array.shape, weight).get_output(0)

    def input(self, name, shape, dtype=trt.float32):
        return self.net.add_input(name, dtype, shape)

    def output(self, tensor, name):
        value = self.cast(tensor, trt.float32)
        value.name = name
        self.net.mark_output(value)

    def cast(self, tensor, dtype):
        return tensor if tensor.dtype == dtype else self.net.add_cast(tensor, dtype).get_output(0)

    def reshape(self, x, shape):
        shuffle = self.net.add_shuffle(x)
        shuffle.reshape_dims = shape
        return shuffle.get_output(0)

    def transpose(self, x, order):
        shuffle = self.net.add_shuffle(x)
        shuffle.first_transpose = trt.Permutation(order)
        return shuffle.get_output(0)

    def concat(self, tensors, axis):
        layer = self.net.add_concatenation(tensors)
        layer.axis = axis % len(tensors[0].shape)
        return layer.get_output(0)

    def take(self, x, axis, start, count, stride=1):
        dims = list(x.shape)
        offsets = [0] * len(dims)
        strides = [1] * len(dims)
        dims[axis] = count
        offsets[axis] = start
        strides[axis] = stride
        return self.net.add_slice(x, offsets, dims, strides).get_output(0)

    def gather(self, x, indices, axis):
        return self.net.add_gather(x, indices, axis).get_output(0)

    def binary(self, operation, a, b):
        return self.net.add_elementwise(a, b, operation).get_output(0)

    def add(self, a, b):
        return self.binary(trt.ElementWiseOperation.SUM, a, b)

    def sub(self, a, b):
        return self.binary(trt.ElementWiseOperation.SUB, a, b)

    def mul(self, a, b):
        return self.binary(trt.ElementWiseOperation.PROD, a, b)

    def div(self, a, b):
        return self.binary(trt.ElementWiseOperation.DIV, a, b)

    def unary(self, operation, x):
        return self.net.add_unary(x, operation).get_output(0)

    def scalar(self, value, like):
        return self.constant(np.full((1,) * len(like.shape), value), like.dtype)

    def act(self, operation, x):
        return self.net.add_activation(x, operation).get_output(0)

    def matmul(self, x, y, *, transpose_rhs=False):
        rhs_op = trt.MatrixOperation.TRANSPOSE if transpose_rhs else trt.MatrixOperation.NONE
        return self.net.add_matrix_multiply(x, trt.MatrixOperation.NONE, y, rhs_op).get_output(0)

    def linear(self, x, key, width, *, bias=True, compute=None):
        dtype = x.dtype if compute is None else compute
        dim_in = x.shape[-1]
        weights = self.weights[key + ".weight", (width, dim_in)]
        if bias and dtype == trt.bfloat16:
            # A 1x1 convolution keeps the bias in the projection's accumulator.
            # Separate BF16 MatMul and Add nodes round twice and lose cancellation.
            batch, tokens, _ = x.shape
            channels_first = self.transpose(self.cast(x, dtype), (0, 2, 1))
            conv_input = self.reshape(channels_first, (batch, dim_in, tokens, 1))
            conv = self.net.add_convolution_nd(conv_input, width, (1, 1), trt.Weights(), trt.Weights())
            conv.set_input(1, self.constant(weights.reshape(width, dim_in, 1, 1), dtype))
            conv.set_input(2, self.constant(self.weights[key + ".bias", (width,)], dtype))
            result = self.reshape(conv.get_output(0), (batch, width, tokens))
            return self.transpose(result, (0, 2, 1))

        prefix = (1,) * (len(x.shape) - 2)
        weight = self.constant(weights.reshape(prefix + (width, dim_in)), trt.bfloat16)
        out = self.matmul(self.cast(x, dtype), self.cast(weight, dtype), transpose_rhs=True)
        if bias:
            offset = self.constant(self.weights[key + ".bias", (width,)].reshape(prefix + (1, width)), trt.bfloat16)
            out = self.add(out, self.cast(offset, dtype))
        return out

    def silu_fp32(self, x):
        x = self.cast(x, trt.float32)
        return self.mul(x, self.act(trt.ActivationType.SIGMOID, x))

    def gelu(self, x, *, approximate):
        mode = trt.ActivationType.GELU_TANH if approximate else trt.ActivationType.GELU_ERF
        return self.cast(self.act(mode, self.cast(x, trt.float32)), x.dtype)

    def normalize(self, x, axes, epsilon, *, center):
        value = self.cast(x, trt.float32)
        magnitude = self.unary(trt.UnaryOperation.ABS, value)
        maximum = self.net.add_reduce(magnitude, trt.ReduceOperation.MAX, axes, True).get_output(0)
        # Scale only extreme inputs. Squaring or summing near the BF16 limit
        # can overflow FP32 even when the normalized result fits comfortably.
        scale = self.div(maximum, self.scalar(2**31, maximum))
        scale = self.binary(trt.ElementWiseOperation.MAX, scale, self.scalar(1.0, scale))
        value = self.div(value, scale)
        if center:
            mean = self.net.add_reduce(value, trt.ReduceOperation.AVG, axes, True).get_output(0)
            value = self.sub(value, mean)
        variance = self.net.add_reduce(self.mul(value, value), trt.ReduceOperation.AVG, axes, True).get_output(0)
        scaled_epsilon = self.div(self.div(self.scalar(epsilon, scale), scale), scale)
        # Keep constant rows well-defined even when epsilon / scale^2 underflows.
        floor = self.scalar(np.finfo(np.float32).tiny, variance)
        variance = self.binary(trt.ElementWiseOperation.MAX, self.add(variance, scaled_epsilon), floor)
        return self.div(value, self.unary(trt.UnaryOperation.SQRT, variance))

    def rms(self, x, name, epsilon, *, round_before_scale=False):
        width = x.shape[-1]
        norm = self.normalize(x, 1 << (len(x.shape) - 1), epsilon, center=False)
        weight = self.constant(self.weights[name + ".weight", (width,)].reshape(
            (1,) * (len(x.shape) - 1) + (width,)), trt.bfloat16)
        if round_before_scale:
            return self.mul(self.cast(norm, x.dtype), self.cast(weight, x.dtype))
        return self.cast(self.mul(norm, self.cast(weight, trt.float32)), x.dtype)

    def layer_norm(self, x, epsilon):
        return self.cast(self.normalize(x, 1 << (len(x.shape) - 1), epsilon, center=True), x.dtype)

    def heads(self, rows, count):
        batch, sequence, hidden = rows.shape
        return self.transpose(self.reshape(rows, (batch, sequence, count, hidden // count)), (0, 2, 1, 3))

    def rows(self, heads):
        batch, count, sequence, width = heads.shape
        return self.reshape(self.transpose(heads, (0, 2, 1, 3)), (batch, sequence, count * width))

    def rotary(self, x, cos, sin, *, adjacent):
        xf = self.cast(x, trt.float32)
        width = x.shape[-1]
        if adjacent:
            pairs = self.reshape(xf, (*x.shape[:-1], width // 2, 2))
            real = self.take(pairs, -1, 0, 1)
            imaginary = self.take(pairs, -1, 1, 1)
            negative = self.unary(trt.UnaryOperation.NEG, imaginary)
            rotated = self.reshape(self.concat([negative, real], len(pairs.shape) - 1), tuple(x.shape))
        else:
            real = self.take(xf, -1, 0, width // 2)
            imaginary = self.take(xf, -1, width // 2, width // 2)
            rotated = self.concat([self.unary(trt.UnaryOperation.NEG, imaginary), real], len(x.shape) - 1)
        return self.cast(self.add(self.mul(xf, cos), self.mul(rotated, sin)), x.dtype)

    def attention(self, q, k, v, *, mask=None, fp32_scores=False):
        scale = 1.0 / math.sqrt(q.shape[-1])
        if fp32_scores:
            qf = self.cast(q, trt.float32)
            kf = self.cast(k, trt.float32)
            scores = self.matmul(self.mul(qf, self.scalar(scale, qf)), kf, transpose_rhs=True)
            if mask is not None:
                scores = self.add(scores, mask)
            softmax = self.net.add_softmax(scores)
            softmax.axes = 1 << (len(scores.shape) - 1)
            return self.cast(self.matmul(softmax.get_output(0), self.cast(v, trt.float32)), q.dtype)
        scaled = self.cast(q, trt.float32)
        scaled = self.cast(self.mul(scaled, self.scalar(scale, scaled)), q.dtype)
        layer = self.net.add_attention(scaled, k, v, trt.AttentionNormalizationOp.SOFTMAX, False)
        layer.decomposable = False
        if mask is not None:
            layer.mask = self.cast(mask, q.dtype)
        return layer.get_output(0)

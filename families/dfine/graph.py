# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Family-private TensorRT math primitives."""

import numpy as np
import tensorrt as trt


class Graph:
    def __init__(self, network, weights):
        self.n = network
        self.w = weights
        self.storage = []

    def weight(self, name):
        if name not in self.w:
            raise ValueError(f"D-FINE checkpoint is missing {name}")
        value = np.ascontiguousarray(self.w[name], dtype=np.float32)
        if not np.isfinite(value).all():
            raise ValueError(f"D-FINE checkpoint contains nonfinite {name}")
        self.storage.append(value)
        return value

    def constant(self, value, dtype=np.float32):
        value = np.asarray(value, dtype=dtype)
        if not value.ndim:
            value = value.reshape(1)
        value = np.ascontiguousarray(value)
        self.storage.append(value)
        return self.n.add_constant(value.shape, value).get_output(0)

    def binary(self, x, y, op):
        if not isinstance(y, trt.ITensor):
            y = self.constant(np.full((1,) * len(x.shape), y, dtype=np.float32))
        return self.n.add_elementwise(x, y, op).get_output(0)

    def add(self, x, y):
        return self.binary(x, y, trt.ElementWiseOperation.SUM)

    def sub(self, x, y):
        return self.binary(x, y, trt.ElementWiseOperation.SUB)

    def mul(self, x, y):
        return self.binary(x, y, trt.ElementWiseOperation.PROD)

    def div(self, x, y):
        return self.binary(x, y, trt.ElementWiseOperation.DIV)

    def unary(self, x, op):
        return self.n.add_unary(x, op).get_output(0)

    def activate(self, x, kind):
        return self.n.add_activation(x, kind).get_output(0)

    def relu(self, x):
        return self.activate(x, trt.ActivationType.RELU)

    def gelu(self, x):
        return self.activate(x, trt.ActivationType.GELU_ERF)

    def reshape(self, x, shape, transpose=None):
        layer = self.n.add_shuffle(x)
        layer.reshape_dims = tuple(shape)
        if transpose is not None:
            layer.second_transpose = tuple(transpose)
        return layer.get_output(0)

    def transpose(self, x, order):
        layer = self.n.add_shuffle(x)
        layer.first_transpose = tuple(order)
        return layer.get_output(0)

    def cat(self, values, axis):
        layer = self.n.add_concatenation(values)
        layer.axis = axis
        return layer.get_output(0)

    def slice(self, x, start, size):
        return self.n.add_slice(x, tuple(start), tuple(size), (1,) * len(size)).get_output(0)

    def linear(self, x, name):
        weight = self.weight(name + ".weight")
        w = self.constant(weight.reshape((1,) * (len(x.shape) - 2) + weight.shape))
        y = self.n.add_matrix_multiply(
            x, trt.MatrixOperation.NONE, w, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        y = self.add(
            y,
            self.constant(self.weight(name + ".bias").reshape((1,) * (len(x.shape) - 1) + (-1,))),
        )
        return y

    def norm(self, x, name, eps):
        shape = (1,) * (len(x.shape) - 1) + (-1,)
        layer = self.n.add_normalization(
            x,
            self.constant(self.weight(name + ".weight").reshape(shape)),
            self.constant(self.weight(name + ".bias").reshape(shape)),
            1 << (len(x.shape) - 1),
        )
        layer.epsilon = eps
        return layer.get_output(0)

    def conv(self, x, name, stride=1, padding=0, groups=1):
        w = self.weight(name + ".weight")
        bias = self.weight(name + ".bias") if name + ".bias" in self.w else trt.Weights()
        layer = self.n.add_convolution_nd(x, w.shape[0], w.shape[2:], w, bias)
        layer.num_groups = groups
        layer.stride_nd = (stride, stride)
        layer.padding_nd = (padding, padding)
        return layer.get_output(0)

    def bn(self, x, prefix, eps=1e-5):
        gamma, beta, mean, var = [
            self.weight(prefix + "." + field)
            for field in ("weight", "bias", "running_mean", "running_var")
        ]
        scale = gamma * (np.float32(1) / np.sqrt(var + np.float32(eps)))
        shift = beta - mean * scale
        return self.add(
            self.mul(x, self.constant(scale.reshape(1, -1, 1, 1))),
            self.constant(shift.reshape(1, -1, 1, 1)),
        )

    def sigmoid(self, x):
        return self.activate(x, trt.ActivationType.SIGMOID)

    def silu(self, x):
        return self.mul(x, self.sigmoid(x))

    def clamp(self, x, low, high):
        return self.binary(
            self.binary(x, low, trt.ElementWiseOperation.MAX), high, trt.ElementWiseOperation.MIN
        )

    def nearest(self, x):
        layer = self.n.add_resize(x)
        layer.shape = tuple(x.shape[:-2]) + (int(x.shape[-2]) * 2, int(x.shape[-1]) * 2)
        layer.resize_mode = trt.InterpolationMode.NEAREST
        layer.coordinate_transformation = trt.ResizeCoordinateTransformation.ASYMMETRIC
        layer.nearest_rounding = trt.ResizeRoundMode.FLOOR
        return layer.get_output(0)

    def softmax(self, x, axis):
        layer = self.n.add_softmax(x)
        layer.axes = 1 << axis
        return layer.get_output(0)

    def reduce(self, x, op, axis):
        return self.n.add_reduce(x, op, 1 << axis, True).get_output(0)

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""TensorRT graph operations used by Kandinsky's component builders.

A graph has one work type, FP32 or fp16. Engine inputs and outputs stay FP32, and LayerNorm
and GroupNorm statistics and affine parameters stay FP32 in both work types.
"""

import numpy as np
import tensorrt as trt


class Graph:
    def __init__(self, network, weights, dtype=trt.float32, fp8_scales=None):
        if dtype not in (trt.float32, trt.float16):
            raise ValueError("Kandinsky graphs run in FP32 or fp16")
        self.net = network
        self.weights = weights
        self.constants = []
        self.dtype = dtype
        self.np_dtype = np.float16 if dtype == trt.float16 else np.float32
        # Static activation scales of the convolutions that run in FP8, by weight prefix.
        self.fp8_scales = dict(fp8_scales or {})

    def constant(self, value, dtype=None):
        array = np.ascontiguousarray(value, dtype=self.np_dtype if dtype is None else dtype)
        self.constants.append(array)
        return self.net.add_constant(array.shape, trt.Weights(array)).get_output(0)

    def cast(self, x, dtype):
        return x if x.dtype == dtype else self.net.add_cast(x, dtype).get_output(0)

    def input(self, name, shape):
        """An FP32 engine input in the work type."""
        return self.cast(self.net.add_input(name, trt.float32, tuple(shape)), self.dtype)

    def output(self, tensor, name):
        """Mark ``tensor`` as an FP32 engine output."""
        tensor = self.cast(tensor, trt.float32)
        tensor.name = name
        self.net.mark_output(tensor)

    def weight(self, name):
        return self.constant(self.weights[name])

    def binary(self, lhs, rhs, operation):
        return self.net.add_elementwise(lhs, rhs, operation).get_output(0)

    def scalar(self, x, value, operation):
        dtype = np.float16 if x.dtype == trt.float16 else np.float32
        return self.binary(x, self.constant(np.full((1,) * len(x.shape), value), dtype), operation)

    def add(self, lhs, rhs):
        return self.binary(lhs, rhs, trt.ElementWiseOperation.SUM)

    def mul(self, lhs, rhs):
        return self.binary(lhs, rhs, trt.ElementWiseOperation.PROD)

    def reshape(self, x, shape, *, first=None, second=None):
        shuffle = self.net.add_shuffle(x)
        if first is not None:
            shuffle.first_transpose = first
        shuffle.reshape_dims = tuple(shape)
        if second is not None:
            shuffle.second_transpose = second
        return shuffle.get_output(0)

    def crop(self, x, axis, start, length):
        offsets = [0] * len(x.shape)
        offsets[axis] = start
        shape = list(x.shape)
        shape[axis] = length
        return self.net.add_slice(x, offsets, shape, (1,) * len(shape)).get_output(0)

    def concatenate(self, tensors, axis):
        layer = self.net.add_concatenation(tensors)
        layer.axis = axis
        return layer.get_output(0)

    def matmul(self, lhs, rhs, *, transpose=False):
        rhs_op = trt.MatrixOperation.TRANSPOSE if transpose else trt.MatrixOperation.NONE
        return self.net.add_matrix_multiply(lhs, trt.MatrixOperation.NONE, rhs, rhs_op).get_output(0)

    def linear(self, x, name):
        weight = self.weights[f"{name}.weight"]
        out, features = weight.shape
        shape = (1,) * (len(x.shape) - 2) + (out, features)
        y = self.matmul(x, self.constant(weight.reshape(shape)), transpose=True)
        bias = self.weights.get(f"{name}.bias")
        if bias is not None:
            y = self.add(y, self.constant(bias.reshape((1,) * (len(x.shape) - 1) + (out,))))
        return y

    def gather(self, source, indices, axis=0):
        return self.net.add_gather(source, indices, axis).get_output(0)

    def reduce(self, x, operation, axis):
        return self.net.add_reduce(x, operation, 1 << axis, True).get_output(0)

    def activate(self, x, operation):
        return self.net.add_activation(x, operation).get_output(0)

    def gelu(self, x):
        return self.activate(x, trt.ActivationType.GELU_ERF)

    def silu(self, x):
        return self.mul(x, self.activate(x, trt.ActivationType.SIGMOID))

    def quick_gelu(self, x):
        scaled = self.scalar(x, 1.702, trt.ElementWiseOperation.PROD)
        return self.mul(x, self.activate(scaled, trt.ActivationType.SIGMOID))

    def normalization(self, x, scale, shift, axes, epsilon):
        layer = self.net.add_normalization(x, scale, shift, axes)
        layer.epsilon = epsilon
        return layer.get_output(0)

    def norm(self, x, name, epsilon=1e-5):
        # LayerNorm statistics and affine parameters stay FP32 in both work types.
        shape = (1,) * (len(x.shape) - 1) + (int(x.shape[-1]),)
        scale = self.constant(self.weights[f"{name}.weight"].reshape(shape), np.float32)
        shift = self.constant(self.weights[f"{name}.bias"].reshape(shape), np.float32)
        y = self.normalization(self.cast(x, trt.float32), scale, shift, 1 << (len(shape) - 1), epsilon)
        return self.cast(y, x.dtype)

    def group_norm(self, x, name, groups, epsilon=1e-5):
        batch, channels, height, width = x.shape
        if channels % groups:
            raise ValueError(f"GroupNorm cannot split {channels} channels into {groups} groups")
        work = x.dtype
        grouped = self.reshape(self.cast(x, trt.float32), (batch, groups, channels // groups, height, width))
        ones = self.constant(np.ones((1, groups, 1, 1, 1)), np.float32)
        zeros = self.constant(np.zeros((1, groups, 1, 1, 1)), np.float32)
        y = self.normalization(grouped, ones, zeros, 0b11100, epsilon)
        y = self.reshape(y, x.shape)
        scale = self.constant(self.weights[f"{name}.weight"].reshape(1, channels, 1, 1), np.float32)
        shift = self.constant(self.weights[f"{name}.bias"].reshape(1, channels, 1, 1), np.float32)
        return self.cast(self.add(self.mul(y, scale), shift), work)

    def attention(self, q, k, v, heads, mask=None):
        batch, queries, channels = q.shape
        keys = k.shape[1]
        head_dim = channels // heads
        q = self.reshape(q, (batch, queries, heads, head_dim), second=(0, 2, 1, 3))
        k = self.reshape(k, (batch, keys, heads, head_dim), second=(0, 2, 1, 3))
        v = self.reshape(v, (batch, keys, heads, head_dim), second=(0, 2, 1, 3))
        scores = self.matmul(q, k, transpose=True)
        scores = self.scalar(scores, head_dim**-0.5, trt.ElementWiseOperation.PROD)
        if mask is not None:
            scores = self.add(scores, mask)
        softmax = self.net.add_softmax(scores)
        softmax.axes = 1 << 3
        out = self.matmul(softmax.get_output(0), v)
        return self.reshape(out, (batch, queries, channels), first=(0, 2, 1, 3))

    def conv(self, x, name, padding=0, stride=1):
        if name in self.fp8_scales:
            from .quantization import fp8_convolution

            return fp8_convolution(self, x, name, self.fp8_scales[name], padding, stride)
        weight = np.ascontiguousarray(self.weights[f"{name}.weight"], dtype=self.np_dtype)
        self.constants.append(weight)
        bias_weights = trt.Weights()
        if f"{name}.bias" in self.weights:
            bias = np.ascontiguousarray(self.weights[f"{name}.bias"], dtype=self.np_dtype)
            self.constants.append(bias)
            bias_weights = trt.Weights(bias)
        layer = self.net.add_convolution_nd(
            x, weight.shape[0], weight.shape[-2:], trt.Weights(weight), bias_weights
        )
        if layer is None:
            raise RuntimeError(f"TensorRT rejected Kandinsky convolution {name}")
        layer.padding_nd = (padding, padding)
        layer.stride_nd = (stride, stride)
        return layer.get_output(0)

    def nearest(self, x, height, width):
        layer = self.net.add_resize(x)
        layer.resize_mode = trt.InterpolationMode.NEAREST
        layer.coordinate_transformation = trt.ResizeCoordinateTransformation.ASYMMETRIC
        layer.nearest_rounding = trt.ResizeRoundMode.FLOOR
        layer.shape = (*x.shape[:2], height, width)
        return layer.get_output(0)

    def to_tokens(self, x):
        batch, channels, height, width = x.shape
        return self.reshape(x, (batch, height * width, channels), first=(0, 2, 3, 1))

    def to_image(self, x, height, width):
        return self.reshape(x, (x.shape[0], height, width, x.shape[-1]), second=(0, 3, 1, 2))


def masked_keys(graph, keep):
    """Convert a FP32 key visibility input to an additive attention mask."""
    keep = graph.reshape(keep, (1, 1, 1, keep.shape[-1]))
    return graph.add(
        graph.scalar(keep, 10000, trt.ElementWiseOperation.PROD),
        graph.constant(np.full((1, 1, 1, 1), -10000)),
    )


def causal_mask(graph, tokens):
    return graph.constant(np.triu(np.full((1, 1, tokens, tokens), -10000), k=1))

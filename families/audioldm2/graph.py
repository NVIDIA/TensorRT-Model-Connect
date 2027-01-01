# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Family-private TensorRT graph primitives."""

import numpy as np
import tensorrt as trt


def numpy_type(dtype):
    return np.float16 if dtype == trt.float16 else np.float32


class Graph:
    def __init__(self, network, weights, dtype=trt.float32):
        self.n = network
        self.w = weights
        self.dtype = dtype
        self.storage = []

    def weight(self, name):
        if name not in self.w:
            raise ValueError(f"AudioLDM2 checkpoint is missing {name}")
        value = np.ascontiguousarray(self.w[name], dtype=np.float32)
        if not np.isfinite(value).all():
            raise ValueError(f"AudioLDM2 checkpoint contains nonfinite {name}")
        self.storage.append(value)
        return value

    def constant(self, value, dtype=None):
        # dtype is a TensorRT float type (default: the engine type) or a NumPy type.
        dtype = self.dtype if dtype is None else dtype
        target = dtype if isinstance(dtype, trt.DataType) else None
        value = np.asarray(value, dtype=numpy_type(dtype) if target is not None else dtype)
        if value.dtype == np.float16 and not np.isfinite(value).all():
            raise ValueError("AudioLDM2 constant overflows FP16")
        if not value.ndim:
            value = value.reshape(1)
        value = np.ascontiguousarray(value)
        self.storage.append(value)
        out = self.n.add_constant(value.shape, value).get_output(0)
        return self.cast(out, target) if target == trt.bfloat16 else out

    def cast(self, x, dtype):
        return x if x.dtype == dtype else self.n.add_cast(x, dtype).get_output(0)

    def input(self, name, dtype, shape):
        x = self.n.add_input(name, dtype, shape)
        return self.cast(x, self.dtype) if dtype == trt.float32 else x

    def mask(self, x):
        # Additive FP32 masks hold -1e30; FP16 engines saturate them to a finite value.
        if self.dtype == trt.float16:
            floor = self.constant(np.full((1,) * len(x.shape), -3e4), np.float32)
            x = self.n.add_elementwise(x, floor, trt.ElementWiseOperation.MAX).get_output(0)
        return self.cast(x, self.dtype)

    def binary(self, x, y, op):
        if not isinstance(y, trt.ITensor):
            y = self.constant(np.full((1,) * len(x.shape), y), x.dtype)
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

    def linear(self, x, name, bias=True):
        weight = self.weight(name + ".weight")
        w = self.constant(weight.reshape((1,) * (len(x.shape) - 2) + weight.shape), x.dtype)
        y = self.n.add_matrix_multiply(
            x, trt.MatrixOperation.NONE, w, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        if bias:
            y = self.add(
                y,
                self.constant(
                    self.weight(name + ".bias").reshape((1,) * (len(x.shape) - 1) + (-1,)),
                    x.dtype,
                ),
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

    def rms(self, x, name, eps):
        mean = self.n.add_reduce(
            self.mul(x, x), trt.ReduceOperation.AVG, 1 << (len(x.shape) - 1), True
        ).get_output(0)
        root = self.unary(self.add(mean, eps), trt.UnaryOperation.SQRT)
        shape = (1,) * (len(x.shape) - 1) + (-1,)
        return self.mul(
            self.div(x, root), self.constant(self.weight(name + ".weight").reshape(shape))
        )

    def silu(self, x):
        return self.mul(x, self.activate(x, trt.ActivationType.SIGMOID))

    def gelu_tanh(self, x):
        inner = self.mul(
            self.add(x, self.mul(self.mul(self.mul(x, x), x), 0.044715)), np.sqrt(2 / np.pi)
        )
        return self.mul(
            self.mul(x, 0.5), self.add(self.activate(inner, trt.ActivationType.TANH), 1)
        )

    def output(self, x, name):
        x = self.n.add_identity(self.cast(x, trt.float32)).get_output(0)
        x.name = name
        self.n.mark_output(x)

    def attention(self, q, k, v, heads, kv_heads, head_dim, mask=None, scale=None):
        batch, qn, kn = q.shape[0], q.shape[1], k.shape[1]
        q = self.reshape(q, (batch, qn, heads, head_dim), (0, 2, 1, 3))
        k, v = [self.reshape(t, (batch, kn, kv_heads, head_dim), (0, 2, 1, 3)) for t in (k, v)]
        if heads != kv_heads:

            def repeat(t):
                t = self.reshape(t, (batch, kv_heads, 1, kn, head_dim))
                t = self.n.add_slice(
                    t,
                    (0, 0, 0, 0, 0),
                    (batch, kv_heads, heads // kv_heads, kn, head_dim),
                    (1, 1, 0, 1, 1),
                ).get_output(0)
                return self.reshape(t, (batch, heads, kn, head_dim))

            k, v = repeat(k), repeat(v)
        factor = (head_dim**-0.5 if scale is None else scale) ** 0.5
        # Match the reference math attention's two FP32 scaling operations.
        q, k = self.mul(q, factor), self.mul(k, factor)
        score = self.n.add_matrix_multiply(
            q, trt.MatrixOperation.NONE, k, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        if mask is not None:
            score = self.add(score, mask)
        softmax = self.n.add_softmax(score)
        softmax.axes = 8
        out = self.n.add_matrix_multiply(
            softmax.get_output(0), trt.MatrixOperation.NONE, v, trt.MatrixOperation.NONE
        ).get_output(0)
        return self.reshape(self.transpose(out, (0, 2, 1, 3)), (batch, qn, heads * head_dim))

    def mlp(self, x, p):
        return self.linear(
            self.mul(
                self.silu(self.linear(x, p + ".gate_proj", False)),
                self.linear(x, p + ".up_proj", False),
            ),
            p + ".down_proj",
            False,
        )

    def conv(self, x, name, stride=1, padding=0, deconv=False):
        kind = numpy_type(x.dtype)
        w = self.weight(name + ".weight").astype(kind)
        bias = (
            self.weight(name + ".bias").astype(kind) if name + ".bias" in self.w else trt.Weights()
        )
        self.storage += [w, bias]
        create = self.n.add_deconvolution_nd if deconv else self.n.add_convolution_nd
        layer = create(x, w.shape[1] if deconv else w.shape[0], w.shape[2:], w, bias)
        layer.stride_nd = (stride, stride)
        layer.padding_nd = (padding, padding)
        return layer.get_output(0)

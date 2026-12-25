# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Family-private TensorRT graph primitives."""

import numpy as np
import tensorrt as trt


class Graph:
    """Graph primitives in ``dtype`` (fp32, fp16 or bf16).

    Weights and activations use ``dtype``. Norm statistics, the tanh GELU, the
    attention scaling, mask and softmax, and the patch convolution stay fp32 in
    every precision; graph inputs and outputs are fp32. ``quant`` (a
    ``quantization.QuantContext``) replaces the matrix product of the
    projections it lists.
    """

    def __init__(self, network, weights, dtype=trt.float32, quant=None):
        self.n = network
        self.w = weights
        self.dtype = dtype
        self.quant = quant
        self.storage = []

    def weight(self, name):
        if name not in self.w:
            raise ValueError(f"Idefics2 checkpoint is missing {name}")
        value = np.ascontiguousarray(self.w[name], dtype=np.float32)
        if not np.isfinite(value).all():
            raise ValueError(f"Idefics2 checkpoint contains nonfinite {name}")
        self.storage.append(value)
        return value

    def constant(self, value, dtype=np.float32):
        value = np.asarray(value, dtype=dtype)
        if not value.ndim:
            value = value.reshape(1)
        value = np.ascontiguousarray(value)
        self.storage.append(value)
        return self.n.add_constant(value.shape, value).get_output(0)

    def typed(self, value, dtype):
        """A constant of TensorRT type ``dtype`` (bf16 is stored as fp32 and cast)."""
        if dtype == trt.float16:
            return self.constant(value, np.float16)
        return self.cast(self.constant(value), dtype)

    def param(self, value):
        """A weight constant in the build type."""
        return self.typed(value, self.dtype)

    def cast(self, x, dtype):
        return x if x.dtype == dtype else self.n.add_cast(x, dtype).get_output(0)

    def binary(self, x, y, op):
        if not isinstance(y, trt.ITensor):
            y = self.typed(np.full((1,) * len(x.shape), y, dtype=np.float32), x.dtype)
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

    def linear(self, x, name, bias=True, fp32=False):
        """``x @ W.T (+ b)`` in the type of ``x``; ``fp32`` makes it an fp32 GEMM."""
        if fp32:
            x = self.cast(x, trt.float32)
        if not fp32 and self.quant is not None and self.quant.quantized(name):
            y = self.quant.project(self.n, x, self.w[name + ".weight"], name)
        else:
            weight = self.weight(name + ".weight")
            weight = weight.reshape((1,) * (len(x.shape) - 2) + weight.shape)
            w = self.constant(weight) if x.dtype == trt.float32 else self.typed(weight, x.dtype)
            y = self.n.add_matrix_multiply(
                x, trt.MatrixOperation.NONE, w, trt.MatrixOperation.TRANSPOSE
            ).get_output(0)
        if bias:
            b = self.weight(name + ".bias").reshape((1,) * (len(x.shape) - 1) + (-1,))
            y = self.add(y, self.constant(b) if y.dtype == trt.float32 else self.typed(b, y.dtype))
        return y

    def norm(self, x, name, eps):
        dtype, x = x.dtype, self.cast(x, trt.float32)
        shape = (1,) * (len(x.shape) - 1) + (-1,)
        layer = self.n.add_normalization(
            x,
            self.constant(self.weight(name + ".weight").reshape(shape)),
            self.constant(self.weight(name + ".bias").reshape(shape)),
            1 << (len(x.shape) - 1),
        )
        layer.epsilon = eps
        return self.cast(layer.get_output(0), dtype)

    def rms(self, x, name, eps):
        dtype, x = x.dtype, self.cast(x, trt.float32)
        mean = self.n.add_reduce(
            self.mul(x, x), trt.ReduceOperation.AVG, 1 << (len(x.shape) - 1), True
        ).get_output(0)
        root = self.unary(self.add(mean, eps), trt.UnaryOperation.SQRT)
        shape = (1,) * (len(x.shape) - 1) + (-1,)
        return self.cast(
            self.mul(
                self.div(x, root), self.constant(self.weight(name + ".weight").reshape(shape))
            ),
            dtype,
        )

    def silu(self, x):
        return self.mul(x, self.activate(x, trt.ActivationType.SIGMOID))

    def gelu_tanh(self, x):
        dtype, x = x.dtype, self.cast(x, trt.float32)
        inner = self.mul(
            self.add(x, self.mul(self.mul(self.mul(x, x), x), 0.044715)), np.sqrt(2 / np.pi)
        )
        return self.cast(
            self.mul(self.mul(x, 0.5), self.add(self.activate(inner, trt.ActivationType.TANH), 1)),
            dtype,
        )

    def output(self, x, name):
        x = self.n.add_identity(self.cast(x, trt.float32)).get_output(0)
        x.name = name
        self.n.mark_output(x)

    def attention(self, q, k, v, heads, kv_heads, head_dim, mask=None):
        if heads != kv_heads and q.dtype != trt.float32:
            return self.grouped_attention(q, k, v, heads, kv_heads, head_dim, mask)
        qn, kn = q.shape[1], k.shape[1]
        q = self.reshape(q, (1, qn, heads, head_dim), (0, 2, 1, 3))
        k, v = [self.reshape(t, (1, kn, kv_heads, head_dim), (0, 2, 1, 3)) for t in (k, v)]
        if heads != kv_heads:

            def repeat(t):
                t = self.reshape(t, (1, kv_heads, 1, kn, head_dim))
                t = self.n.add_slice(
                    t,
                    (0, 0, 0, 0, 0),
                    (1, kv_heads, heads // kv_heads, kn, head_dim),
                    (1, 1, 0, 1, 1),
                ).get_output(0)
                return self.reshape(t, (1, heads, kn, head_dim))

            k, v = repeat(k), repeat(v)
        score = self.n.add_matrix_multiply(
            q, trt.MatrixOperation.NONE, k, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        score = self.mul(self.cast(score, trt.float32), head_dim**-0.5)
        if mask is not None:
            score = self.add(score, mask)
        softmax = self.n.add_softmax(score)
        softmax.axes = 8
        out = self.n.add_matrix_multiply(
            self.cast(softmax.get_output(0), v.dtype),
            trt.MatrixOperation.NONE,
            v,
            trt.MatrixOperation.NONE,
        ).get_output(0)
        return self.reshape(self.transpose(out, (0, 2, 1, 3)), (1, qn, heads * head_dim))

    def grouped_attention(self, q, k, v, heads, kv_heads, head_dim, mask=None):
        """16-bit grouped-query attention: each key/value head broadcasts over its query
        group instead of being repeated. TensorRT 11.5 fails to compile the repeated form
        in 16-bit at the 512-row text profile (fused attention kernel out of shared memory).
        Query head ``j * group + i`` reads key/value head ``j``, as the upstream repeat does.
        """
        qn, kn, group = q.shape[1], k.shape[1], heads // kv_heads
        q = self.reshape(q, (1, qn, kv_heads, group, head_dim), (0, 2, 3, 1, 4))
        k, v = [self.reshape(t, (1, kn, kv_heads, 1, head_dim), (0, 2, 3, 1, 4)) for t in (k, v)]
        score = self.n.add_matrix_multiply(
            q, trt.MatrixOperation.NONE, k, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        score = self.mul(self.cast(score, trt.float32), head_dim**-0.5)
        if mask is not None:
            score = self.add(score, self.reshape(mask, (1, 1, 1, *mask.shape[2:])))
        softmax = self.n.add_softmax(score)
        softmax.axes = 16
        out = self.n.add_matrix_multiply(
            self.cast(softmax.get_output(0), v.dtype),
            trt.MatrixOperation.NONE,
            v,
            trt.MatrixOperation.NONE,
        ).get_output(0)
        return self.reshape(self.transpose(out, (0, 3, 1, 2, 4)), (1, qn, heads * head_dim))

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
        w = self.weight(name + ".weight")
        bias = self.weight(name + ".bias") if name + ".bias" in self.w else trt.Weights()
        create = self.n.add_deconvolution_nd if deconv else self.n.add_convolution_nd
        layer = create(x, w.shape[1] if deconv else w.shape[0], w.shape[2:], w, bias)
        layer.stride_nd = (stride, stride)
        layer.padding_nd = (padding, padding)
        return layer.get_output(0)

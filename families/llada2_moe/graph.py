# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Family-private TensorRT graph primitives."""

import numpy as np
import tensorrt as trt


class Graph:
    def __init__(self, network, weights, work=trt.float32, quant=None):
        self.n = network
        self.w = weights
        # Precision of the weight GEMMs (FP32 or BF16); activations stay FP32.
        self.work = work
        # FP8 routed experts (``quantization.QuantContext``) or None.
        self.quant = quant
        self.storage = []

    def weight_constant(self, value):
        """A checkpoint weight constant in the GEMM precision."""
        if self.work == trt.float32:
            return self.constant(value)
        import ml_dtypes

        value = np.ascontiguousarray(np.asarray(value, np.float32).astype(ml_dtypes.bfloat16))
        self.storage.append(value)
        weights = trt.Weights(trt.bfloat16, value.ctypes.data, value.size)
        return self.n.add_constant(value.shape, weights).get_output(0)

    def weight_matmul(self, x, weight):
        """``x @ weight.T`` with a float32 result; BF16 inputs and FP32 accumulation in BF16."""
        if self.work != trt.float32 and x.dtype != self.work:
            x = self.n.add_cast(x, self.work).get_output(0)
        y = self.n.add_matrix_multiply(
            x, trt.MatrixOperation.NONE, weight, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        if y.dtype != trt.float32:
            y = self.n.add_cast(y, trt.float32).get_output(0)
        return y

    def weight(self, name):
        if name not in self.w:
            raise ValueError(f"LLaDA2 checkpoint is missing {name}")
        value = np.ascontiguousarray(self.w[name], dtype=np.float32)
        if not np.isfinite(value).all():
            raise ValueError(f"LLaDA2 checkpoint contains nonfinite {name}")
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

    def linear(self, x, name, bias=True, fp32=False):
        weight = self.weight(name + ".weight")
        weight = weight.reshape((1,) * (len(x.shape) - 2) + weight.shape)
        if fp32:
            y = self.n.add_matrix_multiply(
                x, trt.MatrixOperation.NONE, self.constant(weight), trt.MatrixOperation.TRANSPOSE
            ).get_output(0)
        else:
            y = self.weight_matmul(x, self.weight_constant(weight))
        if bias:
            y = self.add(
                y,
                self.constant(
                    self.weight(name + ".bias").reshape((1,) * (len(x.shape) - 1) + (-1,))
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
        x = self.n.add_identity(x).get_output(0)
        x.name = name
        self.n.mark_output(x)

    def attention(self, q, k, v, heads, kv_heads, head_dim, mask=None, scale=None):
        batch, qn, kn = q.shape[0], q.shape[1], k.shape[1]
        q = self.reshape(q, (batch, qn, heads, head_dim), (0, 2, 1, 3))
        k, v = [self.reshape(t, (batch, kn, kv_heads, head_dim), (0, 2, 1, 3)) for t in (k, v)]
        if heads != kv_heads:
            indices = self.constant(np.repeat(np.arange(kv_heads), heads // kv_heads), np.int32)
            k, v = [self.n.add_gather(t, indices, 1).get_output(0) for t in (k, v)]
        score = self.n.add_matrix_multiply(
            q, trt.MatrixOperation.NONE, k, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        score = self.mul(score, head_dim**-0.5 if scale is None else scale)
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

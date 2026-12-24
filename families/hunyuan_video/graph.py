# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Family-private TensorRT graph primitives."""

import ml_dtypes
import numpy as np
import tensorrt as trt


class Graph:
    """Graph helpers; ``gemm`` is the weight and product type of every linear layer."""

    def __init__(self, network, weights, gemm=trt.float32, quant=None):
        if gemm not in (trt.float32, trt.bfloat16):
            raise ValueError("Hunyuan Video linear layers run in fp32 or bf16")
        if quant is not None and gemm != trt.bfloat16:
            raise ValueError("Hunyuan Video FP8 projections need a bf16 build")
        self.n = network
        self.w = weights
        self.gemm = gemm
        # Optional QuantContext: the projections it names become FP8 products.
        self.quant = quant
        self.storage = []

    def weight(self, name, keep=True):
        """fp32 copy of a checkpoint tensor; ``keep`` holds it until the build ends."""
        if name not in self.w:
            raise ValueError(f"Hunyuan Video checkpoint is missing {name}")
        value = np.ascontiguousarray(self.w[name], dtype=np.float32)
        if not np.isfinite(value).all():
            raise ValueError(f"Hunyuan Video checkpoint contains nonfinite {name}")
        if keep:
            self.storage.append(value)
        return value

    def constant(self, value, dtype=np.float32):
        value = np.asarray(value, dtype=dtype)
        if not value.ndim:
            value = value.reshape(1)
        value = np.ascontiguousarray(value)
        self.storage.append(value)
        if value.dtype == ml_dtypes.bfloat16:
            # TensorRT takes bf16 data only as raw weights.
            value = trt.Weights(trt.bfloat16, value.ctypes.data, value.size)
            return self.n.add_constant(self.storage[-1].shape, value).get_output(0)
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

    def kernel(self, value):
        """Convolution weights in the GEMM type of this graph."""
        if self.gemm != trt.bfloat16:
            return value
        value = np.ascontiguousarray(value, dtype=ml_dtypes.bfloat16)
        self.storage.append(value)
        return trt.Weights(trt.bfloat16, value.ctypes.data, value.size)

    def cast(self, x, dtype):
        return x if x.dtype == dtype else self.n.add_cast(x, dtype).get_output(0)

    def linear(self, x, name, bias=True):
        # In bf16 builds the weights and the product are bf16; the result and
        # everything around it stay fp32.
        bf16 = self.gemm == trt.bfloat16
        # A bf16 or FP8 constant keeps its own copy, so the fp32 one can go.
        weight = self.weight(name + ".weight", keep=not bf16)
        if self.quant is not None and name in self.quant.input_scales:
            y = self.quant.matmul(self.n, self.cast(x, trt.bfloat16), name, weight)
        else:
            dtype = ml_dtypes.bfloat16 if bf16 else np.float32
            w = self.constant(weight.reshape((1,) * (len(x.shape) - 2) + weight.shape), dtype)
            y = self.n.add_matrix_multiply(
                self.cast(x, self.gemm), trt.MatrixOperation.NONE, w, trt.MatrixOperation.TRANSPOSE
            ).get_output(0)
        y = self.cast(y, trt.float32)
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
        w = self.weight(name + ".weight")
        bias = self.weight(name + ".bias") if name + ".bias" in self.w else trt.Weights()
        create = self.n.add_deconvolution_nd if deconv else self.n.add_convolution_nd
        layer = create(x, w.shape[1] if deconv else w.shape[0], w.shape[2:], w, bias)
        layer.stride_nd = (stride, stride)
        layer.padding_nd = (padding, padding)
        return layer.get_output(0)

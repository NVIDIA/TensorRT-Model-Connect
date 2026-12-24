# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Family-private TensorRT graph primitives.

``dtype`` is the work type of the engine: float32 or bfloat16. In a bfloat16 build the
checkpoint weights, the residual streams and the matmuls use the work type; normalization statistics and the attention softmax are computed in float32. The
engine inputs and outputs stay float32 in every build. ``quant`` (an FP8 context, see
``quantization.py``) routes the projections it names through FP8 Q/DQ.
"""

import ml_dtypes
import numpy as np
import tensorrt as trt

_NUMPY_TYPES = {trt.float32: np.float32, trt.bfloat16: ml_dtypes.bfloat16}


class Graph:
    def __init__(self, network, weights, dtype=trt.float32, quant=None):
        if dtype not in _NUMPY_TYPES:
            raise ValueError(f"colqwen2 has no {dtype} work type")
        self.n = network
        self.w = weights
        self.dtype = dtype
        self.quant = quant
        self.storage = []

    def weight(self, name):
        if name not in self.w:
            raise ValueError(f"ColQwen2 checkpoint is missing {name}")
        value = np.ascontiguousarray(self.w[name], dtype=np.float32)
        if not np.isfinite(value).all():
            raise ValueError(f"ColQwen2 checkpoint contains nonfinite {name}")
        self.storage.append(value)
        return value

    def constant(self, value, dtype=np.float32):
        value = np.asarray(value, dtype=dtype)
        if not value.ndim:
            value = value.reshape(1)
        value = np.ascontiguousarray(value)
        self.storage.append(value)
        if value.dtype == ml_dtypes.bfloat16:
            weights = trt.Weights(trt.bfloat16, value.ctypes.data, value.size)
            return self.n.add_constant(value.shape, weights).get_output(0)
        return self.n.add_constant(value.shape, value).get_output(0)

    def work(self, value):
        """Constant in the engine work type."""
        return self.constant(np.asarray(value, np.float32), _NUMPY_TYPES[self.dtype])

    def cast(self, x, dtype):
        if x.dtype == dtype:
            return x
        return self.n.add_cast(x, dtype).get_output(0)

    def binary(self, x, y, op):
        if not isinstance(y, trt.ITensor):
            y = self.constant(
                np.full((1,) * len(x.shape), y, dtype=np.float32), _NUMPY_TYPES[x.dtype]
            )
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
        if self.quant is not None and self.quant.should_quantize(name):
            y = self.quant.matmul(self.n, x, name, weight)
        else:
            w = self.work(weight.reshape((1,) * (len(x.shape) - 2) + weight.shape))
            y = self.n.add_matrix_multiply(
                x, trt.MatrixOperation.NONE, w, trt.MatrixOperation.TRANSPOSE
            ).get_output(0)
        if bias:
            y = self.add(
                y,
                self.work(self.weight(name + ".bias").reshape((1,) * (len(x.shape) - 1) + (-1,))),
            )
        return y

    def norm(self, x, name, eps):
        shape = (1,) * (len(x.shape) - 1) + (-1,)
        layer = self.n.add_normalization(
            self.cast(x, trt.float32),
            self.constant(self.weight(name + ".weight").reshape(shape)),
            self.constant(self.weight(name + ".bias").reshape(shape)),
            1 << (len(x.shape) - 1),
        )
        layer.epsilon = eps
        return self.cast(layer.get_output(0), self.dtype)

    def rms(self, x, name, eps):
        x = self.cast(x, trt.float32)
        mean = self.n.add_reduce(
            self.mul(x, x), trt.ReduceOperation.AVG, 1 << (len(x.shape) - 1), True
        ).get_output(0)
        root = self.unary(self.add(mean, eps), trt.UnaryOperation.SQRT)
        shape = (1,) * (len(x.shape) - 1) + (-1,)
        return self.cast(
            self.mul(
                self.div(x, root), self.constant(self.weight(name + ".weight").reshape(shape))
            ),
            self.dtype,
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
        score = self.n.add_matrix_multiply(
            q, trt.MatrixOperation.NONE, k, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        score = self.mul(self.cast(score, trt.float32), head_dim**-0.5 if scale is None else scale)
        if mask is not None:
            score = self.add(score, mask)
        softmax = self.n.add_softmax(score)
        softmax.axes = 8
        out = self.n.add_matrix_multiply(
            self.cast(softmax.get_output(0), self.dtype),
            trt.MatrixOperation.NONE,
            v,
            trt.MatrixOperation.NONE,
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

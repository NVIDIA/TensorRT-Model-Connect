# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Family-private TensorRT graph primitives.

Work tensors are FP32 or BF16. In BF16 the norm statistics, the conformer attention scores
and Softmax (with the relative positions and the padding mask), the CTC Softmax and the engine
inputs and outputs stay FP32.
"""

import ml_dtypes
import numpy as np
import tensorrt as trt

# Build precision -> TensorRT type of the work tensors.
WORK_TYPES = {"fp32": trt.float32, "bf16": trt.bfloat16}


class Graph:
    def __init__(self, network, weights, precision="fp32", quant=None):
        self.n = network
        self.w = weights
        self.storage = []
        self.work = WORK_TYPES[precision]
        # FP8 projections (quantization.GraniteSpeechPlusQuantContext) or None.
        self.quant = quant

    def weight(self, name):
        if name not in self.w:
            raise ValueError(f"GraniteSpeechPlus checkpoint is missing {name}")
        value = np.ascontiguousarray(self.w[name], dtype=np.float32)
        if not np.isfinite(value).all():
            raise ValueError(f"GraniteSpeechPlus checkpoint contains nonfinite {name}")
        self.storage.append(value)
        return value

    def weights(self, value):
        """``trt.Weights`` of FP32 values in the work type."""
        if self.work == trt.bfloat16:
            value = np.ascontiguousarray(value, dtype=ml_dtypes.bfloat16)
            self.storage.append(value)
            return trt.Weights(trt.bfloat16, value.ctypes.data, value.size)
        value = np.ascontiguousarray(value, dtype=np.float32)
        self.storage.append(value)
        return trt.Weights(value)

    def constant(self, value, dtype=np.float32):
        """A constant; FP32 values use the work type unless ``dtype`` is ``None`` (FP32)."""
        value = np.asarray(value, dtype=np.float32 if dtype is None else dtype)
        if not value.ndim:
            value = value.reshape(1)
        if dtype is np.float32:
            return self.n.add_constant(value.shape, self.weights(value)).get_output(0)
        value = np.ascontiguousarray(value)
        self.storage.append(value)
        return self.n.add_constant(value.shape, value).get_output(0)

    def cast(self, x, dtype):
        if x.dtype == dtype:
            return x
        return self.n.add_cast(x, dtype).get_output(0)

    def binary(self, x, y, op):
        if not isinstance(y, trt.ITensor):
            fp32 = x.dtype == trt.float32
            y = self.constant(
                np.full((1,) * len(x.shape), y, np.float32), None if fp32 else np.float32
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
            w = self.constant(weight.reshape((1,) * (len(x.shape) - 2) + weight.shape))
            y = self.n.add_matrix_multiply(
                x, trt.MatrixOperation.NONE, w, trt.MatrixOperation.TRANSPOSE
            ).get_output(0)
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
            self.cast(x, trt.float32),
            self.constant(self.weight(name + ".weight").reshape(shape), None),
            self.constant(self.weight(name + ".bias").reshape(shape), None),
            1 << (len(x.shape) - 1),
        )
        layer.epsilon = eps
        return self.cast(layer.get_output(0), self.work)

    def rms(self, x, name, eps):
        x = self.cast(x, trt.float32)
        mean = self.n.add_reduce(
            self.mul(x, x), trt.ReduceOperation.AVG, 1 << (len(x.shape) - 1), True
        ).get_output(0)
        root = self.unary(self.add(mean, eps), trt.UnaryOperation.SQRT)
        shape = (1,) * (len(x.shape) - 1) + (-1,)
        weight = self.constant(self.weight(name + ".weight").reshape(shape), None)
        return self.cast(self.mul(self.div(x, root), weight), self.work)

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
        score = self.n.add_matrix_multiply(
            q, trt.MatrixOperation.NONE, k, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        score = self.mul(score, head_dim**-0.5 if scale is None else scale)
        if mask is not None:
            # The FP32 mask is added in the work type (BF16 keeps the FP32 range).
            score = self.add(score, self.cast(mask, self.work))
        return self.reshape(
            self.transpose(self.attend(score, v), (0, 2, 1, 3)), (batch, qn, heads * head_dim)
        )

    def attend(self, score, v):
        """Softmax over the last axis of ``score``, then the product with ``v``."""
        softmax = self.n.add_softmax(score)
        softmax.axes = 1 << (len(score.shape) - 1)
        return self.n.add_matrix_multiply(
            self.cast(softmax.get_output(0), self.work),
            trt.MatrixOperation.NONE,
            v,
            trt.MatrixOperation.NONE,
        ).get_output(0)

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

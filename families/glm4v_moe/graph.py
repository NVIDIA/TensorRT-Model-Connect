# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Family-private typed BF16 arithmetic and explicit reference FP32 boundaries."""

import ml_dtypes
import numpy as np
import tensorrt as trt


class Graph:
    def __init__(self, network, weights):
        self.n, self.w = network, weights
        self.storage = []

    def weight(self, name, dtype=None):
        if name not in self.w:
            raise ValueError(f"glm4v_moe missing checkpoint tensor {name}")
        value = np.ascontiguousarray(self.w[name], dtype=dtype)
        if not np.isfinite(value).all():
            raise ValueError(f"glm4v_moe nonfinite checkpoint tensor {name}")
        return value

    def constant(self, value, dtype=None):
        if dtype is None and not isinstance(value, np.ndarray):
            dtype = np.float32
        value = np.ascontiguousarray(np.asarray(value, dtype=dtype))
        if not value.ndim:
            value = value.reshape(1)
        self.storage.append(value)
        if value.dtype == ml_dtypes.bfloat16:
            weights = trt.Weights(trt.bfloat16, value.ctypes.data, value.size)
        else:
            weights = trt.Weights(value)
        return self.n.add_constant(value.shape, weights).get_output(0)

    def cast(self, value, dtype):
        return value if value.dtype == dtype else self.n.add_cast(value, dtype).get_output(0)

    def binary(self, x, y, op):
        if not isinstance(y, trt.ITensor):
            dtype = ml_dtypes.bfloat16 if x.dtype == trt.bfloat16 else np.float32
            y = self.constant(np.full((1,) * len(x.shape), y, dtype=dtype))
        original = x.dtype
        # PyTorch BF16 pointwise kernels compute in FP32 and round each result.
        # Explicit casts retain those boundaries when TensorRT fuses operations.
        if original == trt.bfloat16:
            x, y = self.cast(x, trt.float32), self.cast(y, trt.float32)
        return self.cast(self.n.add_elementwise(x, y, op).get_output(0), original)

    def add(self, x, y):
        return self.binary(x, y, trt.ElementWiseOperation.SUM)

    def mul(self, x, y):
        return self.binary(x, y, trt.ElementWiseOperation.PROD)

    def div(self, x, y):
        return self.binary(x, y, trt.ElementWiseOperation.DIV)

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

    def take(self, x, indices, axis):
        return self.n.add_gather(x, self.constant(indices, np.int32), axis).get_output(0)

    def linear(self, x, name, bias=False):
        dtype = ml_dtypes.bfloat16 if x.dtype == trt.bfloat16 else np.float32
        weight = self.weight(name + ".weight", dtype)
        if bias:
            # A 1x1 convolution retains the linear layer's fused accumulator bias.
            out, hidden = weight.shape
            x = self.reshape(self.transpose(x, (0, 2, 1)), (1, hidden, -1, 1))
            x = self.conv(x, name, (1, 1), weight.reshape(out, hidden, 1, 1), fused_bias=True)
            return self.transpose(self.reshape(x, (1, out, -1)), (0, 2, 1))
        weight = self.constant(weight.reshape((1,) * (len(x.shape) - 2) + weight.shape))
        return self.matmul(x, weight, transpose=True)

    def conv(self, x, name, stride, weight=None, fused_bias=False):
        weight = self.weight(name + ".weight", ml_dtypes.bfloat16) if weight is None else weight
        bias = self.weight(name + ".bias", ml_dtypes.bfloat16)
        self.storage.extend((weight, bias))
        layer = self.n.add_convolution_nd(
            x,
            weight.shape[0],
            weight.shape[2:],
            trt.Weights(trt.bfloat16, weight.ctypes.data, weight.size),
            trt.Weights(trt.bfloat16, bias.ctypes.data, bias.size)
            if fused_bias
            else trt.Weights(),
        )
        layer.stride_nd = stride
        result = layer.get_output(0)
        if not fused_bias:
            # The original convolutions add bias after rounding their BF16 output.
            shape = (1, -1) + (1,) * (len(x.shape) - 2)
            result = self.add(result, self.constant(bias.reshape(shape)))
        return result

    def slice(self, x, start, size):
        return self.n.add_slice(x, tuple(start), tuple(size), (1,) * len(size)).get_output(0)

    def norm(self, x, name, eps):
        original = x.dtype
        x = self.cast(x, trt.float32)
        shape = (1,) * (len(x.shape) - 1) + (-1,)
        layer = self.n.add_normalization(
            x,
            self.constant(self.weight(name + ".weight", np.float32).reshape(shape)),
            self.constant(self.weight(name + ".bias", np.float32).reshape(shape)),
            1 << (len(x.shape) - 1),
        )
        layer.epsilon = eps
        return self.cast(layer.get_output(0), original)

    def gelu(self, x):
        original = x.dtype
        x = self.n.add_activation(
            self.cast(x, trt.float32), trt.ActivationType.GELU_ERF
        ).get_output(0)
        return self.cast(x, original)

    def attention(self, q, k, v, heads, kv, dim, mask=None, *, score_name=None):
        q = self.reshape(q, (1, -1, heads, dim), (0, 2, 1, 3))
        k, v = [self.reshape(t, (1, -1, kv, dim), (0, 2, 1, 3)) for t in (k, v)]
        if heads != kv:
            indices = np.repeat(np.arange(kv), heads // kv)
            k, v = [self.take(t, indices, 1) for t in (k, v)]
        score = self.matmul(q, k, transpose=True)
        if score_name is not None:
            # Keep the eager vision path's BF16 QK rounding boundary during fusion.
            score.name = score_name
            if not self.n.mark_debug(score):
                raise RuntimeError(f"Could not preserve BF16 attention scores for {score_name}")
        score = self.cast(self.mul(self.cast(score, trt.float32), dim**-0.5), trt.bfloat16)
        if mask is not None:
            score = self.add(score, mask)
        softmax = self.n.add_softmax(self.cast(score, trt.float32))
        softmax.axes = 8
        out = self.matmul(self.cast(softmax.get_output(0), trt.bfloat16), v)
        return self.reshape(self.transpose(out, (0, 2, 1, 3)), (1, -1, heads * dim))

    def matmul(self, x, y, transpose=False):
        return self.n.add_matrix_multiply(
            x,
            trt.MatrixOperation.NONE,
            y,
            trt.MatrixOperation.TRANSPOSE if transpose else trt.MatrixOperation.NONE,
        ).get_output(0)

    def rms(self, x, name, eps):
        original = x.dtype
        x = self.cast(x, trt.float32)
        mean = self.n.add_reduce(
            self.mul(x, x),
            trt.ReduceOperation.AVG,
            1 << (len(x.shape) - 1),
            True,
        ).get_output(0)
        root = self.n.add_unary(self.add(mean, eps), trt.UnaryOperation.SQRT).get_output(0)
        inverse = self.div(self.constant(np.ones((1,) * len(x.shape), np.float32)), root)
        x = self.cast(self.mul(x, inverse), original)
        dtype = ml_dtypes.bfloat16 if original == trt.bfloat16 else np.float32
        weight = self.weight(name + ".weight", dtype)
        return self.mul(x, self.constant(weight.reshape((1,) * (len(x.shape) - 1) + (-1,))))

    def silu(self, x):
        original = x.dtype
        x = self.cast(x, trt.float32)
        sigmoid = self.n.add_activation(x, trt.ActivationType.SIGMOID).get_output(0)
        return self.cast(self.mul(x, sigmoid), original)

    def mlp(self, x, name):
        gate = self.silu(self.linear(x, name + ".gate_proj"))
        return self.linear(self.mul(gate, self.linear(x, name + ".up_proj")), name + ".down_proj")

    def output(self, x, name):
        x = self.n.add_identity(x).get_output(0)
        x.name = name
        self.n.mark_output(x)

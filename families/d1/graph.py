# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Strongly typed TensorRT expressions for the d1 graphs.

Each operation keeps the reference's rounding points: BF16 tensors between modules, FP32 inside
normalizations, activations, rotary embedding and the short convolution.
"""

import math

import numpy as np
import tensorrt as trt


class Graph:
    def __init__(self, network, weights, fp8=None):
        self.n = network
        self.weights = weights
        self.fp8 = fp8  # quantization.FP8Projections of an FP8 build
        self.keep = []  # host constant storage must outlive the engine build

    # ---- constants and casts ----------------------------------------------------------------

    def const(self, value, dtype=trt.float32):
        if hasattr(value, "detach"):
            import torch

            tensor = value.detach().cpu().contiguous()
            if dtype == trt.bfloat16:
                if tensor.dtype != torch.bfloat16:
                    raise TypeError("BF16 constants must come from BF16 checkpoint tensors")
                array = np.array(tensor.view(torch.int16).numpy().view(np.uint16), copy=True)
                weights = trt.Weights(trt.bfloat16, array.ctypes.data, array.size)
                self.keep.extend([array, weights])
                return self.n.add_constant(tuple(tensor.shape), weights).get_output(0)
            value = tensor.float().numpy()
        if dtype == trt.bfloat16:
            raise TypeError("BF16 constants must come from BF16 checkpoint tensors")
        array = np.array(value, dtype=np.int32 if dtype == trt.int32 else np.float32, copy=True, order="C")
        weights = trt.Weights(array)
        self.keep.extend([array, weights])
        return self.n.add_constant(array.shape, weights).get_output(0)

    def cast(self, x, dtype):
        return x if x.dtype == dtype else self.n.add_cast(x, dtype).get_output(0)

    def scalar(self, value, like):
        return self.cast(self.const(np.full((1,) * len(like.shape), value, np.float32)), like.dtype)

    # ---- elementwise and shape ----------------------------------------------------------------

    def binary(self, a, b, op):
        if not isinstance(b, trt.ITensor):
            b = self.scalar(b, a)
        return self.n.add_elementwise(a, b, op).get_output(0)

    def add(self, a, b):
        return self.binary(a, b, trt.ElementWiseOperation.SUM)

    def sub(self, a, b):
        return self.binary(a, b, trt.ElementWiseOperation.SUB)

    def mul(self, a, b):
        return self.binary(a, b, trt.ElementWiseOperation.PROD)

    def div(self, a, b):
        return self.binary(a, b, trt.ElementWiseOperation.DIV)

    def unary(self, x, op):
        return self.n.add_unary(x, op).get_output(0)

    def activation(self, x, kind):
        return self.n.add_activation(x, kind).get_output(0)

    def reshape(self, x, shape):
        layer = self.n.add_shuffle(x)
        layer.reshape_dims = shape
        return layer.get_output(0)

    def permute(self, x, order):
        layer = self.n.add_shuffle(x)
        layer.first_transpose = order
        return layer.get_output(0)

    def concat(self, xs, axis):
        layer = self.n.add_concatenation(xs)
        layer.axis = axis % len(xs[0].shape)
        return layer.get_output(0)

    def columns(self, x, start, size):
        """Columns [start, start + size) of a dynamic-row matrix, or of a [rows, heads, dim] tensor."""
        rank = len(x.shape)
        starts = [0] * rank
        starts[-1] = start
        shape = self.cast(self.n.add_shape(x).get_output(0), trt.int32)
        dims = [
            self.n.add_gather(shape, self.const([i], trt.int32), 0).get_output(0)
            if i < rank - 1
            else self.const([size], trt.int32)
            for i in range(rank)
        ]
        layer = self.n.add_slice(x, starts, [1] * rank, [1] * rank)
        layer.set_input(2, self.concat(dims, 0))
        return layer.get_output(0)

    def gather(self, x, indices, axis=0):
        return self.n.add_gather(x, indices, axis).get_output(0)

    def mm(self, a, b, transpose_b=False):
        return self.n.add_matrix_multiply(
            a,
            trt.MatrixOperation.NONE,
            b,
            trt.MatrixOperation.TRANSPOSE if transpose_b else trt.MatrixOperation.NONE,
        ).get_output(0)

    def reduce_mean(self, x):
        return self.n.add_reduce(x, trt.ReduceOperation.AVG, 1 << (len(x.shape) - 1), True).get_output(0)

    # ---- model operations ---------------------------------------------------------------------

    def linear(self, x, name, bias=True):
        """x @ W^T (+ b) in BF16; the reference's nn.Linear on BF16 tensors."""
        if self.fp8 is not None and name in self.fp8:
            return self.fp8.linear(self, x, name)
        weight = self.const(self.weights[name + ".weight"], trt.bfloat16)
        if len(x.shape) > 2:
            weight = self.reshape(weight, (1,) * (len(x.shape) - 2) + tuple(weight.shape))
        if not bias:
            return self.mm(x, weight, True)
        y = self.mm(self.cast(x, trt.float32), self.cast(weight, trt.float32), True)
        b = self.cast(self.const(self.weights[name + ".bias"], trt.bfloat16), trt.float32)
        y = self.add(y, self.reshape(b, (1,) * (len(x.shape) - 1) + (b.shape[0],)))
        return self.cast(y, trt.bfloat16)

    def layer_norm(self, x, name, eps):
        """torch.layer_norm on BF16: FP32 statistics and affine, one rounding to BF16."""
        f = self.cast(x, trt.float32)
        shape = (1,) * (len(x.shape) - 1) + (x.shape[-1],)
        scale = self.reshape(self.cast(self.const(self.weights[name + ".weight"], trt.bfloat16), trt.float32), shape)
        bias = self.reshape(self.cast(self.const(self.weights[name + ".bias"], trt.bfloat16), trt.float32), shape)
        layer = self.n.add_normalization(f, scale, bias, 1 << (len(x.shape) - 1))
        layer.epsilon = eps
        return self.cast(layer.get_output(0), trt.bfloat16)

    def rms_norm(self, x, weight, eps):
        """The release's RMSNorm: FP32 statistics, the normalized value rounded to BF16, then the
        BF16 weight applied."""
        f = self.cast(x, trt.float32)
        variance = self.reduce_mean(self.mul(f, f))
        inverse = self.unary(self.unary(self.add(variance, eps), trt.UnaryOperation.SQRT), trt.UnaryOperation.RECIP)
        normalized = self.cast(self.mul(f, inverse), trt.bfloat16)
        w = self.const(weight, trt.bfloat16)
        return self.mul(normalized, self.reshape(w, (1,) * (len(x.shape) - 1) + (w.shape[0],)))

    def silu(self, x):
        f = self.cast(x, trt.float32)
        return self.cast(self.mul(f, self.activation(f, trt.ActivationType.SIGMOID)), x.dtype)

    def gelu(self, x, kind):
        return self.cast(self.activation(self.cast(x, trt.float32), kind), x.dtype)

    def attention(self, q, k, v, scale, causal):
        """q, k, v as [1, heads, rows, dim] (k, v may have fewer heads).

        When `scale` is an exact power of two, scaling q in the input type is exact so TensorRT's
        fused attention can be used directly; otherwise apply the scale to FP32 scores before
        softmax to avoid an extra BF16 rounding step on q.
        """
        if math.frexp(scale)[0] == 0.5:
            q = self.cast(self.mul(self.cast(q, trt.float32), scale), q.dtype)
            layer = self.n.add_attention(q, k, v, trt.AttentionNormalizationOp.SOFTMAX, causal)
            layer.decomposable = True
            return layer.get_output(0)
        if causal or k.shape[1] != q.shape[1]:
            raise ValueError("non-power-of-two attention scale is only implemented for unmasked MHA")
        scores = self.mul(self.mm(self.cast(q, trt.float32), self.cast(k, trt.float32), True), scale)
        softmax = self.n.add_softmax(scores)
        softmax.axes = 1 << 3
        return self.cast(self.mm(softmax.get_output(0), self.cast(v, trt.float32)), v.dtype)

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly typed FP32 and BF16 operations for the AuraFlow component engines."""

from __future__ import annotations

import ml_dtypes
import numpy as np
import tensorrt as trt

COMPUTE_TYPES = {
    "fp32": trt.float32,
    "bf16": trt.bfloat16,
}


class Graph:
    def __init__(self, net: trt.INetworkDefinition, precision: str = "fp32") -> None:
        if precision not in COMPUTE_TYPES:
            raise ValueError(f"unsupported AuraFlow compute precision {precision!r}")
        self.net = net
        self.precision = precision
        self.dtype = COMPUTE_TYPES[precision]
        self.weights: list[np.ndarray] = []

    def constant(self, value, dtype: trt.DataType | None = None) -> trt.ITensor:
        target = self.dtype if dtype is None else dtype
        array = np.asarray(value)
        if target == trt.bfloat16:
            host = np.ascontiguousarray(array.astype(ml_dtypes.bfloat16, copy=False))
            weights = trt.Weights(trt.bfloat16, host.ctypes.data, host.size)
        elif target == trt.float32:
            host = np.ascontiguousarray(array.astype(np.float32, copy=False))
            weights = trt.Weights(host)
        elif target == trt.int32:
            host = np.ascontiguousarray(array.astype(np.int32, copy=False))
            weights = trt.Weights(host)
        else:
            raise ValueError(f"unsupported AuraFlow constant dtype {target}")
        self.weights.append(host)
        return self.net.add_constant(tuple(array.shape), weights).get_output(0)

    def cast(self, x: trt.ITensor, dtype: trt.DataType) -> trt.ITensor:
        if x.dtype == dtype:
            return x
        return self.net.add_cast(x, dtype).get_output(0)

    def scalar(self, value: float, like: trt.ITensor) -> trt.ITensor:
        return self.constant(np.full((1,) * len(like.shape), value, dtype=np.float32), like.dtype)

    def reshape(self, x: trt.ITensor, shape: tuple[int, ...]) -> trt.ITensor:
        layer = self.net.add_shuffle(x)
        layer.reshape_dims = shape
        return layer.get_output(0)

    def transpose(self, x: trt.ITensor, order: tuple[int, ...]) -> trt.ITensor:
        layer = self.net.add_shuffle(x)
        layer.first_transpose = trt.Permutation(list(order))
        return layer.get_output(0)

    def concat(self, tensors: list[trt.ITensor], axis: int) -> trt.ITensor:
        layer = self.net.add_concatenation(tensors)
        layer.axis = axis % len(tensors[0].shape)
        return layer.get_output(0)

    def gather_index(
        self, x: trt.ITensor, index: int, axis: int, *, keepdims: bool = False
    ) -> trt.ITensor:
        indices = self.constant(
            np.array([index] if keepdims else index, dtype=np.int32), trt.int32
        )
        return self.net.add_gather(x, indices, axis % len(x.shape)).get_output(0)

    def slice(self, x: trt.ITensor, axis: int, start: int, size: int) -> trt.ITensor:
        axis = axis % len(x.shape)
        if -1 in x.shape:
            indices = self.constant(np.arange(start, start + size, dtype=np.int32), trt.int32)
            return self.net.add_gather(x, indices, axis).get_output(0)
        offsets = [0] * len(x.shape)
        shape = list(x.shape)
        offsets[axis] = start
        shape[axis] = size
        return self.net.add_slice(x, offsets, shape, (1,) * len(shape)).get_output(0)

    def add(self, a: trt.ITensor, b: trt.ITensor) -> trt.ITensor:
        return self.net.add_elementwise(a, b, trt.ElementWiseOperation.SUM).get_output(0)

    def sub(self, a: trt.ITensor, b: trt.ITensor) -> trt.ITensor:
        return self.net.add_elementwise(a, b, trt.ElementWiseOperation.SUB).get_output(0)

    def mul(self, a: trt.ITensor, b: trt.ITensor) -> trt.ITensor:
        return self.net.add_elementwise(a, b, trt.ElementWiseOperation.PROD).get_output(0)

    def unary(self, x: trt.ITensor, op: trt.UnaryOperation) -> trt.ITensor:
        return self.net.add_unary(x, op).get_output(0)

    def mean(self, x: trt.ITensor) -> trt.ITensor:
        return self.net.add_reduce(x, trt.ReduceOperation.AVG, 1 << (len(x.shape) - 1), True).get_output(0)

    def silu(self, x: trt.ITensor) -> trt.ITensor:
        sigmoid = self.net.add_activation(x, trt.ActivationType.SIGMOID).get_output(0)
        return self.mul(x, sigmoid)

    def normalize(self, x: trt.ITensor, eps: float, *, center: bool) -> trt.ITensor:
        x32 = self.cast(x, trt.float32)
        values = self.sub(x32, self.mean(x32)) if center else x32
        variance = self.mean(self.mul(values, values))
        root = self.unary(self.add(variance, self.scalar(eps, variance)), trt.UnaryOperation.SQRT)
        normalized = self.net.add_elementwise(values, root, trt.ElementWiseOperation.DIV).get_output(0)
        return self.cast(normalized, x.dtype)

    def linear(
        self,
        x: trt.ITensor,
        weight: np.ndarray,
        bias: np.ndarray | None = None,
        *,
        dtype: trt.DataType | None = None,
    ) -> trt.ITensor:
        out_width, in_width = weight.shape
        if x.shape[-1] != in_width:
            raise ValueError(f"linear input width {x.shape[-1]} differs from weight width {in_width}")
        target = self.dtype if dtype is None else dtype
        x_in = self.cast(x, target)
        rank = len(x_in.shape)
        matrix = self.constant(weight.reshape((1,) * (rank - 2) + weight.shape), target)
        product = self.net.add_matrix_multiply(
            x_in, trt.MatrixOperation.NONE, matrix, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        if bias is None:
            return product
        return self.add(product, self.constant(bias.reshape((1,) * (rank - 1) + (out_width,)), target))

    def attention(
        self,
        q: trt.ITensor,
        k: trt.ITensor,
        v: trt.ITensor,
        *,
        scale: float = 1.0,
        mask: trt.ITensor | None = None,
    ) -> trt.ITensor:
        if scale != 1.0:
            q32 = self.cast(q, trt.float32)
            q = self.cast(self.mul(q32, self.scalar(scale, q32)), q.dtype)
        layer = self.net.add_attention(q, k, v, trt.AttentionNormalizationOp.SOFTMAX, False)
        if layer is None:
            raise RuntimeError("TensorRT refused add_attention for AuraFlow")
        layer.decomposable = True
        if mask is not None:
            layer.mask = mask
        return layer.get_output(0)

    def output(self, x: trt.ITensor, name: str) -> None:
        x.name = name
        self.net.mark_output(x)

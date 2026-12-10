# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Strongly typed TensorRT primitives for Llama 4 vision and MoE language stages."""

from __future__ import annotations

import math
from typing import Callable

import ml_dtypes
import numpy as np
import tensorrt as trt


BF16 = np.dtype(ml_dtypes.bfloat16)
EW = trt.ElementWiseOperation
UNARY = trt.UnaryOperation
MATRIX = trt.MatrixOperation


class Graph:
    """Own host constant buffers referenced by TensorRT until serialization completes."""

    def __init__(
        self,
        network: trt.INetworkDefinition,
        weights: Callable[[str], np.ndarray],
    ) -> None:
        self.net = network
        self.weights = weights
        self.storage: list[np.ndarray] = []

    def constant(self, array: np.ndarray, shape: tuple[int, ...] | None = None) -> trt.ITensor:
        arr = array if array.flags.c_contiguous else np.ascontiguousarray(array)
        self.storage.append(arr)
        if arr.dtype == BF16 or arr.dtype == np.uint16:
            trt_weights = trt.Weights(trt.bfloat16, arr.ctypes.data, arr.size)
        else:
            trt_weights = trt.Weights(arr)
        dims = arr.shape if shape is None else shape
        return self.net.add_constant(dims, trt_weights).get_output(0)

    def scalar(
        self, value: float | int, rank: int, dtype: trt.DataType = trt.float32
    ) -> trt.ITensor:
        if dtype == trt.int32:
            return self.constant(np.full((1,) * rank, int(value), dtype=np.int32))
        if dtype == trt.int64:
            return self.constant(np.full((1,) * rank, int(value), dtype=np.int64))
        base = self.constant(np.full((1,) * rank, float(value), dtype=np.float32))
        return self.cast(base, dtype)

    def cast(self, x: trt.ITensor, dtype: trt.DataType) -> trt.ITensor:
        return x if x.dtype == dtype else self.net.add_cast(x, dtype).get_output(0)

    def binary(self, a: trt.ITensor, b: trt.ITensor, op: trt.ElementWiseOperation) -> trt.ITensor:
        return self.net.add_elementwise(a, b, op).get_output(0)

    def add(self, a: trt.ITensor, b: trt.ITensor) -> trt.ITensor:
        return self.binary(a, b, EW.SUM)

    def sub(self, a: trt.ITensor, b: trt.ITensor) -> trt.ITensor:
        return self.binary(a, b, EW.SUB)

    def mul(self, a: trt.ITensor, b: trt.ITensor) -> trt.ITensor:
        return self.binary(a, b, EW.PROD)

    def div(self, a: trt.ITensor, b: trt.ITensor) -> trt.ITensor:
        return self.binary(a, b, EW.DIV)

    def unary(self, x: trt.ITensor, op: trt.UnaryOperation) -> trt.ITensor:
        return self.net.add_unary(x, op).get_output(0)

    def activation(self, x: trt.ITensor, kind: trt.ActivationType) -> trt.ITensor:
        return self.net.add_activation(x, kind).get_output(0)

    def reduce_last(self, x: trt.ITensor, op: trt.ReduceOperation) -> trt.ITensor:
        return self.net.add_reduce(x, op, 1 << (len(x.shape) - 1), True).get_output(0)

    def reshape(
        self,
        x: trt.ITensor,
        shape: tuple[int, ...],
        *,
        before: tuple[int, ...] | None = None,
        after: tuple[int, ...] | None = None,
    ) -> trt.ITensor:
        layer = self.net.add_shuffle(x)
        if before is not None:
            layer.first_transpose = trt.Permutation(before)
        layer.reshape_dims = shape
        if after is not None:
            layer.second_transpose = trt.Permutation(after)
        return layer.get_output(0)

    def transpose(self, x: trt.ITensor, perm: tuple[int, ...]) -> trt.ITensor:
        layer = self.net.add_shuffle(x)
        layer.first_transpose = trt.Permutation(perm)
        return layer.get_output(0)

    def concat(self, tensors: list[trt.ITensor], axis: int) -> trt.ITensor:
        layer = self.net.add_concatenation(tensors)
        layer.axis = axis
        return layer.get_output(0)

    def matrix(
        self,
        x: trt.ITensor,
        y: trt.ITensor,
        y_op: trt.MatrixOperation = MATRIX.NONE,
    ) -> trt.ITensor:
        return self.net.add_matrix_multiply(x, MATRIX.NONE, y, y_op).get_output(0)

    def parameter(self, name: str, rank: int, *, suffix: str = ".weight") -> trt.ITensor:
        values = self.weights(name + suffix)
        if values.ndim > rank:
            raise ValueError(f"Invalid Llama 4 weight rank for {name}{suffix}")
        return self.constant(values, (1,) * (rank - values.ndim) + values.shape)

    def linear(
        self,
        x: trt.ITensor,
        name: str,
        *,
        bias: bool = False,
    ) -> trt.ITensor:
        rank = len(x.shape)
        weight = self.parameter(name, rank)
        out = self.matrix(x, weight, MATRIX.TRANSPOSE)
        if bias:
            out = self.add(out, self.parameter(name, rank, suffix=".bias"))
        return out

    def rms_norm_unweighted(self, x: trt.ITensor, eps: float) -> trt.ITensor:
        """Overflow-safe FP32 RMS normalization without affine weight (Llama4TextL2Norm)."""
        eps32 = float(np.float32(eps))
        eps_root_val = float(np.float32(math.sqrt(eps32))) if eps32 > 0.0 else 0.0
        if (
            not np.isfinite(eps32)
            or eps32 <= 0.0
            or not np.isfinite(eps_root_val)
            or eps_root_val <= 0.0
        ):
            raise ValueError("Normalization eps must stay positive after FP32 sqrt")
        rank = len(x.shape)
        x32 = self.cast(x, trt.float32)
        peak = self.reduce_last(self.unary(x32, UNARY.ABS), trt.ReduceOperation.MAX)
        eps_root = self.scalar(eps_root_val, rank, trt.float32)
        scale = self.binary(peak, eps_root, EW.MAX)
        scaled = self.div(x32, scale)
        variance = self.reduce_last(self.mul(scaled, scaled), trt.ReduceOperation.AVG)
        scaled_eps = self.div(eps_root, scale)
        shifted = self.add(variance, self.mul(scaled_eps, scaled_eps))
        floor = self.scalar(float(np.finfo(np.float32).tiny), rank, trt.float32)
        denom = self.unary(self.binary(shifted, floor, EW.MAX), UNARY.SQRT)
        return self.cast(self.div(scaled, denom), x.dtype)

    def rms_norm(self, x: trt.ITensor, name: str, eps: float) -> trt.ITensor:
        """Overflow-safe FP32 RMSNorm rounding before the BF16 affine scale."""
        normalized = self.rms_norm_unweighted(x, eps)
        gamma = self.parameter(name, len(x.shape))
        return self.mul(normalized, gamma)

    def layer_norm(self, x: trt.ITensor, name: str, eps: float) -> trt.ITensor:
        """Overflow-safe FP32 LayerNorm with FP32 affine scale and bias."""
        eps32 = float(np.float32(eps))
        eps_root_val = float(np.float32(math.sqrt(eps32))) if eps32 > 0.0 else 0.0
        if (
            not np.isfinite(eps32)
            or eps32 <= 0.0
            or not np.isfinite(eps_root_val)
            or eps_root_val <= 0.0
        ):
            raise ValueError("Normalization eps must stay positive after FP32 sqrt")
        rank = len(x.shape)
        x32 = self.cast(x, trt.float32)
        peak = self.reduce_last(self.unary(x32, UNARY.ABS), trt.ReduceOperation.MAX)
        eps_root = self.scalar(eps_root_val, rank, trt.float32)
        scale = self.binary(peak, eps_root, EW.MAX)
        scaled = self.div(x32, scale)
        mean = self.reduce_last(scaled, trt.ReduceOperation.AVG)
        centered = self.sub(scaled, mean)
        variance = self.reduce_last(self.mul(centered, centered), trt.ReduceOperation.AVG)
        scaled_eps = self.div(eps_root, scale)
        shifted = self.add(variance, self.mul(scaled_eps, scaled_eps))
        floor = self.scalar(float(np.finfo(np.float32).tiny), rank, trt.float32)
        denom = self.unary(self.binary(shifted, floor, EW.MAX), UNARY.SQRT)
        normalized = self.div(centered, denom)
        gamma = self.cast(self.parameter(name, rank), trt.float32)
        beta = self.cast(self.parameter(name, rank, suffix=".bias"), trt.float32)
        return self.cast(self.add(self.mul(normalized, gamma), beta), x.dtype)

    def silu_f32(self, x: trt.ITensor) -> trt.ITensor:
        """Exact FP32 SiLU kept in FP32 for downstream gating."""
        x32 = self.cast(x, trt.float32)
        return self.mul(x32, self.activation(x32, trt.ActivationType.SIGMOID))

    def silu(self, x: trt.ITensor) -> trt.ITensor:
        """Exact FP32 SiLU rounded back to x.dtype."""
        return self.cast(self.silu_f32(x), x.dtype)

    def gelu(self, x: trt.ITensor) -> trt.ITensor:
        """Exact erf GELU (nn.GELU()) evaluated in FP32 and rounded back to x.dtype."""
        rank = len(x.shape)
        x32 = self.cast(x, trt.float32)
        inv_sqrt2 = self.scalar(1.0 / math.sqrt(2.0), rank, trt.float32)
        erf_term = self.unary(self.mul(x32, inv_sqrt2), UNARY.ERF)
        half = self.scalar(0.5, rank, trt.float32)
        one = self.scalar(1.0, rank, trt.float32)
        return self.cast(self.mul(self.mul(x32, half), self.add(one, erf_term)), x.dtype)

    def complex_rope(
        self,
        x: trt.ITensor,
        cos: trt.ITensor,
        sin: trt.ITensor,
        *,
        heads: int,
        head_dim: int,
    ) -> trt.ITensor:
        """Interleaved complex RoPE on ``[rows, heads, head_dim]`` in FP32."""
        half = head_dim // 2
        x32 = self.cast(x, trt.float32)
        pairs = self.reshape(x32, (-1, heads, half, 2))
        shape = self.net.add_shape(pairs).get_output(0)
        rows = self.net.add_slice(shape, (0,), (1,), (1,)).get_output(0)
        slice_size = self.concat(
            [rows, self.constant(np.array([heads, half, 1], dtype=np.int64))], axis=0
        )
        even_layer = self.net.add_slice(pairs, (0, 0, 0, 0), (1, 1, 1, 1), (1, 1, 1, 1))
        even_layer.set_input(2, slice_size)
        odd_layer = self.net.add_slice(pairs, (0, 0, 0, 1), (1, 1, 1, 1), (1, 1, 1, 1))
        odd_layer.set_input(2, slice_size)
        even = self.reshape(even_layer.get_output(0), (-1, heads, half))
        odd = self.reshape(odd_layer.get_output(0), (-1, heads, half))
        out_r = self.sub(self.mul(even, cos), self.mul(odd, sin))
        out_i = self.add(self.mul(even, sin), self.mul(odd, cos))
        stacked = self.concat(
            [
                self.reshape(out_r, (-1, heads, half, 1)),
                self.reshape(out_i, (-1, heads, half, 1)),
            ],
            axis=3,
        )
        return self.cast(self.reshape(stacked, (-1, heads, head_dim)), x.dtype)

    def output(self, x: trt.ITensor, name: str) -> None:
        x.name = name
        self.net.mark_output(x)

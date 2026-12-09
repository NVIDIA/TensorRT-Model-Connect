# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly-typed TensorRT graph helpers with BF16 constant retention and FP32 guards."""

from __future__ import annotations

import math

import ml_dtypes
import numpy as np
import tensorrt as trt

BF16 = np.dtype(ml_dtypes.bfloat16)


class TrtGraph:
    """Wrap an INetworkDefinition and keep every constant buffer alive until build completes."""

    def __init__(self, network: trt.INetworkDefinition, dtype: trt.DataType = trt.bfloat16) -> None:
        self.n = network
        self.dtype = dtype
        self._owned: list[np.ndarray] = []

    def retain(self, array: np.ndarray) -> np.ndarray:
        if not array.flags.c_contiguous:
            array = np.ascontiguousarray(array)
        self._owned.append(array)
        return array

    def const(self, values: np.ndarray, shape: tuple[int, ...] | None = None) -> trt.ITensor:
        array = np.asarray(values)
        if shape is not None:
            array = array.reshape(shape)
        array = self.retain(array)
        if array.dtype == BF16:
            weights = trt.Weights(trt.bfloat16, array.ctypes.data, array.size)
        else:
            weights = trt.Weights(array)
        return self.n.add_constant(array.shape, weights).get_output(0)

    def scalar(
        self, value: float | int, rank: int, dtype: np.dtype | type = np.float32
    ) -> trt.ITensor:
        return self.const(np.full((1,) * rank, value, dtype=dtype))

    def cast(self, tensor: trt.ITensor, dtype: trt.DataType | None) -> trt.ITensor:
        if dtype is None:
            dtype = self.dtype
        if tensor.dtype == dtype:
            return tensor
        return self.n.add_cast(tensor, dtype).get_output(0)

    def elt(self, a: trt.ITensor, b: trt.ITensor, op: trt.ElementWiseOperation) -> trt.ITensor:
        return self.n.add_elementwise(a, b, op).get_output(0)

    def add(self, a: trt.ITensor, b: trt.ITensor) -> trt.ITensor:
        return self.elt(a, b, trt.ElementWiseOperation.SUM)

    def sub(self, a: trt.ITensor, b: trt.ITensor) -> trt.ITensor:
        return self.elt(a, b, trt.ElementWiseOperation.SUB)

    def mul(self, a: trt.ITensor, b: trt.ITensor) -> trt.ITensor:
        return self.elt(a, b, trt.ElementWiseOperation.PROD)

    def div(self, a: trt.ITensor, b: trt.ITensor) -> trt.ITensor:
        return self.elt(a, b, trt.ElementWiseOperation.DIV)

    def unary(self, x: trt.ITensor, op: trt.UnaryOperation) -> trt.ITensor:
        return self.n.add_unary(x, op).get_output(0)

    def reshape(self, x: trt.ITensor, dims: tuple[int, ...]) -> trt.ITensor:
        layer = self.n.add_shuffle(x)
        layer.reshape_dims = dims
        return layer.get_output(0)

    def permute(self, x: trt.ITensor, order: tuple[int, ...]) -> trt.ITensor:
        layer = self.n.add_shuffle(x)
        layer.first_transpose = trt.Permutation(list(order))
        return layer.get_output(0)

    def gather(self, x: trt.ITensor, indices: trt.ITensor, axis: int) -> trt.ITensor:
        return self.n.add_gather(x, indices, axis).get_output(0)

    def columns(self, x: trt.ITensor, start: int, stop: int) -> trt.ITensor:
        axis = len(x.shape) - 1
        return self.gather(x, self.const(np.arange(start, stop, dtype=np.int32)), axis)

    def concat(self, tensors: list[trt.ITensor], axis: int) -> trt.ITensor:
        layer = self.n.add_concatenation(tensors)
        layer.axis = axis
        return layer.get_output(0)

    def sigmoid(self, x: trt.ITensor) -> trt.ITensor:
        return self.n.add_activation(x, trt.ActivationType.SIGMOID).get_output(0)

    def silu(self, x: trt.ITensor, out_dtype: trt.DataType | None = None) -> trt.ITensor:
        fp = self.cast(x, trt.float32)
        return self.cast(self.mul(fp, self.sigmoid(fp)), out_dtype)

    def linear(
        self,
        x: trt.ITensor,
        weight: np.ndarray,
        *,
        bias: np.ndarray | None = None,
        out_dtype: trt.DataType | None = None,
        fp32_accum: bool = False,
    ) -> trt.ITensor:
        """Matrix multiply ``x @ weight.T`` with optional FP32 accumulation and bias."""
        w = self.const(weight)
        if fp32_accum:
            y = self.n.add_matrix_multiply(
                self.cast(x, trt.float32),
                trt.MatrixOperation.NONE,
                self.cast(w, trt.float32),
                trt.MatrixOperation.TRANSPOSE,
            ).get_output(0)
        else:
            y = self.n.add_matrix_multiply(
                self.cast(x, self.dtype),
                trt.MatrixOperation.NONE,
                self.cast(w, self.dtype),
                trt.MatrixOperation.TRANSPOSE,
            ).get_output(0)
            y = self.cast(y, trt.float32) if bias is not None else y
        if bias is not None:
            b = self.const(bias.astype(np.float32), (1,) * (len(y.shape) - 1) + (-1,))
            y = self.add(self.cast(y, trt.float32), b)
        return self.cast(y, out_dtype)

    def _safe_scale_factor(self, x_fp32: trt.ITensor, width: int, axis: int) -> trt.ITensor:
        """Exact power-of-two downscaling for rows whose FP32 sum of squares could overflow."""
        rank = len(x_fp32.shape)
        absolute = self.unary(x_fp32, trt.UnaryOperation.ABS)
        maximum = self.n.add_reduce(
            absolute, trt.ReduceOperation.MAX, 1 << axis, keep_dims=True
        ).get_output(0)
        limit = math.sqrt(float(np.finfo(np.float32).max) / max(width, 1)) / 2.0
        large = self.elt(maximum, self.scalar(limit, rank), trt.ElementWiseOperation.GREATER)
        return self.n.add_select(
            large, self.scalar(2.0**-80, rank), self.scalar(1.0, rank)
        ).get_output(0)

    def rms_norm_zero_centered(
        self,
        x: trt.ITensor,
        weight_fp32: np.ndarray,
        eps: float,
        *,
        axis: int = -1,
        out_dtype: trt.DataType | None = None,
    ) -> trt.ITensor:
        """Qwen4MoeTextRMSNorm: ``(x_fp32 / sqrt(mean(x^2) + eps) * (1 + weight)).to(out_dtype)``."""
        rank = len(x.shape)
        resolved_axis = axis if axis >= 0 else rank + axis
        width = int(weight_fp32.shape[-1])
        fp = self.cast(x, trt.float32)
        factor = self._safe_scale_factor(fp, width, resolved_axis)
        scaled = self.mul(fp, factor)
        mean = self.n.add_reduce(
            self.mul(scaled, scaled), trt.ReduceOperation.AVG, 1 << resolved_axis, keep_dims=True
        ).get_output(0)
        scaled_eps = self.mul(self.mul(self.scalar(eps, rank), factor), factor)
        denom = self.unary(self.add(mean, scaled_eps), trt.UnaryOperation.SQRT)
        normed = self.div(scaled, denom)
        gamma = self.const(1.0 + weight_fp32.astype(np.float32))
        return self.cast(self.mul(normed, gamma), out_dtype)

    def l2_norm_fp32(self, x: trt.ITensor, width: int, eps: float = 1e-6) -> trt.ITensor:
        """Overflow-safe FP32 L2 normalization along the last dimension."""
        rank = len(x.shape)
        axis = rank - 1
        fp = self.cast(x, trt.float32)
        factor = self._safe_scale_factor(fp, width, axis)
        scaled = self.mul(fp, factor)
        ss = self.n.add_reduce(
            self.mul(scaled, scaled), trt.ReduceOperation.SUM, 1 << axis, keep_dims=True
        ).get_output(0)
        scaled_eps = self.mul(self.mul(self.scalar(eps, rank), factor), factor)
        denom = self.unary(self.add(ss, scaled_eps), trt.UnaryOperation.SQRT)
        return self.div(scaled, denom)

    def layer_norm(
        self,
        x: trt.ITensor,
        weight_fp32: np.ndarray,
        bias_fp32: np.ndarray,
        eps: float = 1e-6,
        *,
        out_dtype: trt.DataType | None = None,
    ) -> trt.ITensor:
        """Overflow-safe FP32 LayerNorm along the last dimension."""
        rank = len(x.shape)
        axis = rank - 1
        width = int(weight_fp32.shape[-1])
        fp = self.cast(x, trt.float32)
        mean = self.n.add_reduce(
            fp, trt.ReduceOperation.AVG, 1 << axis, keep_dims=True
        ).get_output(0)
        centered = self.sub(fp, mean)
        factor = self._safe_scale_factor(centered, width, axis)
        scaled = self.mul(centered, factor)
        var = self.n.add_reduce(
            self.mul(scaled, scaled), trt.ReduceOperation.AVG, 1 << axis, keep_dims=True
        ).get_output(0)
        scaled_eps = self.mul(self.mul(self.scalar(eps, rank), factor), factor)
        denom = self.unary(self.add(var, scaled_eps), trt.UnaryOperation.SQRT)
        normed = self.div(scaled, denom)
        gamma = self.const(weight_fp32.astype(np.float32), (1,) * (rank - 1) + (width,))
        beta = self.const(bias_fp32.astype(np.float32), (1,) * (rank - 1) + (width,))
        return self.cast(self.add(self.mul(normed, gamma), beta), out_dtype)

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly typed BF16/FP32 TensorRT graph helpers for the Aria family.

All normalizations (LayerNorm, RMSNorm), non-linear activations (GELU-tanh, SiLU),
SwiGLU products, attention scores/softmax/context, rotary rotations, and MoE
router/weighted-expert accumulations execute in FP32 to prevent reduced-precision
overflow, underflow, and accumulation drift.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import ml_dtypes
import numpy as np

if TYPE_CHECKING:
    import tensorrt as trt


def _trt():
    import tensorrt as trt

    return trt


class Graph:
    """One strongly typed TRT network plus host buffers kept alive until build completes."""

    def __init__(self, network: trt.INetworkDefinition, work: trt.DataType):
        trt = _trt()
        if work not in (trt.bfloat16, trt.float32):
            raise ValueError("Aria networks compute in BF16 or FP32")
        self.trt = trt
        self.network = network
        self.work = work
        self._keep: list[np.ndarray] = []

    def const(self, values: np.ndarray, dtype: trt.DataType | None = None) -> trt.ITensor:
        """Add a constant tensor in ``dtype`` (defaulting floating arrays to ``self.work``)."""
        trt = self.trt
        arr = np.asarray(values)
        if dtype is None:
            dtype = (
                self.work
                if arr.dtype.kind == "f" or arr.dtype == ml_dtypes.bfloat16
                else trt.int32
            )
        if dtype == trt.bfloat16:
            if arr.dtype == ml_dtypes.bfloat16:
                buf = np.ascontiguousarray(arr)
                if not np.all(np.isfinite(buf)):
                    raise ValueError("Aria checkpoint constant contains non-finite values")
            else:
                f32 = np.asarray(arr, dtype=np.float32)
                if not np.all(np.isfinite(f32)):
                    raise ValueError("Aria checkpoint constant contains non-finite values")
                buf = np.ascontiguousarray(f32.astype(ml_dtypes.bfloat16))
                if not np.all(np.isfinite(buf)):
                    raise ValueError("Aria checkpoint constant overflows bfloat16")
            self._keep.append(buf)
            weights = trt.Weights(trt.bfloat16, buf.ctypes.data, buf.size)
        elif dtype == trt.float32:
            buf = np.ascontiguousarray(arr, dtype=np.float32)
            if not np.all(np.isfinite(buf)):
                raise ValueError("Aria checkpoint constant contains non-finite values")
            self._keep.append(buf)
            weights = trt.Weights(buf)
        elif dtype == trt.int32:
            buf = np.ascontiguousarray(arr, dtype=np.int32)
            self._keep.append(buf)
            weights = trt.Weights(buf)
        else:
            raise ValueError(f"Unsupported Aria constant dtype {dtype}")
        shape = buf.shape if buf.ndim else (1,)
        return self.network.add_constant(shape, weights).get_output(0)

    def scalar(self, value: float, rank: int, dtype: trt.DataType | None = None) -> trt.ITensor:
        return self.const(
            np.full((1,) * rank, value, dtype=np.float32),
            self.trt.float32 if dtype is None else dtype,
        )

    def cast(self, tensor: trt.ITensor, dtype: trt.DataType) -> trt.ITensor:
        return tensor if tensor.dtype == dtype else self.network.add_cast(tensor, dtype).get_output(0)

    def f32(self, tensor: trt.ITensor) -> trt.ITensor:
        return self.cast(tensor, self.trt.float32)

    def binary(self, a: trt.ITensor, b: trt.ITensor, op: trt.ElementWiseOperation) -> trt.ITensor:
        return self.network.add_elementwise(a, b, op).get_output(0)

    def add(self, a: trt.ITensor, b: trt.ITensor) -> trt.ITensor:
        return self.binary(a, b, self.trt.ElementWiseOperation.SUM)

    def sub(self, a: trt.ITensor, b: trt.ITensor) -> trt.ITensor:
        return self.binary(a, b, self.trt.ElementWiseOperation.SUB)

    def mul(self, a: trt.ITensor, b: trt.ITensor) -> trt.ITensor:
        return self.binary(a, b, self.trt.ElementWiseOperation.PROD)

    def reshape(
        self,
        tensor: trt.ITensor,
        shape: tuple[int, ...],
        transpose: tuple[int, ...] | None = None,
    ) -> trt.ITensor:
        layer = self.network.add_shuffle(tensor)
        layer.reshape_dims = tuple(shape)
        if transpose is not None:
            layer.second_transpose = self.trt.Permutation(list(transpose))
        return layer.get_output(0)

    def transpose(self, tensor: trt.ITensor, order: tuple[int, ...]) -> trt.ITensor:
        layer = self.network.add_shuffle(tensor)
        layer.first_transpose = self.trt.Permutation(list(order))
        return layer.get_output(0)

    def slice(
        self,
        tensor: trt.ITensor,
        start: tuple[int, ...],
        shape: tuple[int, ...],
    ) -> trt.ITensor:
        return self.network.add_slice(
            tensor, tuple(start), tuple(shape), (1,) * len(start)
        ).get_output(0)

    def concat(self, tensors: list[trt.ITensor], axis: int) -> trt.ITensor:
        layer = self.network.add_concatenation(list(tensors))
        layer.axis = axis
        return layer.get_output(0)

    def gather(self, data: trt.ITensor, indices: trt.ITensor, axis: int) -> trt.ITensor:
        return self.network.add_gather(data, indices, axis).get_output(0)

    def reduce(
        self,
        tensor: trt.ITensor,
        op: trt.ReduceOperation,
        axis: int,
        keep: bool = True,
    ) -> trt.ITensor:
        return self.network.add_reduce(tensor, op, 1 << axis, keep).get_output(0)

    def unary(self, tensor: trt.ITensor, op: trt.UnaryOperation) -> trt.ITensor:
        return self.network.add_unary(tensor, op).get_output(0)

    def sigmoid(self, tensor: trt.ITensor) -> trt.ITensor:
        return self.network.add_activation(tensor, self.trt.ActivationType.SIGMOID).get_output(0)

    def softmax(self, tensor: trt.ITensor, axis: int) -> trt.ITensor:
        layer = self.network.add_softmax(tensor)
        layer.axes = 1 << axis
        return layer.get_output(0)

    def matmul(
        self,
        a: trt.ITensor,
        b: trt.ITensor,
        *,
        transpose_b: bool = False,
    ) -> trt.ITensor:
        op_b = (
            self.trt.MatrixOperation.TRANSPOSE if transpose_b else self.trt.MatrixOperation.NONE
        )
        return self.network.add_matrix_multiply(
            a, self.trt.MatrixOperation.NONE, b, op_b
        ).get_output(0)

    def linear(
        self,
        x: trt.ITensor,
        weight: np.ndarray,
        bias: np.ndarray | None = None,
    ) -> trt.ITensor:
        """``x @ weight.T (+ bias)`` with HF ``[out, in]`` weight in ``self.work``."""
        rank = len(x.shape)
        w = self.const(weight)
        if rank != 2:
            w = self.reshape(w, (1,) * (rank - 2) + tuple(weight.shape))
        y = self.matmul(x, w, transpose_b=True)
        if bias is not None:
            b = self.const(np.asarray(bias).reshape((1,) * (rank - 1) + (-1,)))
            y = self.add(y, b)
        return y

    def silu_f32(self, x: trt.ITensor) -> trt.ITensor:
        """SiLU evaluated in FP32 and kept in FP32 for SwiGLU multiplication."""
        x32 = self.f32(x)
        return self.mul(x32, self.sigmoid(x32))

    def gelu_tanh_f32(self, x: trt.ITensor) -> trt.ITensor:
        """Tanh-approximated GELU (``gelu_pytorch_tanh`` / ``gelu_new``) kept in FP32."""
        rank = len(x.shape)
        x32 = self.f32(x)
        cube = self.mul(self.mul(x32, x32), x32)
        inner = self.add(x32, self.mul(cube, self.scalar(0.044715, rank)))
        inner = self.mul(inner, self.scalar(math.sqrt(2.0 / math.pi), rank))
        tanh = self.network.add_activation(inner, self.trt.ActivationType.TANH).get_output(0)
        return self.mul(
            self.mul(x32, self.scalar(0.5, rank)),
            self.add(tanh, self.scalar(1.0, rank)),
        )

    def gelu_tanh(self, x: trt.ITensor) -> trt.ITensor:
        """Tanh-approximated GELU evaluated in FP32 and rounded to ``x.dtype``."""
        return self.cast(self.gelu_tanh_f32(x), x.dtype)

    def normalize_rms_f32(self, x32: trt.ITensor, axis: int, eps: float) -> trt.ITensor:
        """Return ``x32 / sqrt(mean(x32^2) + eps)`` scaled by ``max(max(|x32|), 1)`` to avoid overflow."""
        rank = len(x32.shape)
        abs_x = self.unary(x32, self.trt.UnaryOperation.ABS)
        max_abs = self.reduce(abs_x, self.trt.ReduceOperation.MAX, axis)
        scale = self.binary(max_abs, self.scalar(1.0, rank), self.trt.ElementWiseOperation.MAX)
        inv_scale = self.unary(scale, self.trt.UnaryOperation.RECIP)
        scaled = self.mul(x32, inv_scale)
        mean_sq = self.reduce(self.mul(scaled, scaled), self.trt.ReduceOperation.AVG, axis)
        eps_scaled = self.mul(self.mul(self.scalar(eps, rank), inv_scale), inv_scale)
        denom = self.unary(self.add(mean_sq, eps_scaled), self.trt.UnaryOperation.SQRT)
        is_zero = self.binary(denom, self.scalar(0.0, rank), self.trt.ElementWiseOperation.EQUAL)
        safe_denom = self.network.add_select(is_zero, self.scalar(1.0, rank), denom).get_output(0)
        return self.mul(scaled, self.unary(safe_denom, self.trt.UnaryOperation.RECIP))

    def rms_norm(self, x: trt.ITensor, weight: np.ndarray, eps: float) -> trt.ITensor:
        """RMSNorm in FP32 (overflow-safe scaling, variance, and affine), rounded once to ``x.dtype``."""
        rank = len(x.shape)
        x32 = self.f32(x)
        normalized = self.normalize_rms_f32(x32, rank - 1, eps)
        gamma = self.const(
            np.asarray(weight, dtype=np.float32).reshape((1,) * (rank - 1) + (-1,)),
            self.trt.float32,
        )
        return self.cast(self.mul(normalized, gamma), x.dtype)

    def layer_norm(
        self,
        x: trt.ITensor,
        weight: np.ndarray,
        bias: np.ndarray,
        eps: float,
    ) -> trt.ITensor:
        """LayerNorm in FP32, pre-scaled before mean/centering to prevent overflow, rounded once."""
        rank = len(x.shape)
        x32 = self.f32(x)
        abs_x = self.unary(x32, self.trt.UnaryOperation.ABS)
        max_abs = self.reduce(abs_x, self.trt.ReduceOperation.MAX, rank - 1)
        scale = self.binary(max_abs, self.scalar(1.0, rank), self.trt.ElementWiseOperation.MAX)
        inv_scale = self.unary(scale, self.trt.UnaryOperation.RECIP)
        scaled = self.mul(x32, inv_scale)
        mean_s = self.reduce(scaled, self.trt.ReduceOperation.AVG, rank - 1)
        centered_s = self.sub(scaled, mean_s)
        var_s = self.reduce(self.mul(centered_s, centered_s), self.trt.ReduceOperation.AVG, rank - 1)
        eps_s = self.mul(self.mul(self.scalar(eps, rank), inv_scale), inv_scale)
        denom = self.unary(self.add(var_s, eps_s), self.trt.UnaryOperation.SQRT)
        is_zero = self.binary(denom, self.scalar(0.0, rank), self.trt.ElementWiseOperation.EQUAL)
        safe_denom = self.network.add_select(is_zero, self.scalar(1.0, rank), denom).get_output(0)
        normalized = self.mul(centered_s, self.unary(safe_denom, self.trt.UnaryOperation.RECIP))
        shape = (1,) * (rank - 1) + (-1,)
        gamma = self.const(np.asarray(weight, dtype=np.float32).reshape(shape), self.trt.float32)
        beta = self.const(np.asarray(bias, dtype=np.float32).reshape(shape), self.trt.float32)
        return self.cast(self.add(self.mul(normalized, gamma), beta), x.dtype)

    def attention(
        self,
        q: trt.ITensor,
        k: trt.ITensor,
        v: trt.ITensor,
        scale: float,
        mask: trt.ITensor | None = None,
    ) -> trt.ITensor:
        """Scaled dot-product attention in FP32, scaling before Q@K^T to prevent product overflow."""
        rank = len(q.shape)
        half_scale = self.scalar(math.sqrt(scale), rank)
        q_scaled = self.mul(self.f32(q), half_scale)
        k_scaled = self.mul(self.f32(k), half_scale)
        scores = self.matmul(q_scaled, k_scaled, transpose_b=True)
        if mask is not None:
            scores = self.add(scores, mask)
        probs = self.softmax(scores, rank - 1)
        return self.matmul(probs, self.f32(v))

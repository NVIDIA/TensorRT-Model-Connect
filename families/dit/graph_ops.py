# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly typed TensorRT graph helpers owned by the DiT family."""

from __future__ import annotations

import ml_dtypes
import numpy as np
import tensorrt as trt

COMPUTE_TYPES = {
    "fp32": trt.float32,
    "bf16": trt.bfloat16,
    "fp16": trt.float16,
}


class Graph:
    """Strongly typed TensorRT network builder with overflow-safe FP32 boundaries."""

    def __init__(self, network: trt.INetworkDefinition, precision: str) -> None:
        if precision not in COMPUTE_TYPES:
            raise ValueError(f"unsupported compute precision {precision!r}")
        self.network = network
        self.precision = precision
        self.dtype = COMPUTE_TYPES[precision]
        self._owners: list[np.ndarray] = []

    def constant(self, values: np.ndarray, dtype: trt.DataType | None = None) -> trt.ITensor:
        target = self.dtype if dtype is None else dtype
        array = np.asarray(values)
        if not np.isfinite(array).all():
            raise ValueError("constant values must be finite")
        if target == trt.bfloat16:
            host = np.ascontiguousarray(array.astype(ml_dtypes.bfloat16, copy=False))
            if not np.isfinite(host.astype(np.float32)).all():
                raise ValueError("constant overflowed bfloat16")
            weights = trt.Weights(trt.bfloat16, host.ctypes.data, host.size)
        elif target == trt.float16:
            host = np.ascontiguousarray(array.astype(np.float16, copy=False))
            if not np.isfinite(host).all():
                raise ValueError("constant overflowed float16")
            weights = trt.Weights(host)
        elif target == trt.float32:
            host = np.ascontiguousarray(array.astype(np.float32, copy=False))
            weights = trt.Weights(host)
        elif target == trt.int32:
            host = np.ascontiguousarray(array.astype(np.int32, copy=False))
            weights = trt.Weights(host)
        else:
            raise ValueError(f"unsupported constant dtype {target}")
        self._owners.append(host)
        return self.network.add_constant(tuple(array.shape), weights).get_output(0)

    def scalar(self, value: float, like: trt.ITensor) -> trt.ITensor:
        rank = len(like.shape)
        return self.constant(np.full((1,) * rank, value, dtype=np.float32), like.dtype)

    def cast(self, tensor: trt.ITensor, dtype: trt.DataType) -> trt.ITensor:
        if tensor.dtype == dtype:
            return tensor
        return self.network.add_cast(tensor, dtype).get_output(0)

    def reshape(self, tensor: trt.ITensor, shape: tuple[int, ...]) -> trt.ITensor:
        layer = self.network.add_shuffle(tensor)
        layer.reshape_dims = tuple(shape)
        return layer.get_output(0)

    def transpose(self, tensor: trt.ITensor, order: tuple[int, ...]) -> trt.ITensor:
        layer = self.network.add_shuffle(tensor)
        layer.first_transpose = trt.Permutation(list(order))
        return layer.get_output(0)

    def slice(
        self, tensor: trt.ITensor, start: tuple[int, ...], shape: tuple[int, ...]
    ) -> trt.ITensor:
        stride = (1,) * len(start)
        return self.network.add_slice(tensor, tuple(start), tuple(shape), stride).get_output(0)

    def concat(self, tensors: list[trt.ITensor], axis: int) -> trt.ITensor:
        layer = self.network.add_concatenation(tensors)
        layer.axis = axis % len(tensors[0].shape)
        return layer.get_output(0)

    def _binary(
        self, left: trt.ITensor, right: trt.ITensor, op: trt.ElementWiseOperation
    ) -> trt.ITensor:
        if left.dtype != right.dtype:
            raise TypeError(f"element-wise dtype mismatch: {left.dtype} vs {right.dtype}")
        return self.network.add_elementwise(left, right, op).get_output(0)

    def add(self, left: trt.ITensor, right: trt.ITensor) -> trt.ITensor:
        return self._binary(left, right, trt.ElementWiseOperation.SUM)

    def sub(self, left: trt.ITensor, right: trt.ITensor) -> trt.ITensor:
        return self._binary(left, right, trt.ElementWiseOperation.SUB)

    def mul(self, left: trt.ITensor, right: trt.ITensor) -> trt.ITensor:
        return self._binary(left, right, trt.ElementWiseOperation.PROD)

    def div(self, left: trt.ITensor, right: trt.ITensor) -> trt.ITensor:
        return self._binary(left, right, trt.ElementWiseOperation.DIV)

    def minimum(self, left: trt.ITensor, right: trt.ITensor) -> trt.ITensor:
        return self._binary(left, right, trt.ElementWiseOperation.MIN)

    def maximum(self, left: trt.ITensor, right: trt.ITensor) -> trt.ITensor:
        return self._binary(left, right, trt.ElementWiseOperation.MAX)

    def unary(self, tensor: trt.ITensor, op: trt.UnaryOperation) -> trt.ITensor:
        return self.network.add_unary(tensor, op).get_output(0)

    def activation(self, tensor: trt.ITensor, kind: trt.ActivationType) -> trt.ITensor:
        return self.network.add_activation(tensor, kind).get_output(0)

    def mean(self, tensor: trt.ITensor, axis: int) -> trt.ITensor:
        axis = axis % len(tensor.shape)
        return self.network.add_reduce(tensor, trt.ReduceOperation.AVG, 1 << axis, True).get_output(
            0
        )

    def reduce_min(self, tensor: trt.ITensor, axis: int) -> trt.ITensor:
        axis = axis % len(tensor.shape)
        return self.network.add_reduce(tensor, trt.ReduceOperation.MIN, 1 << axis, True).get_output(
            0
        )

    def reduce_max(self, tensor: trt.ITensor, axis: int) -> trt.ITensor:
        axis = axis % len(tensor.shape)
        return self.network.add_reduce(tensor, trt.ReduceOperation.MAX, 1 << axis, True).get_output(
            0
        )

    def amax(self, tensor: trt.ITensor, axis: int) -> trt.ITensor:
        axis = axis % len(tensor.shape)
        return self.network.add_reduce(
            self.unary(tensor, trt.UnaryOperation.ABS),
            trt.ReduceOperation.MAX,
            1 << axis,
            True,
        ).get_output(0)

    def linear(
        self,
        tensor: trt.ITensor,
        weight: np.ndarray,
        bias: np.ndarray | None = None,
        *,
        dtype: trt.DataType | None = None,
        out_dtype: trt.DataType | None = None,
    ) -> trt.ITensor:
        storage_dtype = self.dtype if dtype is None else dtype
        result_dtype = storage_dtype if out_dtype is None else out_dtype
        rank = len(tensor.shape)
        out_features, in_features = weight.shape
        if tensor.shape[-1] != in_features:
            raise ValueError(f"linear input width {tensor.shape[-1]} != weight {in_features}")
        matrix_stored = self.constant(
            weight.reshape((1,) * (rank - 2) + weight.shape), storage_dtype
        )
        # Keep reduced-precision GEMMs in FP32 through bias addition so finite FP32 sums do not
        # round to FP16/BF16 infinity before adding a cancelling bias.
        matmul_dtype = (
            trt.float32 if storage_dtype in (trt.float16, trt.bfloat16) else storage_dtype
        )
        x = self.cast(tensor, matmul_dtype)
        matrix = self.cast(matrix_stored, matmul_dtype)
        product = self.network.add_matrix_multiply(
            x, trt.MatrixOperation.NONE, matrix, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        if bias is not None:
            product = self.cast(product, trt.float32)
            bias_const = self.constant(
                bias.reshape((1,) * (rank - 1) + (out_features,)), trt.float32
            )
            product = self.add(product, bias_const)
        return self.cast(product, result_dtype)

    def conv2d(
        self,
        tensor: trt.ITensor,
        weight: np.ndarray,
        bias: np.ndarray | None,
        padding: int,
        stride: int = 1,
        *,
        dtype: trt.DataType | None = None,
        out_dtype: trt.DataType | None = None,
    ) -> trt.ITensor:
        storage_dtype = self.dtype if dtype is None else dtype
        result_dtype = storage_dtype if out_dtype is None else out_dtype
        out_channels, _, kh, kw = weight.shape
        kernel_stored = self.constant(weight, storage_dtype)
        conv_dtype = trt.float32 if storage_dtype in (trt.float16, trt.bfloat16) else storage_dtype
        x = self.cast(tensor, conv_dtype)
        kernel = self.cast(kernel_stored, conv_dtype)
        layer = self.network.add_convolution_nd(
            x, out_channels, (kh, kw), trt.Weights(), trt.Weights()
        )
        layer.set_input(1, kernel)
        layer.padding_nd = (padding, padding)
        layer.stride_nd = (stride, stride)
        out = layer.get_output(0)
        if bias is not None:
            out = self.cast(out, trt.float32)
            out = self.add(out, self.constant(bias.reshape(1, out_channels, 1, 1), trt.float32))
        return self.cast(out, result_dtype)

    def silu(self, tensor: trt.ITensor, *, out_dtype: trt.DataType | None = None) -> trt.ITensor:
        target = tensor.dtype if out_dtype is None else out_dtype
        x = self.cast(tensor, trt.float32)
        # For x <= -104, sigmoid(x) flushes to 0.0 in float32; clamping the left factor avoids
        # (-Inf) * 0.0 = NaN on negative saturation while leaving all x > -104 bit-identical.
        x_safe = self.maximum(x, self.scalar(-104.0, x))
        return self.cast(
            self.mul(x_safe, self.activation(x_safe, trt.ActivationType.SIGMOID)), target
        )

    def gelu(
        self,
        tensor: trt.ITensor,
        approximate: str = "gelu-approximate",
        *,
        out_dtype: trt.DataType | None = None,
    ) -> trt.ITensor:
        target = tensor.dtype if out_dtype is None else out_dtype
        x32 = self.cast(tensor, trt.float32)
        x_safe = self.maximum(x32, self.scalar(-104.0, x32))
        kind = (
            trt.ActivationType.GELU_TANH
            if approximate == "gelu-approximate"
            else trt.ActivationType.GELU_ERF
        )
        return self.cast(self.activation(x_safe, kind), target)

    def _safe_standardize_last_axis(self, x32: trt.ITensor, eps: float) -> trt.ITensor:
        """Standardize ``x32`` along its last axis using exact power-of-two pre-scaling."""
        peak = self.amax(x32, -1)
        gt_50 = self.network.add_elementwise(
            peak, self.scalar(float(2.0**50), peak), trt.ElementWiseOperation.GREATER
        ).get_output(0)
        gt_90 = self.network.add_elementwise(
            peak, self.scalar(float(2.0**90), peak), trt.ElementWiseOperation.GREATER
        ).get_output(0)
        mid_scale = self.network.add_select(
            gt_50, self.scalar(float(2.0**40), peak), self.scalar(1.0, peak)
        ).get_output(0)
        safe_scale = self.network.add_select(
            gt_90, self.scalar(float(2.0**80), peak), mid_scale
        ).get_output(0)
        u = self.div(x32, safe_scale)
        centered = self.sub(u, self.mean(u, -1))
        variance = self.mean(self.mul(centered, centered), -1)
        scaled_eps = self.div(self.div(self.scalar(eps, variance), safe_scale), safe_scale)
        min_denom_sq = self.scalar(float(np.finfo(np.float32).tiny), variance)
        denom = self.unary(
            self.maximum(self.add(variance, scaled_eps), min_denom_sq), trt.UnaryOperation.SQRT
        )
        return self.div(centered, denom)

    def layer_norm(
        self,
        tensor: trt.ITensor,
        eps: float,
        affine: tuple[np.ndarray, np.ndarray] | None = None,
        *,
        out_dtype: trt.DataType | None = None,
    ) -> trt.ITensor:
        target = tensor.dtype if out_dtype is None else out_dtype
        x32 = self.cast(tensor, trt.float32)
        normalized = self._safe_standardize_last_axis(x32, eps)
        if affine is not None:
            weight, bias = affine
            shape = (1,) * (len(tensor.shape) - 1) + (tensor.shape[-1],)
            gamma = self.constant(weight.reshape(shape), trt.float32)
            beta = self.constant(bias.reshape(shape), trt.float32)
            normalized = self.add(self.mul(normalized, gamma), beta)
        return self.cast(normalized, target)

    def group_norm(
        self,
        tensor: trt.ITensor,
        groups: int,
        weight: np.ndarray,
        bias: np.ndarray,
        eps: float,
        *,
        out_dtype: trt.DataType | None = None,
    ) -> trt.ITensor:
        target = tensor.dtype if out_dtype is None else out_dtype
        n, channels, height, width = tensor.shape
        x32 = self.cast(tensor, trt.float32)
        grouped = self.reshape(x32, (n, groups, (channels // groups) * height * width))
        standardized = self._safe_standardize_last_axis(grouped, eps)
        normalized = self.reshape(standardized, (n, channels, height, width))
        gamma = self.constant(weight.reshape(1, channels, 1, 1), trt.float32)
        beta = self.constant(bias.reshape(1, channels, 1, 1), trt.float32)
        return self.cast(self.add(self.mul(normalized, gamma), beta), target)

    def upsample_nearest_2x(self, tensor: trt.ITensor) -> trt.ITensor:
        layer = self.network.add_resize(tensor)
        layer.resize_mode = trt.InterpolationMode.NEAREST
        layer.coordinate_transformation = trt.ResizeCoordinateTransformation.ASYMMETRIC
        layer.nearest_rounding = trt.ResizeRoundMode.FLOOR
        layer.scales = [1.0, 1.0, 2.0, 2.0]
        return layer.get_output(0)

    def explicit_attention(
        self,
        q: trt.ITensor,
        k: trt.ITensor,
        v: trt.ITensor,
        *,
        scale: float | None = None,
        out_dtype: trt.DataType | None = None,
    ) -> trt.ITensor:
        """Compute pre-scaled ``softmax(Q @ K^T / sqrt(d)) @ V`` entirely in FP32."""
        target = q.dtype if out_dtype is None else out_dtype
        q32 = self.cast(q, trt.float32)
        k32 = self.cast(k, trt.float32)
        v32 = self.cast(v, trt.float32)
        factor = float(q.shape[-1]) ** -0.5 if scale is None else float(scale)
        if factor <= 0.0:
            raise ValueError(f"attention scale must be positive, got {factor}")
        if factor != 1.0:
            half_scale = factor**0.5
            q32 = self.mul(q32, self.scalar(half_scale, q32))
            k32 = self.mul(k32, self.scalar(half_scale, k32))
        # Compute exact row-relative logits without shared-offset cancellation or orthogonal
        # channel underflow via the non-positive identity:
        #   q . k_j - C(q) = sum_d [ q^+_d * (k_{j,d} - max_m k_{m,d}) + q^-_d * (min_m k_{m,d} - k_{j,d}) ]
        # where C(q) depends only on the query row (so softmax is invariant) and every summand is <= 0.
        # Halving k first ensures k_half - max(k_half) and min(k_half) - k_half lie in [-FLT_MAX, 0].
        zero_q = self.scalar(0.0, q32)
        q_pos = self.maximum(q32, zero_q)
        q_neg = self.maximum(self.sub(zero_q, q32), zero_q)

        k_half = self.mul(k32, self.scalar(0.5, k32))
        k_max = self.reduce_max(k_half, -2)
        k_min = self.reduce_min(k_half, -2)
        k_pos_gap = self.sub(k_half, k_max)  # <= 0
        k_neg_gap = self.sub(k_min, k_half)  # <= 0

        q_pair = self.concat([q_pos, q_neg], axis=-1)
        k_pair = self.concat([k_pos_gap, k_neg_gap], axis=-1)

        # Equilibrate Q and K per paired channel d so non-contributing large axes cannot inflate caps.
        eq_floor = self.scalar(100.0, q_pair)
        q_root = self.maximum(self.unary(self.amax(q_pair, -2), trt.UnaryOperation.SQRT), eq_floor)
        k_root = self.maximum(self.unary(self.amax(k_pair, -2), trt.UnaryOperation.SQRT), eq_floor)
        ch_scale = self.div(q_root, k_root)
        q_eq = self.div(q_pair, ch_scale)
        k_eq = self.mul(k_pair, ch_scale)

        q_cap = self.maximum(
            self.div(self.amax(q_eq, -1), self.scalar(1.0e17, q_eq)), self.scalar(1.0, q_eq)
        )
        k_cap = self.maximum(
            self.div(self.amax(self.amax(k_eq, -1), -2), self.scalar(1.0e17, k_eq)),
            self.scalar(1.0, k_eq),
        )
        scores_half = self.network.add_matrix_multiply(
            self.div(q_eq, q_cap),
            trt.MatrixOperation.NONE,
            self.div(k_eq, k_cap),
            trt.MatrixOperation.TRANSPOSE,
        ).get_output(0)
        neg_floor = self.scalar(-128.0, scores_half)
        centered = self.maximum(self.sub(scores_half, self.reduce_max(scores_half, -1)), neg_floor)
        doubled = self.maximum(self.mul(centered, self.scalar(2.0, centered)), neg_floor)
        step1 = self.maximum(self.mul(doubled, q_cap), neg_floor)
        logits = self.maximum(self.mul(step1, k_cap), neg_floor)
        softmax = self.network.add_softmax(logits)
        softmax.axes = 1 << (len(q.shape) - 1)
        probs = softmax.get_output(0)
        context = self.network.add_matrix_multiply(
            probs, trt.MatrixOperation.NONE, v32, trt.MatrixOperation.NONE
        ).get_output(0)
        return self.cast(context, target)

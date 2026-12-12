# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly typed TensorRT graph helpers owned by the CogVideoX family.

Every tensor carries an explicit type. ``Graph.dtype`` is the compute precision
(``fp16``, ``bf16`` or ``fp32``). Normalization statistics, affine scales, SiLU,
GELU-tanh, T5 attention, GEGLU down-projections and SpatialNorm modulation stay
in FP32 so FP16/BF16 graphs cannot overflow on large activations or reductions.
"""

from __future__ import annotations

import ml_dtypes
import numpy as np
import tensorrt as trt

COMPUTE_TYPES = {
    "fp16": trt.float16,
    "bf16": trt.bfloat16,
    "fp32": trt.float32,
}


class Graph:
    """One strongly typed TensorRT network plus the host buffers its constants borrow."""

    def __init__(self, network: trt.INetworkDefinition, precision: str) -> None:
        if precision not in COMPUTE_TYPES:
            raise ValueError(f"unsupported compute precision {precision!r}")
        self.network = network
        self.precision = precision
        self.dtype = COMPUTE_TYPES[precision]
        # TensorRT borrows constant buffers until engine serialization finishes.
        self._owners: list[np.ndarray] = []

    def constant(self, values, dtype: trt.DataType | None = None) -> trt.ITensor:
        target = self.dtype if dtype is None else dtype
        array = np.asarray(values)
        if target == trt.float16:
            f32 = array.astype(np.float32, copy=False)
            if not np.isfinite(f32).all():
                raise ValueError("non-finite weight cannot be serialized into an FP16 constant")
            f16_max = float(np.finfo(np.float16).max)
            if f32.size and float(np.max(np.abs(f32))) > f16_max:
                raise ValueError("weight magnitude exceeds FP16 finite range")
            host = np.ascontiguousarray(f32.astype(np.float16))
            weights = trt.Weights(host)
        elif target == trt.bfloat16:
            f32 = array.astype(np.float32, copy=False)
            if not np.isfinite(f32).all():
                raise ValueError("non-finite weight cannot be serialized into a BF16 constant")
            host = np.ascontiguousarray(f32.astype(ml_dtypes.bfloat16))
            if not np.isfinite(host.astype(np.float32)).all():
                raise ValueError("weight overflows BF16 range during conversion")
            weights = trt.Weights(trt.bfloat16, host.ctypes.data, host.size)
        elif target == trt.float32:
            f32 = array.astype(np.float32, copy=False)
            if not np.isfinite(f32).all():
                raise ValueError("non-finite weight cannot be serialized into an FP32 constant")
            host = np.ascontiguousarray(f32)
            weights = trt.Weights(host)
        elif target == trt.int32:
            host = np.ascontiguousarray(array.astype(np.int32, copy=False))
            weights = trt.Weights(host)
        else:
            raise ValueError(f"unsupported constant type {target}")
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
        self,
        tensor: trt.ITensor,
        start: tuple[int, ...],
        shape: tuple[int, ...],
    ) -> trt.ITensor:
        stride = (1,) * len(start)
        return self.network.add_slice(tensor, tuple(start), tuple(shape), stride).get_output(0)

    def concat(self, tensors: list[trt.ITensor], axis: int) -> trt.ITensor:
        layer = self.network.add_concatenation(list(tensors))
        layer.axis = axis
        return layer.get_output(0)

    def _binary(
        self,
        left: trt.ITensor,
        right: trt.ITensor,
        operation: trt.ElementWiseOperation,
    ) -> trt.ITensor:
        if left.dtype != right.dtype:
            raise TypeError(f"element-wise operands differ in type: {left.dtype} vs {right.dtype}")
        return self.network.add_elementwise(left, right, operation).get_output(0)

    def add(self, left: trt.ITensor, right: trt.ITensor) -> trt.ITensor:
        return self._binary(left, right, trt.ElementWiseOperation.SUM)

    def sub(self, left: trt.ITensor, right: trt.ITensor) -> trt.ITensor:
        return self._binary(left, right, trt.ElementWiseOperation.SUB)

    def mul(self, left: trt.ITensor, right: trt.ITensor) -> trt.ITensor:
        return self._binary(left, right, trt.ElementWiseOperation.PROD)

    def div(self, left: trt.ITensor, right: trt.ITensor) -> trt.ITensor:
        return self._binary(left, right, trt.ElementWiseOperation.DIV)

    def unary(self, tensor: trt.ITensor, operation: trt.UnaryOperation) -> trt.ITensor:
        return self.network.add_unary(tensor, operation).get_output(0)

    def activation(self, tensor: trt.ITensor, kind: trt.ActivationType) -> trt.ITensor:
        return self.network.add_activation(tensor, kind).get_output(0)

    def mean(self, tensor: trt.ITensor, axis: int) -> trt.ITensor:
        axis = axis % len(tensor.shape)
        return self.network.add_reduce(tensor, trt.ReduceOperation.AVG, 1 << axis, True).get_output(0)

    def linear(
        self,
        tensor: trt.ITensor,
        weight: np.ndarray,
        bias: np.ndarray | None = None,
        *,
        dtype: trt.DataType | None = None,
    ) -> trt.ITensor:
        """``tensor @ weight.T + bias`` with ``[out, in]`` weight."""
        target = tensor.dtype if dtype is None else dtype
        tensor = self.cast(tensor, target)
        rank = len(tensor.shape)
        out_features, in_features = weight.shape
        if tensor.shape[-1] != in_features:
            raise ValueError(f"linear input width {tensor.shape[-1]} != weight {in_features}")
        matrix = self.constant(weight.reshape((1,) * (rank - 2) + weight.shape), target)
        product = self.network.add_matrix_multiply(
            tensor, trt.MatrixOperation.NONE, matrix, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        if bias is None:
            return product
        bias_tensor = self.constant(bias.reshape((1,) * (rank - 1) + (out_features,)), target)
        return self.add(product, bias_tensor)

    def silu(self, tensor: trt.ITensor) -> trt.ITensor:
        """``x * sigmoid(x)`` in FP32, rounded once to the input type."""
        x = self.cast(tensor, trt.float32)
        return self.cast(self.mul(x, self.activation(x, trt.ActivationType.SIGMOID)), tensor.dtype)

    def gelu_tanh(self, tensor: trt.ITensor, *, output_dtype: trt.DataType | None = None) -> trt.ITensor:
        """Tanh-approximated GELU evaluated in FP32 to prevent cubic FP16 overflow."""
        target = tensor.dtype if output_dtype is None else output_dtype
        x = self.cast(tensor, trt.float32)
        return self.cast(self.activation(x, trt.ActivationType.GELU_TANH), target)

    def layer_norm(
        self,
        tensor: trt.ITensor,
        weight: np.ndarray | None,
        bias: np.ndarray | None,
        eps: float,
        *,
        output_dtype: trt.DataType | None = None,
    ) -> trt.ITensor:
        """LayerNorm over the last axis with FP32 statistics and affine transform."""
        target = tensor.dtype if output_dtype is None else output_dtype
        x = self.cast(tensor, trt.float32)
        centered = self.sub(x, self.mean(x, -1))
        variance = self.mean(self.mul(centered, centered), -1)
        root = self.unary(self.add(variance, self.scalar(eps, variance)), trt.UnaryOperation.SQRT)
        normalized = self.div(centered, root)
        rank = len(tensor.shape)
        if weight is not None:
            gamma = self.constant(weight.reshape((1,) * (rank - 1) + (weight.shape[0],)), trt.float32)
            normalized = self.mul(normalized, gamma)
        if bias is not None:
            beta = self.constant(bias.reshape((1,) * (rank - 1) + (bias.shape[0],)), trt.float32)
            normalized = self.add(normalized, beta)
        return self.cast(normalized, target)

    def rms_norm(
        self,
        tensor: trt.ITensor,
        weight: np.ndarray | None,
        eps: float,
    ) -> trt.ITensor:
        """T5LayerNorm: FP32 variance and rsqrt, then cast to ``tensor.dtype`` before weight."""
        x = self.cast(tensor, trt.float32)
        variance = self.mean(self.mul(x, x), -1)
        root = self.unary(self.add(variance, self.scalar(eps, variance)), trt.UnaryOperation.SQRT)
        normalized = self.cast(self.div(x, root), tensor.dtype)
        if weight is None:
            return normalized
        rank = len(tensor.shape)
        scale = self.constant(weight.reshape((1,) * (rank - 1) + (weight.shape[0],)), tensor.dtype)
        return self.mul(normalized, scale)

    def group_norm_3d(
        self,
        tensor: trt.ITensor,
        groups: int,
        weight: np.ndarray,
        bias: np.ndarray,
        eps: float,
        *,
        output_dtype: trt.DataType | None = None,
    ) -> trt.ITensor:
        """3D GroupNorm over ``[N, C, T, H, W]`` in FP32 (statistics + affine)."""
        target = tensor.dtype if output_dtype is None else output_dtype
        n, channels, frames, height, width = tensor.shape
        x = self.cast(tensor, trt.float32)
        grouped = self.reshape(x, (n, groups, (channels // groups) * frames * height * width))
        centered = self.sub(grouped, self.mean(grouped, -1))
        variance = self.mean(self.mul(centered, centered), -1)
        root = self.unary(self.add(variance, self.scalar(eps, variance)), trt.UnaryOperation.SQRT)
        normalized = self.reshape(self.div(centered, root), (n, channels, frames, height, width))
        gamma = self.constant(weight.reshape(1, channels, 1, 1, 1), trt.float32)
        beta = self.constant(bias.reshape(1, channels, 1, 1, 1), trt.float32)
        return self.cast(self.add(self.mul(normalized, gamma), beta), target)

    def conv2d(
        self,
        tensor: trt.ITensor,
        weight: np.ndarray,
        bias: np.ndarray | None,
        *,
        stride: int = 1,
        padding: int = 0,
    ) -> trt.ITensor:
        out_channels, _, kernel_h, kernel_w = weight.shape
        kernel = self.constant(weight, tensor.dtype)
        layer = self.network.add_convolution_nd(
            tensor, out_channels, (kernel_h, kernel_w), trt.Weights(), trt.Weights()
        )
        layer.set_input(1, kernel)
        layer.stride_nd = (stride, stride)
        layer.padding_nd = (padding, padding)
        output = layer.get_output(0)
        if bias is None:
            return output
        return self.add(output, self.constant(bias.reshape(1, out_channels, 1, 1), tensor.dtype))

    def conv3d(
        self,
        tensor: trt.ITensor,
        weight: np.ndarray,
        bias: np.ndarray | None,
        *,
        padding: tuple[int, int, int] = (0, 0, 0),
    ) -> trt.ITensor:
        out_channels, _, kt, kh, kw = weight.shape
        kernel = self.constant(weight, tensor.dtype)
        layer = self.network.add_convolution_nd(
            tensor, out_channels, (kt, kh, kw), trt.Weights(), trt.Weights()
        )
        layer.set_input(1, kernel)
        layer.padding_nd = padding
        output = layer.get_output(0)
        if bias is None:
            return output
        return self.add(
            output, self.constant(bias.reshape(1, out_channels, 1, 1, 1), tensor.dtype)
        )

    def resize_nearest_nd(self, tensor: trt.ITensor, output_shape: tuple[int, ...]) -> trt.ITensor:
        layer = self.network.add_resize(tensor)
        layer.resize_mode = trt.InterpolationMode.NEAREST
        layer.coordinate_transformation = trt.ResizeCoordinateTransformation.ASYMMETRIC
        layer.nearest_rounding = trt.ResizeRoundMode.FLOOR
        layer.shape = tuple(output_shape)
        return layer.get_output(0)

    def attention(
        self,
        query: trt.ITensor,
        key: trt.ITensor,
        value: trt.ITensor,
        mask: trt.ITensor | None = None,
    ) -> trt.ITensor:
        """Fused softmax attention on ``[B, H, S, D]`` tensors (scaling pre-applied if needed).

        Disables decomposition for FP16 and BF16 so TensorRT cannot silently fall back to
        low-precision accumulating matmul and low-precision softmax kernels.
        """
        layer = self.network.add_attention(
            query, key, value, trt.AttentionNormalizationOp.SOFTMAX, False
        )
        layer.decomposable = query.dtype == trt.float32
        if mask is not None:
            layer.mask = self.cast(mask, query.dtype)
        return layer.get_output(0)

    def fp32_attention(
        self,
        query: trt.ITensor,
        key: trt.ITensor,
        value: trt.ITensor,
        bias: trt.ITensor | None = None,
    ) -> trt.ITensor:
        """Explicit FP32 ``matmul -> (+bias) -> softmax -> matmul`` for unscaled T5 attention."""
        q = self.cast(query, trt.float32)
        k = self.cast(key, trt.float32)
        v = self.cast(value, trt.float32)
        scores = self.network.add_matrix_multiply(
            q, trt.MatrixOperation.NONE, k, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        if bias is not None:
            scores = self.add(scores, self.cast(bias, trt.float32))
        sm = self.network.add_softmax(scores)
        sm.axes = 1 << (len(scores.shape) - 1)
        weights = sm.get_output(0)
        context = self.network.add_matrix_multiply(
            weights, trt.MatrixOperation.NONE, v, trt.MatrixOperation.NONE
        ).get_output(0)
        return self.cast(context, query.dtype)

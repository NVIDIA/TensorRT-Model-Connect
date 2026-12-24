# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly typed network operations for the Latte pipeline."""

from __future__ import annotations

import numpy as np
import tensorrt as trt


class Graph:
    """One strongly typed TensorRT network plus the host buffers its constants borrow."""

    def __init__(self, network: trt.INetworkDefinition) -> None:
        self.network = network
        self._owners: list[np.ndarray] = []

    def constant(self, values, dtype: trt.DataType = trt.float32) -> trt.ITensor:
        """A network constant of ``dtype``: FP32, FP16, BF16 (an FP32 constant cast) or INT32."""
        if dtype == trt.int32:
            array = np.ascontiguousarray(values, dtype=np.int32)
        else:
            array = np.ascontiguousarray(values, dtype=np.float32)
            if not np.isfinite(array).all():
                raise ValueError("non-finite floating-point network constant")
            if dtype == trt.float16:
                if np.abs(array).max(initial=0.0) > np.finfo(np.float16).max:
                    raise ValueError("network constant overflows FP16")
                array = array.astype(np.float16)
            elif dtype not in (trt.float32, trt.bfloat16):
                raise TypeError(f"unsupported network constant type {dtype}")
        self._owners.append(array)
        tensor = self.network.add_constant(array.shape, trt.Weights(array)).get_output(0)
        return self.cast(tensor, trt.bfloat16) if dtype == trt.bfloat16 else tensor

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
        return self.network.add_reduce(tensor, trt.ReduceOperation.AVG, 1 << axis, True).get_output(
            0
        )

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

    def gelu_tanh(
        self, tensor: trt.ITensor, *, output_dtype: trt.DataType | None = None
    ) -> trt.ITensor:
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
            gamma = self.constant(
                weight.reshape((1,) * (rank - 1) + (weight.shape[0],)), trt.float32
            )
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

    def fused_attention(
        self,
        query: trt.ITensor,
        key: trt.ITensor,
        value: trt.ITensor,
        bias: trt.ITensor | None = None,
    ) -> trt.ITensor:
        """TensorRT attention (softmax over ``query @ key.T``) in the query type.

        ``query`` is already scaled. Key and value with batch one are broadcast to the
        query batch, as the fused attention needs equal batches.
        """
        if key.shape[0] != query.shape[0]:
            shape = (query.shape[0], *key.shape[1:])
            stride = (0,) + (1,) * (len(shape) - 1)
            start = (0,) * len(shape)
            key = self.network.add_slice(key, start, shape, stride).get_output(0)
            value = self.network.add_slice(value, start, shape, stride).get_output(0)
        layer = self.network.add_attention(
            query, key, value, trt.AttentionNormalizationOp.SOFTMAX, False
        )
        layer.decomposable = True
        if bias is not None:
            layer.mask = self.cast(bias, query.dtype)
        return layer.get_output(0)

    def resize_nearest_nd(self, tensor: trt.ITensor, output_shape: tuple[int, ...]) -> trt.ITensor:
        layer = self.network.add_resize(tensor)
        layer.resize_mode = trt.InterpolationMode.NEAREST
        layer.coordinate_transformation = trt.ResizeCoordinateTransformation.ASYMMETRIC
        layer.nearest_rounding = trt.ResizeRoundMode.FLOOR
        layer.shape = tuple(output_shape)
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

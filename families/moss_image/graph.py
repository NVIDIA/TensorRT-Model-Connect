# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly typed TensorRT graph helpers owned by the MOSS-Image family.

Every tensor carries an explicit type. ``Graph.dtype`` is the compute type of
the component (FP32 or BF16); normalization statistics, softmax scores, SiTU
activations, rotary arithmetic and recurrent DeltaNet states run in FP32 and
round back only at explicit boundaries matching the reference pipeline.
"""

from __future__ import annotations

import ml_dtypes
import numpy as np
import tensorrt as trt

COMPUTE_TYPES = {"fp32": trt.float32, "bf16": trt.bfloat16}


class Graph:
    """One strongly typed network plus host owners for its constant weights."""

    def __init__(
        self, network: trt.INetworkDefinition, precision: str, quantized: dict | None = None
    ) -> None:
        if precision not in COMPUTE_TYPES:
            raise ValueError(f"unsupported compute precision {precision!r}")
        self.network = network
        self.precision = precision
        self.dtype = COMPUTE_TYPES[precision]
        # ``{projection: (format, activation scale)}`` from ``quantization.quantized_projections``.
        self.quantized = quantized or {}
        # TensorRT reads constant buffers during the build; keep owners alive.
        self._owners: list[np.ndarray] = []

    def constant(self, values, dtype: trt.DataType | None = None) -> trt.ITensor:
        target = self.dtype if dtype is None else dtype
        array = np.asarray(values)
        if target == trt.bfloat16:
            host = np.ascontiguousarray(array.astype(ml_dtypes.bfloat16, copy=False))
            weights = trt.Weights(trt.bfloat16, host.ctypes.data, host.size)
        elif target == trt.float32:
            host = np.ascontiguousarray(array.astype(np.float32, copy=False))
            weights = trt.Weights(host)
        elif target == trt.int32:
            host = np.ascontiguousarray(array.astype(np.int32, copy=False))
            weights = trt.Weights(host)
        elif target == trt.int64:
            host = np.ascontiguousarray(array.astype(np.int64, copy=False))
            weights = trt.Weights(host)
        else:
            raise ValueError(f"unsupported constant type {target}")
        self._owners.append(host)
        return self.network.add_constant(tuple(array.shape), weights).get_output(0)

    def scalar(self, value: float, like: trt.ITensor) -> trt.ITensor:
        """A rank-matched scalar constant in the type of ``like``."""
        rank = len(like.shape)
        return self.constant(np.full((1,) * rank, value, dtype=np.float32), like.dtype)

    def cast(self, tensor: trt.ITensor, dtype: trt.DataType) -> trt.ITensor:
        if tensor.dtype == dtype:
            return tensor
        return self.network.add_cast(tensor, dtype).get_output(0)

    def reshape(self, tensor: trt.ITensor, shape) -> trt.ITensor:
        layer = self.network.add_shuffle(tensor)
        layer.reshape_dims = tuple(shape)
        return layer.get_output(0)

    def transpose(self, tensor: trt.ITensor, order) -> trt.ITensor:
        layer = self.network.add_shuffle(tensor)
        layer.first_transpose = trt.Permutation(list(order))
        return layer.get_output(0)

    def dim_size(self, tensor: trt.ITensor, axis: int) -> trt.ITensor:
        """Length of ``axis`` as an int64 ``[1]`` shape tensor."""
        axis = axis % len(tensor.shape)
        shape = self.network.add_shape(tensor).get_output(0)
        return self.network.add_slice(shape, (axis,), (1,), (1,)).get_output(0)

    def shape_concat(self, parts) -> trt.ITensor:
        tensors = [
            part
            if isinstance(part, trt.ITensor)
            else self.constant(np.asarray([part], np.int64), trt.int64)
            for part in parts
        ]
        layer = self.network.add_concatenation(tensors)
        layer.axis = 0
        return layer.get_output(0)

    def slice(self, tensor: trt.ITensor, start, shape) -> trt.ITensor:
        stride = (1,) * len(start)
        return self.network.add_slice(tensor, tuple(start), tuple(shape), stride).get_output(0)

    def dynamic_slice(self, tensor: trt.ITensor, start, size) -> trt.ITensor:
        """Slice with static integers or ``[1]`` int64 shape tensors."""
        rank = len(start)
        layer = self.network.add_slice(tensor, (0,) * rank, (1,) * rank, (1,) * rank)
        if any(isinstance(item, trt.ITensor) for item in start):
            layer.set_input(1, self.shape_concat(start))
        else:
            layer.start = tuple(start)
        if any(isinstance(item, trt.ITensor) for item in size):
            layer.set_input(2, self.shape_concat(size))
        else:
            layer.shape = tuple(size)
        return layer.get_output(0)

    def dynamic_reshape(self, tensor: trt.ITensor, dims) -> trt.ITensor:
        """Reshape using static integers or ``[1]`` int64 shape tensors."""
        layer = self.network.add_shuffle(tensor)
        layer.set_input(1, self.shape_concat(dims))
        return layer.get_output(0)

    def concat(self, tensors, axis: int) -> trt.ITensor:
        layer = self.network.add_concatenation(list(tensors))
        layer.axis = axis % len(tensors[0].shape)
        return layer.get_output(0)

    def add(self, left: trt.ITensor, right: trt.ITensor) -> trt.ITensor:
        return self._binary(left, right, trt.ElementWiseOperation.SUM)

    def sub(self, left: trt.ITensor, right: trt.ITensor) -> trt.ITensor:
        return self._binary(left, right, trt.ElementWiseOperation.SUB)

    def mul(self, left: trt.ITensor, right: trt.ITensor) -> trt.ITensor:
        return self._binary(left, right, trt.ElementWiseOperation.PROD)

    def div(self, left: trt.ITensor, right: trt.ITensor) -> trt.ITensor:
        return self._binary(left, right, trt.ElementWiseOperation.DIV)

    def maximum(self, left: trt.ITensor, right: trt.ITensor) -> trt.ITensor:
        return self._binary(left, right, trt.ElementWiseOperation.MAX)

    def minimum(self, left: trt.ITensor, right: trt.ITensor) -> trt.ITensor:
        return self._binary(left, right, trt.ElementWiseOperation.MIN)

    def _binary(self, left, right, operation) -> trt.ITensor:
        if left.dtype != right.dtype:
            raise TypeError(f"element-wise operands differ in type: {left.dtype} vs {right.dtype}")
        return self.network.add_elementwise(left, right, operation).get_output(0)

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
        """``tensor @ weight.T + bias`` with a ``[out, in]`` weight."""
        target = tensor.dtype if dtype is None else dtype
        rank = len(tensor.shape)
        out_features, in_features = weight.shape
        if tensor.shape[-1] != in_features:
            raise ValueError(f"linear input width {tensor.shape[-1]} != weight {in_features}")
        if bias is None:
            tensor = self.cast(tensor, target)
            matrix = self.constant(weight.reshape((1,) * (rank - 2) + weight.shape), target)
            return self.network.add_matrix_multiply(
                tensor, trt.MatrixOperation.NONE, matrix, trt.MatrixOperation.TRANSPOSE
            ).get_output(0)
        compute = trt.float32 if target == trt.bfloat16 else target
        tensor = self.cast(tensor, compute)
        matrix = self.constant(weight.reshape((1,) * (rank - 2) + weight.shape), compute)
        product = self.network.add_matrix_multiply(
            tensor, trt.MatrixOperation.NONE, matrix, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        summed = self.add(
            product, self.constant(bias.reshape((1,) * (rank - 1) + (out_features,)), compute)
        )
        return self.cast(summed, target)

    def silu(self, tensor: trt.ITensor) -> trt.ITensor:
        """``x * sigmoid(x)`` in FP32, rounded once to ``tensor.dtype``."""
        x = self.cast(tensor, trt.float32)
        return self.cast(self.mul(x, self.activation(x, trt.ActivationType.SIGMOID)), tensor.dtype)

    def situ(self, hidden: trt.ITensor, gate: trt.ITensor) -> trt.ITensor:
        """MOSS-Image SiTU activation evaluated in FP32 and cast back to input dtype.

        ``(4 * tanh(gate / 4) * sigmoid(gate)) * (25 * tanh(hidden / 25))``.
        """
        target = hidden.dtype
        h = self.cast(hidden, trt.float32)
        g = self.cast(gate, trt.float32)
        g_term = self.mul(
            self.mul(
                self.scalar(4.0, g),
                self.activation(self.mul(g, self.scalar(0.25, g)), trt.ActivationType.TANH),
            ),
            self.activation(g, trt.ActivationType.SIGMOID),
        )
        h_term = self.mul(
            self.scalar(25.0, h),
            self.activation(self.mul(h, self.scalar(0.04, h)), trt.ActivationType.TANH),
        )
        return self.cast(self.mul(g_term, h_term), target)

    def softplus_fp32(self, tensor: trt.ITensor) -> trt.ITensor:
        """Overflow- and underflow-safe ``log(1 + exp(x))`` in FP32."""
        x = self.cast(tensor, trt.float32)
        zero = self.scalar(0.0, x)
        one = self.scalar(1.0, x)
        half = self.scalar(0.5, x)
        cutoff = self.scalar(10.0, x)
        abs_x = self.unary(x, trt.UnaryOperation.ABS)
        exp_neg = self.unary(self.unary(abs_x, trt.UnaryOperation.NEG), trt.UnaryOperation.EXP)
        log1p_mid = self.unary(self.add(one, exp_neg), trt.UnaryOperation.LOG)
        # For |x| > 10, 1 + exp(-|x|) loses precision in FP32; use exp(-|x|) * (1 - 0.5*exp(-|x|)).
        log1p_tail = self.mul(exp_neg, self.sub(one, self.mul(half, exp_neg)))
        use_tail = self.network.add_elementwise(
            abs_x, cutoff, trt.ElementWiseOperation.GREATER
        ).get_output(0)
        tail = self.network.add_select(use_tail, log1p_tail, log1p_mid).get_output(0)
        return self.add(self.maximum(x, zero), tail)

    def _scaled_for_norm(self, x: trt.ITensor, eps: float):
        # Scale before squaring so finite wide inputs cannot overflow FP32 reductions.
        magnitude = self.unary(x, trt.UnaryOperation.ABS)
        axis = 1 << (len(x.shape) - 1)
        peak = self.network.add_reduce(magnitude, trt.ReduceOperation.MAX, axis, True).get_output(0)
        floor = self.scalar(eps**0.5, peak)
        scale = self.maximum(peak, floor)
        return self.div(x, scale), self.div(floor, scale)

    def rms_norm(
        self,
        tensor: trt.ITensor,
        weight: np.ndarray | None,
        eps: float,
        *,
        scale_in_float32: bool = False,
    ) -> trt.ITensor:
        """``x * rsqrt(mean(x^2) + eps) * weight`` with scaled FP32 statistics.

        ``scale_in_float32=True`` applies ``weight`` in FP32 before rounding once
        (matches ``Qwen3_5RMSNorm`` and ``Qwen3_5RMSNormGated``).
        ``scale_in_float32=False`` rounds the normalized tensor to ``tensor.dtype``
        before multiplying by ``weight`` (matches MOSS-Image DiT ``_RMSNorm``).
        """
        x = self.cast(tensor, trt.float32)
        scaled, floor_scaled = self._scaled_for_norm(x, eps)
        variance = self.mean(self.mul(scaled, scaled), -1)
        root = self.unary(
            self.add(variance, self.mul(floor_scaled, floor_scaled)), trt.UnaryOperation.SQRT
        )
        normalized = self.div(scaled, root)
        if weight is None:
            return self.cast(normalized, tensor.dtype)
        rank = len(tensor.shape)
        shape = (1,) * (rank - 1) + (weight.shape[0],)
        if scale_in_float32:
            return self.cast(
                self.mul(normalized, self.constant(weight.reshape(shape), trt.float32)),
                tensor.dtype,
            )
        return self.mul(
            self.cast(normalized, tensor.dtype), self.constant(weight.reshape(shape), tensor.dtype)
        )

    def l2_norm_fp32(self, tensor: trt.ITensor, eps: float = 1e-6) -> trt.ITensor:
        """Scaled L2 normalization over the last axis in FP32."""
        x = self.cast(tensor, trt.float32)
        scaled, floor = self._scaled_for_norm(x, eps)
        axis = 1 << (len(x.shape) - 1)
        sum_sq = self.network.add_reduce(
            self.mul(scaled, scaled), trt.ReduceOperation.SUM, axis, True
        ).get_output(0)
        denom = self.unary(self.add(sum_sq, self.mul(floor, floor)), trt.UnaryOperation.SQRT)
        return self.div(scaled, denom)

    def group_norm(
        self,
        tensor: trt.ITensor,
        groups: int,
        weight: np.ndarray,
        bias: np.ndarray,
        eps: float,
    ) -> trt.ITensor:
        """GroupNorm of an ``[N, C, H, W]`` tensor in FP32, affine included."""
        n, channels, height, width = tensor.shape
        x = self.cast(tensor, trt.float32)
        grouped = self.reshape(x, (n, groups, (channels // groups) * height * width))
        scaled, floor = self._scaled_for_norm(grouped, eps)
        centered = self.sub(scaled, self.mean(scaled, -1))
        variance = self.mean(self.mul(centered, centered), -1)
        root = self.unary(self.add(variance, self.mul(floor, floor)), trt.UnaryOperation.SQRT)
        normalized = self.reshape(self.div(centered, root), (n, channels, height, width))
        gamma = self.constant(weight.reshape(1, channels, 1, 1), trt.float32)
        beta = self.constant(bias.reshape(1, channels, 1, 1), trt.float32)
        return self.cast(self.add(self.mul(normalized, gamma), beta), tensor.dtype)

    def conv2d(
        self,
        tensor: trt.ITensor,
        weight: np.ndarray,
        bias: np.ndarray | None,
        padding: int,
        stride: int = 1,
    ) -> trt.ITensor:
        out_channels, _, kernel_h, kernel_w = weight.shape
        kernel = self.constant(weight, tensor.dtype)
        layer = self.network.add_convolution_nd(
            tensor, out_channels, (kernel_h, kernel_w), trt.Weights(), trt.Weights()
        )
        layer.set_input(1, kernel)
        layer.padding_nd = (padding, padding)
        layer.stride_nd = (stride, stride)
        output = layer.get_output(0)
        if bias is None:
            return output
        return self.add(output, self.constant(bias.reshape(1, out_channels, 1, 1), tensor.dtype))

    def upsample_nearest_2x(self, tensor: trt.ITensor) -> trt.ITensor:
        layer = self.network.add_resize(tensor)
        layer.resize_mode = trt.InterpolationMode.NEAREST
        layer.coordinate_transformation = trt.ResizeCoordinateTransformation.ASYMMETRIC
        layer.nearest_rounding = trt.ResizeRoundMode.FLOOR
        layer.scales = [1.0, 1.0, 2.0, 2.0]
        return layer.get_output(0)

    def attention(
        self, q: trt.ITensor, k: trt.ITensor, v: trt.ITensor, bias: trt.ITensor | None = None
    ) -> trt.ITensor:
        """Scaled dot-product attention with FP32 score and softmax accumulation."""
        q, k, v = self.cast(q, trt.float32), self.cast(k, trt.float32), self.cast(v, trt.float32)
        q = self.mul(q, self.scalar(q.shape[-1] ** -0.5, q))
        scores = self.network.add_matrix_multiply(
            q, trt.MatrixOperation.NONE, k, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        if bias is not None:
            scores = self.add(scores, self.cast(bias, trt.float32))
        softmax = self.network.add_softmax(scores)
        softmax.axes = 1 << (len(scores.shape) - 1)
        return self.network.add_matrix_multiply(
            softmax.get_output(0), trt.MatrixOperation.NONE, v, trt.MatrixOperation.NONE
        ).get_output(0)

    def output(self, tensor: trt.ITensor, name: str, *, dtype: trt.DataType = trt.float32) -> None:
        output = self.cast(tensor, dtype)
        output.name = name
        self.network.mark_output(output)

    def project(
        self, tensor: trt.ITensor, weights, name: str, width: int, bias: bool = False
    ) -> trt.ITensor:
        matrix = weights.get(name + ".weight", (width, tensor.shape[-1]))
        spec = self.quantized.get(name)
        if spec is not None:
            if bias:
                raise ValueError(f"quantized projection {name} must not have a bias")
            from .quantization import quantized_linear

            return quantized_linear(self, tensor, matrix, *spec)
        offset = weights.get(name + ".bias", (width,)) if bias else None
        return self.linear(tensor, matrix, offset)

    def norm(
        self,
        tensor: trt.ITensor,
        weights,
        name: str,
        eps: float,
        *,
        offset: bool = False,
        scale_in_float32: bool | None = None,
    ) -> trt.ITensor:
        shape = (tensor.shape[-1],)
        gamma = weights.get(name + ".weight", shape)
        if offset:
            gamma = np.asarray(gamma, dtype=np.float32) + np.float32(1.0)
        use_fp32_scale = offset if scale_in_float32 is None else scale_in_float32
        return self.rms_norm(tensor, gamma, eps, scale_in_float32=use_fp32_scale)

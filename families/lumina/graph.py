# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly typed TensorRT graph helpers owned by the Lumina-Next family.

Every tensor carries an explicit type. ``Graph.dtype`` is the compute type of
the component (FP32 or BF16); normalization statistics, softmax inputs and the
rotary embedding are evaluated in FP32 and cast back, as the reference
implementation does for BF16 tensors.
"""

from __future__ import annotations

import ml_dtypes
import numpy as np
import tensorrt as trt

COMPUTE_TYPES = {"fp32": trt.float32, "bf16": trt.bfloat16}


class Graph:
    """One strongly typed network plus the host arrays its constants borrow."""

    def __init__(self, network: trt.INetworkDefinition, precision: str, quant=None) -> None:
        if precision not in COMPUTE_TYPES:
            raise ValueError(f"unsupported compute precision {precision!r}")
        self.network = network
        self.precision = precision
        self.dtype = COMPUTE_TYPES[precision]
        # ``quantization.QuantContext`` of an FP8 denoiser build, else None.
        self.quant = quant
        # TensorRT reads constant buffers during the build; they must stay alive.
        self._owners: list[np.ndarray] = []

    # ----------------------------------------------------------------- tensors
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

    def slice(self, tensor: trt.ITensor, start, shape) -> trt.ITensor:
        stride = (1,) * len(start)
        return self.network.add_slice(tensor, tuple(start), tuple(shape), stride).get_output(0)

    def concat(self, tensors, axis: int) -> trt.ITensor:
        layer = self.network.add_concatenation(list(tensors))
        layer.axis = axis
        return layer.get_output(0)

    def add(self, left: trt.ITensor, right: trt.ITensor) -> trt.ITensor:
        return self._binary(left, right, trt.ElementWiseOperation.SUM)

    def sub(self, left: trt.ITensor, right: trt.ITensor) -> trt.ITensor:
        return self._binary(left, right, trt.ElementWiseOperation.SUB)

    def mul(self, left: trt.ITensor, right: trt.ITensor) -> trt.ITensor:
        return self._binary(left, right, trt.ElementWiseOperation.PROD)

    def div(self, left: trt.ITensor, right: trt.ITensor) -> trt.ITensor:
        return self._binary(left, right, trt.ElementWiseOperation.DIV)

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

    # ------------------------------------------------------------------ layers
    def linear(
        self,
        tensor: trt.ITensor,
        weight: np.ndarray,
        bias: np.ndarray | None = None,
        *,
        dtype: trt.DataType | None = None,
    ) -> trt.ITensor:
        """``tensor @ weight.T + bias`` with a ``[out, in]`` weight stored as given.

        ``dtype`` selects the GEMM type; it defaults to the tensor's own type.
        """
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
        return self.add(
            product, self.constant(bias.reshape((1,) * (rank - 1) + (out_features,)), target)
        )

    def silu(self, tensor: trt.ITensor) -> trt.ITensor:
        """``x * sigmoid(x)`` in FP32, rounded once (``torch.nn.SiLU`` on CUDA)."""
        x = self.cast(tensor, trt.float32)
        return self.cast(self.mul(x, self.activation(x, trt.ActivationType.SIGMOID)), tensor.dtype)

    def gelu_erf(self, tensor: trt.ITensor) -> trt.ITensor:
        return self.activation(tensor, trt.ActivationType.GELU_ERF)

    def _scaled_for_norm(self, x, eps):
        # Scale before centering and squaring, so finite wide values cannot
        # overflow the intermediate FP32 reductions.
        magnitude = self.unary(x, trt.UnaryOperation.ABS)
        axis = 1 << (len(x.shape) - 1)
        peak = self.network.add_reduce(magnitude, trt.ReduceOperation.MAX, axis, True).get_output(0)
        floor = self.scalar(eps**0.5, peak)
        scale = self._binary(peak, floor, trt.ElementWiseOperation.MAX)
        return self.div(x, scale), self.div(floor, scale)

    def layer_norm(
        self,
        tensor: trt.ITensor,
        eps: float,
        affine: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> trt.ITensor:
        """LayerNorm over the last axis, including any affine transform, in FP32."""
        x = self.cast(tensor, trt.float32)
        scaled, floor = self._scaled_for_norm(x, eps)
        centered = self.sub(scaled, self.mean(scaled, -1))
        variance = self.mean(self.mul(centered, centered), -1)
        inverse = self.unary(self.add(variance, self.mul(floor, floor)), trt.UnaryOperation.SQRT)
        normalized = self.div(centered, inverse)
        if affine is not None:
            weight, bias = affine
            shape = (1,) * (len(tensor.shape) - 1) + (tensor.shape[-1],)
            gamma = self.constant(weight.reshape(shape), trt.float32)
            beta = self.constant(bias.reshape(shape), trt.float32)
            normalized = self.add(self.mul(normalized, gamma), beta)
        return self.cast(normalized, tensor.dtype)

    def rms_norm(
        self,
        tensor: trt.ITensor,
        weight: np.ndarray | None,
        eps: float,
        *,
        scale_in_float32: bool = False,
    ) -> trt.ITensor:
        """``x * rsqrt(mean(x^2) + eps) * weight`` with FP32 statistics.

        ``scale_in_float32=False`` is the transformers T5LayerNorm order: the
        normalized value is rounded to the input type before the weight scales
        it. ``True`` is ``torch.nn.RMSNorm`` on CUDA: the weight is applied in
        FP32 and the result is rounded once. Both are identical in FP32.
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

    def group_norm(
        self,
        tensor: trt.ITensor,
        groups: int,
        weight: np.ndarray,
        bias: np.ndarray,
        eps: float,
    ) -> trt.ITensor:
        """GroupNorm of an ``[N, C, H, W]`` tensor in FP32, affine included, rounded once (as on CUDA)."""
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

    def attention(self, q, k, v, bias=None):
        """Scale before the score product and keep the softmax in FP32."""
        q, k, v = self.cast(q, trt.float32), self.cast(k, trt.float32), self.cast(v, trt.float32)
        q = self.mul(q, self.scalar(q.shape[-1] ** -0.5, q))
        scores = self.network.add_matrix_multiply(
            q, trt.MatrixOperation.NONE, k, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        if bias is not None:
            scores = self.add(scores, bias)
        softmax = self.network.add_softmax(scores)
        softmax.axes = 1 << (len(scores.shape) - 1)
        return self.network.add_matrix_multiply(
            softmax.get_output(0), trt.MatrixOperation.NONE, v, trt.MatrixOperation.NONE
        ).get_output(0)

    def output(self, tensor, name):
        output = self.cast(tensor, trt.float32)
        output.name = name
        self.network.mark_output(output)

    def project(self, tensor, weights, name, width, bias=False):
        matrix = weights.get(name + ".weight", (width, tensor.shape[-1]))
        offset = weights.get(name + ".bias", (width,)) if bias else None
        if self.quant is not None and self.quant.quantized(name):
            return self.quant.linear(self, tensor, matrix, offset, name)
        return self.linear(tensor, matrix, offset)

    def norm(self, tensor, weights, name, eps, *, rms=False, offset=False):
        shape = (tensor.shape[-1],)
        gamma = weights.get(name + ".weight", shape)
        if rms:
            if offset:
                gamma = np.asarray(gamma, dtype=np.float32) + np.float32(1)
            # Gemma applies its offset weight in FP32. Diffusers rounds the
            # normalized DiT activation to BF16 before multiplying its weight.
            return self.rms_norm(tensor, gamma, eps, scale_in_float32=offset)
        beta = weights.get(name + ".bias", shape)
        return self.layer_norm(tensor, eps, (gamma, beta))

    def swiglu(self, gate, value):
        # Keep the activation and product wide so BF16 rounding of the inputs
        # cannot erase small residuals; callers choose the projection type.
        a, b = self.cast(gate, trt.float32), self.cast(value, trt.float32)
        return self.mul(self.silu(a), b)

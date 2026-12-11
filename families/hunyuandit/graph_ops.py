# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly typed TensorRT graph helpers owned by the HunyuanDiT family.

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

    def __init__(self, network: trt.INetworkDefinition, precision: str) -> None:
        if precision not in COMPUTE_TYPES:
            raise ValueError(f"unsupported compute precision {precision!r}")
        self.network = network
        self.precision = precision
        self.dtype = COMPUTE_TYPES[precision]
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

    def gather_index(
        self, tensor: trt.ITensor, index: int, axis: int, *, keepdims: bool = False
    ) -> trt.ITensor:
        indices = self.constant(
            np.array([index] if keepdims else index, dtype=np.int32), trt.int32
        )
        return self.network.add_gather(tensor, indices, axis % len(tensor.shape)).get_output(0)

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

    def gelu_tanh(self, tensor: trt.ITensor) -> trt.ITensor:
        return self.activation(tensor, trt.ActivationType.GELU_TANH)

    def layer_norm(
        self,
        tensor: trt.ITensor,
        eps: float,
        affine: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> trt.ITensor:
        """LayerNorm over the last axis, including any affine transform, in FP32."""
        x = self.cast(tensor, trt.float32)
        centered = self.sub(x, self.mean(x, -1))
        variance = self.mean(self.mul(centered, centered), -1)
        inverse = self.unary(
            self.add(variance, self.scalar(eps, variance)), trt.UnaryOperation.SQRT
        )
        normalized = self.div(centered, inverse)
        if affine is not None:
            weight, bias = affine
            shape = (1,) * (len(tensor.shape) - 1) + (tensor.shape[-1],)
            gamma = self.cast(self.constant(weight.reshape(shape), tensor.dtype), trt.float32)
            beta = self.cast(self.constant(bias.reshape(shape), tensor.dtype), trt.float32)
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
        variance = self.mean(self.mul(x, x), -1)
        root = self.unary(self.add(variance, self.scalar(eps, variance)), trt.UnaryOperation.SQRT)
        normalized = self.div(x, root)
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
        centered = self.sub(grouped, self.mean(grouped, -1))
        variance = self.mean(self.mul(centered, centered), -1)
        root = self.unary(self.add(variance, self.scalar(eps, variance)), trt.UnaryOperation.SQRT)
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

    def explicit_attention(
        self,
        q: trt.ITensor,
        k: trt.ITensor,
        v: trt.ITensor,
        *,
        bias: trt.ITensor | None = None,
        scale: float | None = None,
    ) -> trt.ITensor:
        """Keep score, additive bias, softmax and context in FP32."""

        q32, k32, v32 = (self.cast(item, trt.float32) for item in (q, k, v))
        factor = q.shape[-1] ** -0.5 if scale is None else scale
        if factor != 1.0:
            q32 = self.mul(q32, self.scalar(factor, q32))
        scores = self.network.add_matrix_multiply(
            q32, trt.MatrixOperation.NONE, k32, trt.MatrixOperation.TRANSPOSE
        )
        logits = scores.get_output(0)
        if bias is not None:
            logits = self.add(logits, self.cast(bias, trt.float32))
        probabilities = self.network.add_softmax(logits)
        probabilities.axes = 1 << (len(q.shape) - 1)
        context = self.network.add_matrix_multiply(
            probabilities.get_output(0), trt.MatrixOperation.NONE, v32, trt.MatrixOperation.NONE
        )
        return self.cast(context.get_output(0), q.dtype)

    def fused_attention(
        self,
        q: trt.ITensor,
        k: trt.ITensor,
        v: trt.ITensor,
        *,
        scale: float | None = None,
    ) -> trt.ITensor:
        """Scaled dot-product attention via TensorRT's fused Attention layer."""
        factor = float(q.shape[-1]) ** -0.5 if scale is None else float(scale)
        if factor != 1.0:
            q32 = self.cast(q, trt.float32)
            scaled_q = self.cast(self.mul(q32, self.scalar(factor, q32)), q.dtype)
        else:
            scaled_q = q
        layer = self.network.add_attention(
            scaled_q, k, v, trt.AttentionNormalizationOp.SOFTMAX, False
        )
        if layer is None:
            raise RuntimeError("TensorRT refused add_attention for HunyuanDiT")
        layer.decomposable = True
        return layer.get_output(0)

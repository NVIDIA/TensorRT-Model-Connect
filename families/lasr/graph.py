# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly typed TensorRT network helpers for LASR (FP32 and BF16).

Matrix products in encoder blocks run in the work precision (FP32 or BF16), with any bias
accumulated inside the product via column folding. Front end, subsampler, normalizations,
activations, GLU, depthwise convolution with folded batch norm, rotary embeddings, attention
scores/softmax/values, residual stream and the CTC head all run in FP32.
"""

from __future__ import annotations

import ml_dtypes
import numpy as np
import tensorrt as trt

_FLOAT_TYPES = (trt.float32, trt.bfloat16)
_FOLD = 8
FOLDED = object()


class Graph:
    """One strongly typed TRT network, its work precision, and pinned host weight buffers."""

    def __init__(self, network: trt.INetworkDefinition, work: trt.DataType):
        if work not in _FLOAT_TYPES:
            raise ValueError(f"lasr builds FP32 or BF16, not {work}")
        self.network = network
        self.work = work
        self._keep: list[np.ndarray] = []

    def weights(self, values, dtype: trt.DataType) -> trt.Weights:
        """Create ``trt.Weights`` backed by a contiguous array retained for the network build."""
        if dtype == trt.bfloat16:
            with np.errstate(over="ignore"):
                array = np.array(np.asarray(values, dtype=np.float32), dtype=ml_dtypes.bfloat16, order="C")
            if not np.all(np.isfinite(array.astype(np.float32))):
                raise ValueError("lasr has a constant that overflows BF16")
            w = trt.Weights(trt.bfloat16, array.ctypes.data, array.size)
        else:
            numpy_type = {trt.float32: np.float32, trt.int32: np.int32, trt.int64: np.int64}[dtype]
            array = np.array(values, dtype=numpy_type, order="C")
            if dtype == trt.float32 and not np.all(np.isfinite(array)):
                raise ValueError("lasr has a non-finite FP32 constant")
            w = trt.Weights(array)
        self._keep.append(array)
        return w

    def constant(self, values, dtype: trt.DataType | None = None, shape=None) -> trt.ITensor:
        dtype = self.work if dtype is None else dtype
        arr = np.asarray(values)
        shape = tuple(arr.shape) if shape is None else tuple(int(v) for v in shape)
        if int(np.prod(shape, dtype=np.int64)) != arr.size:
            raise ValueError(f"constant of {arr.size} elements cannot take shape {shape}")
        return self.network.add_constant(shape, self.weights(arr.reshape(shape), dtype)).get_output(0)

    def scalar(self, value: float, dtype: trt.DataType, rank: int) -> trt.ITensor:
        return self.constant(np.full((1,) * rank, value), dtype)

    def scalar_any(self, value: float, dtype: trt.DataType, rank: int) -> trt.ITensor:
        """Scalar constant that also permits +/-inf (for finiteness guards)."""
        arr = np.full((1,) * rank, value, dtype=np.float32)
        if dtype != trt.float32:
            raise ValueError("scalar_any supports float32 only")
        self._keep.append(arr)
        return self.network.add_constant(arr.shape, trt.Weights(arr)).get_output(0)

    def i64(self, values) -> trt.ITensor:
        return self.constant(np.asarray(values, dtype=np.int64).reshape(-1), trt.int64)

    def cast(self, tensor: trt.ITensor, dtype: trt.DataType) -> trt.ITensor:
        if tensor.dtype == dtype:
            return tensor
        return self.network.add_cast(tensor, dtype).get_output(0)

    def wide(self, tensor: trt.ITensor) -> trt.ITensor:
        return self.cast(tensor, trt.float32)

    def binary(self, left: trt.ITensor, right: trt.ITensor, op: trt.ElementWiseOperation) -> trt.ITensor:
        return self.network.add_elementwise(left, right, op).get_output(0)

    def add(self, left: trt.ITensor, right: trt.ITensor) -> trt.ITensor:
        return self.binary(left, right, trt.ElementWiseOperation.SUM)

    def sub(self, left: trt.ITensor, right: trt.ITensor) -> trt.ITensor:
        return self.binary(left, right, trt.ElementWiseOperation.SUB)

    def mul(self, left: trt.ITensor, right: trt.ITensor) -> trt.ITensor:
        return self.binary(left, right, trt.ElementWiseOperation.PROD)

    def maximum(self, left: trt.ITensor, right: trt.ITensor) -> trt.ITensor:
        return self.binary(left, right, trt.ElementWiseOperation.MAX)

    def scale(self, tensor: trt.ITensor, factor: float) -> trt.ITensor:
        return self.mul(tensor, self.scalar(factor, tensor.dtype, len(tensor.shape)))

    def unary(self, tensor: trt.ITensor, op: trt.UnaryOperation) -> trt.ITensor:
        return self.network.add_unary(tensor, op).get_output(0)

    def relu32(self, tensor: trt.ITensor) -> trt.ITensor:
        return self.network.add_activation(self.wide(tensor), trt.ActivationType.RELU).get_output(0)

    def sigmoid32(self, tensor: trt.ITensor) -> trt.ITensor:
        return self.network.add_activation(self.wide(tensor), trt.ActivationType.SIGMOID).get_output(0)

    def silu32(self, tensor: trt.ITensor) -> trt.ITensor:
        wide = self.wide(tensor)
        return self.mul(wide, self.sigmoid32(wide))

    def softmax32(self, tensor: trt.ITensor, axis: int) -> trt.ITensor:
        layer = self.network.add_softmax(self.wide(tensor))
        layer.axes = 1 << axis
        return layer.get_output(0)

    def select(self, condition: trt.ITensor, then_val: trt.ITensor, else_val: trt.ITensor) -> trt.ITensor:
        return self.network.add_select(condition, then_val, else_val).get_output(0)

    def reduce(self, tensor: trt.ITensor, op: trt.ReduceOperation, axis: int, keep: bool) -> trt.ITensor:
        return self.network.add_reduce(tensor, op, 1 << axis, keep).get_output(0)

    def matmul(self, left: trt.ITensor, right: trt.ITensor, *, transpose_right: bool = False) -> trt.ITensor:
        op = trt.MatrixOperation.TRANSPOSE if transpose_right else trt.MatrixOperation.NONE
        return self.network.add_matrix_multiply(left, trt.MatrixOperation.NONE, right, op).get_output(0)

    def folded(self, weight: np.ndarray, bias: np.ndarray, dtype: trt.DataType) -> trt.ITensor:
        """``[out, in + 8]`` constant holding weight and bias in one aligned matrix."""
        w = np.asarray(weight, dtype=np.float32)
        kernel = np.zeros((w.shape[0], w.shape[1] + _FOLD), dtype=np.float32)
        kernel[:, : w.shape[1]] = w
        kernel[:, w.shape[1]] = np.asarray(bias, dtype=np.float32)
        return self.constant(kernel, dtype)

    def with_ones(self, tensor: trt.ITensor) -> trt.ITensor:
        if len(tensor.shape) != 2:
            raise ValueError("lasr folds bias into rank-2 products only")
        pattern = np.zeros((1, _FOLD), dtype=np.float32)
        pattern[0, 0] = 1.0
        ones = self.rows(self.constant(pattern, tensor.dtype), self.dim(tensor, 0), mode=trt.SampleMode.CLAMP)
        return self.concat([tensor, ones], 1)

    def linear(self, tensor: trt.ITensor, weight, bias=None) -> trt.ITensor:
        """``tensor @ weight.T + bias`` in ``tensor.dtype``, folding bias into the product when present."""
        if bias is None:
            w = np.asarray(weight)
            kernel = self.constant(w, tensor.dtype, (1,) * (len(tensor.shape) - 2) + tuple(w.shape))
            return self.matmul(tensor, kernel, transpose_right=True)
        kernel = weight if bias is FOLDED else self.folded(weight, bias, tensor.dtype)
        return self.matmul(self.with_ones(tensor), kernel, transpose_right=True)

    def layer_norm_no_bias(self, tensor: trt.ITensor, gamma: np.ndarray, eps: float,
                           out: trt.DataType) -> trt.ITensor:
        """LayerNorm without bias over the last axis in FP32, cast once to ``out``."""
        rank = len(tensor.shape)
        width = int(np.asarray(gamma).shape[0])
        shape = (1,) * (rank - 1) + (width,)
        beta = np.zeros((width,), dtype=np.float32)
        layer = self.network.add_normalization(
            self.wide(tensor),
            self.constant(gamma, trt.float32, shape),
            self.constant(beta, trt.float32, shape),
            1 << (rank - 1),
        )
        layer.epsilon = float(eps)
        return self.cast(layer.get_output(0), out)

    def reshape(self, tensor: trt.ITensor, dims) -> trt.ITensor:
        layer = self.network.add_shuffle(tensor)
        layer.zero_is_placeholder = False
        layer.reshape_dims = tuple(int(v) for v in dims)
        return layer.get_output(0)

    def transpose(self, tensor: trt.ITensor, order) -> trt.ITensor:
        layer = self.network.add_shuffle(tensor)
        layer.first_transpose = tuple(int(v) for v in order)
        return layer.get_output(0)

    def shape(self, tensor: trt.ITensor) -> trt.ITensor:
        return self.network.add_shape(tensor).get_output(0)

    def dim(self, tensor: trt.ITensor, axis: int) -> trt.ITensor:
        return self.network.add_gather(self.shape(tensor), self.i64([axis]), 0).get_output(0)

    def concat(self, tensors: list[trt.ITensor], axis: int) -> trt.ITensor:
        layer = self.network.add_concatenation(list(tensors))
        layer.axis = axis
        return layer.get_output(0)

    def slice(self, tensor: trt.ITensor, start, size, *, mode: trt.SampleMode | None = None) -> trt.ITensor:
        rank = len(tensor.shape)
        static_start = start if isinstance(start, (tuple, list)) else (0,) * rank
        static_size = size if isinstance(size, (tuple, list)) else (1,) * rank
        layer = self.network.add_slice(tensor, tuple(static_start), tuple(static_size), (1,) * rank)
        if not isinstance(start, (tuple, list)):
            layer.set_input(1, start)
        if not isinstance(size, (tuple, list)):
            layer.set_input(2, size)
        if mode is not None:
            layer.mode = mode
        return layer.get_output(0)

    def rows(self, tensor: trt.ITensor, count: trt.ITensor, *, offset: int = 0,
             mode: trt.SampleMode | None = None) -> trt.ITensor:
        width = int(tensor.shape[1])
        return self.slice(tensor, (offset, 0), self.concat([count, self.i64([width])], 0), mode=mode)

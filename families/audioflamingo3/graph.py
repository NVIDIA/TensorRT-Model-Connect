# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Family-owned TensorRT graph helpers with explicit precision boundaries.

Networks are strongly typed. Activations and weights are stored in the build precision (``work``): BF16 checkpoint
weights stay BF16 in BF16 engines, and matrix products of BF16 operands accumulate in FP32 as the reference's do.
Normalizations, activation functions and softmax compute in FP32 and round once to the build precision, as the
reference's kernels do. Attention scores and probability products are FP32 matrix products of operands that hold
build-precision values (exact under TF32 for BF16 operands); the probabilities are rounded to the build precision
before the value product, as half-precision attention kernels do.
"""

from __future__ import annotations

import numpy as np
import tensorrt as trt

from .checkpoint import BFLOAT16, Checkpoint

_EW = trt.ElementWiseOperation
MASKED_SCORE = -1.0e30


class Graph:
    """A strongly typed network, the build precision and the checkpoint the weights come from."""

    def __init__(self, network: trt.INetworkDefinition, work: trt.DataType, checkpoint: Checkpoint,
                 quant=None) -> None:
        if work not in (trt.bfloat16, trt.float32):
            raise ValueError("audioflamingo3 graphs are built in bf16 or fp32")
        self.network = network
        self.work = work
        self.checkpoint = checkpoint
        # FP8 context (quantization.QuantContext) of the projections it covers; None builds every product in
        # the build precision.
        self.quant = quant
        # TensorRT reads constant weights when the engine is built; keep their host arrays alive until then.
        self._storage: list[np.ndarray] = []

    # -- constants ------------------------------------------------------------------------------------------------
    def _weights(self, array: np.ndarray) -> trt.Weights:
        array = np.ascontiguousarray(array)
        self._storage.append(array)
        if array.dtype == BFLOAT16:
            return trt.Weights(trt.bfloat16, array.ctypes.data, array.size)
        return trt.Weights(array)

    def constant(self, value, dtype=np.float32) -> trt.ITensor:
        array = np.asarray(value, dtype=dtype)
        if array.ndim == 0:
            array = array.reshape(1)
        return self.network.add_constant(array.shape, self._weights(array)).get_output(0)

    def work_array(self, value: np.ndarray) -> np.ndarray:
        """A checkpoint array in the build precision: BF16 as stored, or widened exactly to FP32."""
        if self.work == trt.bfloat16:
            if value.dtype != BFLOAT16:
                raise ValueError(f"audioflamingo3: BF16 builds need BF16 weights, got {value.dtype}")
            return value
        return np.asarray(value, dtype=np.float32)

    def array(self, array: np.ndarray) -> trt.ITensor:
        """A constant holding ``array`` in its own dtype (BF16, FP32, int32 or int64)."""
        return self.network.add_constant(array.shape, self._weights(array)).get_output(0)

    def ints(self, values, shape, dtype=np.int32) -> trt.ITensor:
        return self.array(np.asarray(values, dtype=dtype).reshape(shape))

    def scalar0(self, value: int) -> trt.ITensor:
        """A 0-d int32 constant (a LINSPACE start must be a scalar, not shape [1])."""
        return self.network.add_constant((), self._weights(np.array(value, dtype=np.int32))).get_output(0)

    def weight(self, name: str, shape: tuple[int, ...], reshape: tuple[int, ...] | None = None) -> trt.ITensor:
        """A checkpoint tensor as a build-precision constant."""
        array = self.work_array(self.checkpoint.tensor(name, shape))
        if reshape is not None:
            array = array.reshape(reshape)
        return self.array(array)

    def param32(self, name: str, shape: tuple[int, ...]) -> np.ndarray:
        """A checkpoint tensor widened exactly to FP32 (norm parameters, positions)."""
        return np.asarray(self.checkpoint.tensor(name, shape), dtype=np.float32)

    def scalar(self, value: float, dtype: trt.DataType, rank: int) -> trt.ITensor:
        return self.cast(self.constant(np.full((1,) * rank, value, dtype=np.float32)), dtype)

    # -- tensor plumbing ------------------------------------------------------------------------------------------
    def cast(self, x: trt.ITensor, dtype: trt.DataType) -> trt.ITensor:
        return x if x.dtype == dtype else self.network.add_cast(x, dtype).get_output(0)

    def to_work(self, x: trt.ITensor) -> trt.ITensor:
        return self.cast(x, self.work)

    def fp32(self, x: trt.ITensor) -> trt.ITensor:
        return self.cast(x, trt.float32)

    def reshape(self, x: trt.ITensor, shape) -> trt.ITensor:
        layer = self.network.add_shuffle(x)
        if isinstance(shape, trt.ITensor):
            layer.set_input(1, shape)
        else:
            layer.reshape_dims = tuple(shape)
        return layer.get_output(0)

    def transpose(self, x: trt.ITensor, order) -> trt.ITensor:
        layer = self.network.add_shuffle(x)
        layer.first_transpose = trt.Permutation(list(order))
        return layer.get_output(0)

    def binary(self, a: trt.ITensor, b: trt.ITensor, op) -> trt.ITensor:
        return self.network.add_elementwise(a, b, op).get_output(0)

    def add(self, a, b):
        return self.binary(a, b, _EW.SUM)

    def sub(self, a, b):
        return self.binary(a, b, _EW.SUB)

    def mul(self, a, b):
        return self.binary(a, b, _EW.PROD)

    def unary(self, x: trt.ITensor, op) -> trt.ITensor:
        return self.network.add_unary(x, op).get_output(0)

    def concat(self, tensors, axis: int) -> trt.ITensor:
        layer = self.network.add_concatenation(list(tensors))
        layer.axis = axis
        return layer.get_output(0)

    def slice(self, x: trt.ITensor, start, shape, stride=None) -> trt.ITensor:
        stride = tuple(stride) if stride is not None else (1,) * len(start)
        return self.network.add_slice(x, tuple(start), tuple(shape), stride).get_output(0)

    def select(self, condition: trt.ITensor, then: trt.ITensor, otherwise: trt.ITensor) -> trt.ITensor:
        return self.network.add_select(condition, then, otherwise).get_output(0)

    def reduce(self, x: trt.ITensor, op, axis: int) -> trt.ITensor:
        return self.network.add_reduce(x, op, 1 << axis, keep_dims=True).get_output(0)

    def matmul(self, a: trt.ITensor, b: trt.ITensor, transpose_b: bool = False) -> trt.ITensor:
        op_b = trt.MatrixOperation.TRANSPOSE if transpose_b else trt.MatrixOperation.NONE
        return self.network.add_matrix_multiply(a, trt.MatrixOperation.NONE, b, op_b).get_output(0)

    # -- model building blocks ------------------------------------------------------------------------------------
    def linear(self, x: trt.ITensor, name: str, out_width: int, in_width: int, bias: bool) -> trt.ITensor:
        """x [.., in] @ W[out, in]^T (+ b) in the build precision; the product accumulates in FP32."""
        rank = len(tuple(x.shape))
        if self.quant is not None and self.quant.covers(name):
            y = self.quant.matmul(self.network, self.to_work(x), name,
                                  self.checkpoint.tensor(f"{name}.weight", (out_width, in_width)))
        else:
            weight = self.weight(f"{name}.weight", (out_width, in_width), (1,) * (rank - 2) + (out_width, in_width))
            y = self.matmul(self.to_work(x), weight, transpose_b=True)
        if bias:
            y = self.add(y, self.weight(f"{name}.bias", (out_width,), (1,) * (rank - 1) + (out_width,)))
        return y

    def layer_norm(self, x: trt.ITensor, name: str, width: int, eps: float = 1e-5) -> trt.ITensor:
        """nn.LayerNorm: FP32 statistics and affine, one rounding to the build precision."""
        rank = len(tuple(x.shape))
        shape = (1,) * (rank - 1) + (width,)
        gamma = self.constant(self.param32(f"{name}.weight", (width,)).reshape(shape))
        beta = self.constant(self.param32(f"{name}.bias", (width,)).reshape(shape))
        layer = self.network.add_normalization_v2(self.fp32(x), gamma, beta, 1 << (rank - 1))
        layer.epsilon = eps
        return self.to_work(layer.get_output(0))

    def rms_norm(self, x: trt.ITensor, name: str, width: int, eps: float) -> trt.ITensor:
        """Qwen2RMSNorm: normalize in FP32, round to the build precision, then scale by the stored weight."""
        rank = len(tuple(x.shape))
        x32 = self.fp32(x)
        mean = self.reduce(self.mul(x32, x32), trt.ReduceOperation.AVG, rank - 1)
        inverse = self.unary(self.unary(self.add(mean, self.scalar(eps, trt.float32, rank)), trt.UnaryOperation.SQRT),
                             trt.UnaryOperation.RECIP)
        normed = self.to_work(self.mul(x32, inverse))
        return self.mul(self.weight(f"{name}.weight", (width,), (1,) * (rank - 1) + (width,)), normed)

    def gelu(self, x: trt.ITensor) -> trt.ITensor:
        """Exact (erf) GELU in FP32, rounded once."""
        return self.to_work(self.network.add_activation(self.fp32(x), trt.ActivationType.GELU_ERF).get_output(0))

    def silu(self, x: trt.ITensor) -> trt.ITensor:
        """SiLU in FP32, rounded once."""
        x32 = self.fp32(x)
        sigmoid = self.network.add_activation(x32, trt.ActivationType.SIGMOID).get_output(0)
        return self.to_work(self.mul(x32, sigmoid))

    def attention(self, q: trt.ITensor, k: trt.ITensor, v: trt.ITensor, allowed: trt.ITensor,
                  scale: float | None) -> trt.ITensor:
        """Masked softmax attention on build-precision q [.., n, d], k / v [.., m, d]; ``allowed`` is a boolean
        mask broadcast to the scores [.., n, m]. Scores, scale, mask and softmax are FP32; the probabilities are
        rounded to the build precision before the FP32 value product; the result is in the build precision."""
        rank = len(tuple(q.shape))
        scores = self.matmul(self.fp32(q), self.fp32(k), transpose_b=True)
        if scale is not None:
            scores = self.mul(scores, self.scalar(scale, trt.float32, rank))
        scores = self.select(allowed, scores, self.scalar(MASKED_SCORE, trt.float32, rank))
        softmax = self.network.add_softmax(scores)
        softmax.axes = 1 << (rank - 1)
        probabilities = self.fp32(self.to_work(softmax.get_output(0)))
        return self.to_work(self.matmul(probabilities, self.fp32(v)))


def new_network(verbose: bool) -> tuple[trt.Builder, trt.INetworkDefinition, trt.Logger]:
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    return builder, network, logger


def builder_config(builder: trt.Builder, precision: str) -> trt.IBuilderConfig:
    config = builder.create_builder_config()
    config.builder_optimization_level = 3
    if precision == "fp32":
        config.clear_flag(trt.BuilderFlag.TF32)
    else:
        # FP32 products here only multiply BF16 values (attention scores and probabilities), exact in TF32.
        config.set_flag(trt.BuilderFlag.TF32)
    return config


def serialize(builder: trt.Builder, network: trt.INetworkDefinition, config: trt.IBuilderConfig,
              what: str) -> bytes:
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError(f"audioflamingo3: TensorRT failed to build the {what} engine")
    return bytes(plan)

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly typed graph operations for the EXAONE 4.5 family."""

from __future__ import annotations

import math

import numpy as np
import tensorrt as trt

from .checkpoint import BF16


class _Network:
    """Network-building helpers; keeps every host constant alive until serialization."""

    def __init__(self, network: trt.INetworkDefinition) -> None:
        self.network = network
        self._arrays: list[np.ndarray] = []

    def constant(self, values: np.ndarray, shape: tuple[int, ...] | None = None) -> trt.ITensor:
        # np.ascontiguousarray would turn a 0-d shape input into shape (1,); copy only if needed.
        array = np.asarray(values)
        if shape is not None:
            array = array.reshape(shape)
        if not array.flags.c_contiguous:
            array = np.ascontiguousarray(array)
        self._arrays.append(array)
        if array.dtype == BF16:
            weights = trt.Weights(trt.bfloat16, array.ctypes.data, array.size)
        else:
            weights = trt.Weights(array)
        layer = self.network.add_constant(array.shape, weights)
        return layer.get_output(0)

    def scalar(
        self, value: float, rank: int, dtype: np.dtype = np.dtype(np.float32)
    ) -> trt.ITensor:
        return self.constant(np.full((1,) * rank, value, dtype=dtype))

    def cast(self, tensor: trt.ITensor, dtype: trt.DataType) -> trt.ITensor:
        if tensor.dtype == dtype:
            return tensor
        return self.network.add_cast(tensor, dtype).get_output(0)

    def binary(self, a: trt.ITensor, b: trt.ITensor, op: trt.ElementWiseOperation) -> trt.ITensor:
        return self.network.add_elementwise(a, b, op).get_output(0)

    def mul(self, a: trt.ITensor, b: trt.ITensor) -> trt.ITensor:
        return self.binary(a, b, trt.ElementWiseOperation.PROD)

    def add(self, a: trt.ITensor, b: trt.ITensor) -> trt.ITensor:
        return self.binary(a, b, trt.ElementWiseOperation.SUM)

    def reshape(self, tensor: trt.ITensor, dims: tuple[int, ...]) -> trt.ITensor:
        layer = self.network.add_shuffle(tensor)
        layer.reshape_dims = dims
        return layer.get_output(0)

    def linear(self, tensor, weight, bias=None):
        rhs = self.constant(weight)
        result = self.network.add_matrix_multiply(
            tensor, trt.MatrixOperation.NONE, rhs, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        return result if bias is None else self.add(result, self.constant(bias, (1, -1)))

    def rms_norm(
        self, tensor: trt.ITensor, weight: np.ndarray, eps: float, axis: int
    ) -> trt.ITensor:
        """``weight * (x * rsqrt(mean(x^2) + eps)).to(dtype)`` with FP32 statistics."""
        rank = len(tensor.shape)
        x = self.cast(tensor, trt.float32)
        absolute = self.network.add_unary(x, trt.UnaryOperation.ABS).get_output(0)
        maximum = self.network.add_reduce(
            absolute, trt.ReduceOperation.MAX, 1 << axis, keep_dims=True
        ).get_output(0)
        # Scale the square and epsilon together so the FP32 reduction and
        # addition both stay in range. Compute the scaled epsilon in float64
        # on the host to avoid an underflowing factor-squared intermediate.
        max_float = float(np.finfo(np.float32).max)
        limit = math.sqrt(max_float / weight.size) / 2
        large = self.binary(maximum, self.scalar(limit, rank), trt.ElementWiseOperation.GREATER)
        normal_shift = -1 if eps > max_float / 2 else 0
        factor = self.network.add_select(
            large, self.scalar(2.0**-80, rank), self.scalar(math.ldexp(1.0, normal_shift), rank)
        ).get_output(0)
        scaled = self.mul(x, factor)
        mean = self.network.add_reduce(
            self.mul(scaled, scaled), trt.ReduceOperation.AVG, 1 << axis, keep_dims=True
        ).get_output(0)
        epsilon = self.network.add_select(
            large,
            self.scalar(math.ldexp(eps, -160), rank),
            self.scalar(math.ldexp(eps, 2 * normal_shift), rank),
        ).get_output(0)
        root = self.network.add_unary(self.add(mean, epsilon), trt.UnaryOperation.SQRT)
        inverse = self.network.add_unary(root.get_output(0), trt.UnaryOperation.RECIP).get_output(0)
        normalized = self.cast(self.mul(scaled, inverse), trt.bfloat16)
        gamma = self.constant(weight, (1,) * (rank - 1) + (-1,))
        return self.mul(normalized, gamma)


def swiglu(net: _Network, gate: trt.ITensor, up: trt.ITensor) -> trt.ITensor:
    wide = net.cast(gate, trt.float32)
    sigmoid = net.network.add_activation(wide, trt.ActivationType.SIGMOID).get_output(0)
    return net.cast(net.mul(net.mul(wide, sigmoid), net.cast(up, trt.float32)), trt.bfloat16)


def rows_to_heads(net: _Network, tensor: trt.ITensor, heads: int, dim: int) -> trt.ITensor:
    layer = net.network.add_shuffle(tensor)
    layer.reshape_dims = (1, -1, heads, dim)
    layer.second_transpose = (0, 2, 1, 3)
    return layer.get_output(0)


def heads_to_rows(net: _Network, tensor: trt.ITensor, width: int) -> trt.ITensor:
    layer = net.network.add_shuffle(tensor)
    layer.first_transpose = (0, 2, 1, 3)
    layer.reshape_dims = (-1, width)
    return layer.get_output(0)


def _attention_scores(net, query, keys, head_dim):
    """Use exact binary query prescaling to preserve the FP32 accumulation range."""
    score_scale = 1.0 / math.sqrt(head_dim)
    query_scale = 2.0 ** math.floor(math.log2(score_scale))
    scale = net.constant(
        np.full(
            (1,) * (len(query.shape) - 1) + (head_dim,),
            query_scale,
            dtype=np.float32,
        )
    )
    scaled = net.mul(net.cast(query, trt.float32), scale)
    scores = net.network.add_matrix_multiply(
        scaled, trt.MatrixOperation.NONE, net.cast(keys, trt.float32), trt.MatrixOperation.TRANSPOSE
    ).get_output(0)
    return net.mul(scores, net.scalar(score_scale / query_scale, len(scores.shape)))


def attention(net, query, keys, values, heads, kv_heads, dim, mask=None):
    """Float score products, softmax, and value accumulation with GQA."""
    query = net.reshape(query, (1, kv_heads, heads // kv_heads, -1, dim))
    keys = net.reshape(keys, (1, kv_heads, 1, -1, dim))
    values = net.reshape(values, (1, kv_heads, 1, -1, dim))
    scores = _attention_scores(net, query, keys, dim)
    if mask is not None:
        scores = net.network.add_select(mask, scores, net.scalar(float("-inf"), 5)).get_output(0)
    softmax = net.network.add_softmax(scores)
    softmax.axes = 1 << 4
    weighted = net.network.add_matrix_multiply(
        softmax.get_output(0),
        trt.MatrixOperation.NONE,
        net.cast(values, trt.float32),
        trt.MatrixOperation.NONE,
    ).get_output(0)
    return net.reshape(net.cast(weighted, trt.bfloat16), (1, heads, -1, dim))


def last_row(net, tensor, width):
    shape = net.network.add_shape(tensor).get_output(0)
    start = net.binary(
        shape, net.constant(np.array([1, width], dtype=np.int64)), trt.ElementWiseOperation.SUB
    )
    layer = net.network.add_slice(tensor, start=(0, 0), shape=(1, width), stride=(1, 1))
    layer.set_input(1, start)
    return layer.get_output(0)


def record_output(network, name, tensor):
    tensor.name = name
    network.mark_output(tensor)


def build_plan(populate, shapes, verbose, detailed=False):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    config = builder.create_builder_config()
    config.builder_optimization_level = 3
    config.clear_flag(trt.BuilderFlag.TF32)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 8 << 30)
    if detailed:
        config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    graph = _Network(network)
    populate(graph)
    profile = builder.create_optimization_profile()
    for name, (low, optimum, high) in shapes.items():
        profile.set_shape(name, low, optimum, high)
        if tuple(tuple(dims) for dims in profile.get_shape(name)) != (low, optimum, high):
            raise ValueError(f"invalid EXAONE optimization profile for {name}")
    if config.add_optimization_profile(profile) < 0:
        raise RuntimeError("TensorRT rejected the EXAONE optimization profile")
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("TensorRT failed to serialize the EXAONE engine")
    return plan

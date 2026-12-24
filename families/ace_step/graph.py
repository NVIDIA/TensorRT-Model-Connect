# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly typed graph operations for ACE-Step's fixed single-request profiles."""

from __future__ import annotations

import math
from pathlib import Path

import ml_dtypes
import numpy as np
import tensorrt as trt
from safetensors import safe_open

from .quantization import fp8_linear

BF16 = trt.bfloat16
FP32 = trt.float32
EW = trt.ElementWiseOperation


def read_weights(*paths: Path) -> dict[str, np.ndarray]:
    import torch

    weights: dict[str, np.ndarray] = {}
    for path in paths:
        with safe_open(path, framework="pt", device="cpu") as source:
            for key in source.keys():
                if key in weights:
                    raise ValueError(f"duplicate checkpoint tensor: {key}")
                if source.get_slice(key).get_dtype() != "BF16":
                    raise ValueError(f"ACE-Step checkpoint tensor {key} must be BF16")
                value = source.get_tensor(key)
                weights[key] = value.view(torch.int16).numpy().view(ml_dtypes.bfloat16)
    return weights


class Graph:
    def __init__(
        self,
        weights: dict[str, np.ndarray],
        verbose: bool,
        fp8_scales: dict[str, float] | None = None,
    ):
        self.weights = weights
        # Static FP8 input scale of each quantized projection; other projections stay BF16.
        self.fp8_scales = dict(fp8_scales or {})
        self.logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
        self.builder = trt.Builder(self.logger)
        self.net = self.builder.create_network(
            1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
        )
        self.config = self.builder.create_builder_config()
        self.config.builder_optimization_level = 3
        self.config.clear_flag(trt.BuilderFlag.TF32)
        self.config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 24 << 30)
        self.anchors: list[np.ndarray] = []
        if self.fp8_scales:
            # Keep layer and kernel names in the plan to check the FP8 GEMMs.
            self.config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED

    def write(self, tensor, name: str, section) -> None:
        tensor = self.cast(tensor, FP32)
        tensor.name = name
        self.net.mark_output(tensor)
        plan = self.builder.build_serialized_network(self.net, self.config)
        if plan is None:
            raise RuntimeError(f"TensorRT failed to build ACE-Step engine for {name}")
        section.write(memoryview(plan))

    def const(self, value, dtype=FP32):
        storage = {FP32: np.float32, BF16: ml_dtypes.bfloat16, trt.int32: np.int32}
        array = np.asarray(value, dtype=storage[dtype], order="C")
        self.anchors.append(array)
        weights = trt.Weights(dtype, array.ctypes.data, array.size)
        return self.net.add_constant(array.shape, weights).get_output(0)

    def scalar(self, x, value):
        return self.const(np.full((1,) * len(x.shape), value), x.dtype)

    def cast(self, x, dtype):
        return x if x.dtype == dtype else self.net.add_cast(x, dtype).get_output(0)

    def reshape(self, x, shape):
        layer = self.net.add_shuffle(x)
        layer.reshape_dims = shape
        return layer.get_output(0)

    def transpose(self, x, axes):
        layer = self.net.add_shuffle(x)
        layer.first_transpose = axes
        return layer.get_output(0)

    def slice(self, x, axis, start, length):
        first, shape = [0] * len(x.shape), list(x.shape)
        first[axis], shape[axis] = start, length
        return self.net.add_slice(x, first, shape, [1] * len(shape)).get_output(0)

    def concat(self, inputs, axis):
        layer = self.net.add_concatenation(inputs)
        layer.axis = axis
        return layer.get_output(0)

    def add(self, a, b):
        return self.net.add_elementwise(a, b, EW.SUM).get_output(0)

    def mul(self, a, b):
        return self.net.add_elementwise(a, b, EW.PROD).get_output(0)

    def unary(self, x, operation):
        return self.net.add_unary(x, operation).get_output(0)

    def mm(self, a, b, *, transpose_b=False):
        mode = trt.MatrixOperation
        return self.net.add_matrix_multiply(
            a, mode.NONE, b, mode.TRANSPOSE if transpose_b else mode.NONE
        ).get_output(0)

    def linear(self, x, name, bias=False):
        rank = len(x.shape)
        weight = self.weights[name + ".weight"]
        if weight.ndim != 2 or weight.shape[1] != x.shape[-1]:
            raise ValueError(f"invalid ACE-Step linear weight shape: {name}")
        width = weight.shape[0]
        if name in self.fp8_scales:
            if bias:
                raise ValueError(f"ACE-Step FP8 projection must not have a bias: {name}")
            return fp8_linear(self, x, weight, self.fp8_scales[name])
        weight = self.const(weight.reshape((1,) * (rank - 2) + weight.shape), x.dtype)
        y = self.mm(x, weight, transpose_b=True)
        if bias:
            value = self.weights[name + ".bias"]
            if value.shape != (width,):
                raise ValueError(f"invalid ACE-Step linear bias shape: {name}")
            value = value.reshape((1,) * (rank - 1) + (width,))
            y = self.add(y, self.const(value, x.dtype))
        return y

    def silu(self, x):
        wide = self.cast(x, FP32)
        sigmoid = self.net.add_activation(wide, trt.ActivationType.SIGMOID).get_output(0)
        return self.cast(self.mul(wide, sigmoid), x.dtype)

    def rms(self, x, name):
        wide = self.cast(x, FP32)
        mean_square = self.net.add_reduce(
            self.mul(wide, wide), trt.ReduceOperation.AVG, 1 << (len(x.shape) - 1), True
        ).get_output(0)
        inverse = self.unary(
            self.add(mean_square, self.scalar(mean_square, 1e-6)), trt.UnaryOperation.SQRT
        )
        inverse = self.unary(inverse, trt.UnaryOperation.RECIP)
        normalized = self.mul(wide, inverse)
        gamma = self.weights[name + ".weight"]
        if gamma.shape != (x.shape[-1],):
            raise ValueError(f"invalid ACE-Step RMSNorm shape: {name}")
        gamma = gamma.reshape((1,) * (len(x.shape) - 1) + gamma.shape)
        return self.mul(self.cast(normalized, x.dtype), self.const(gamma, x.dtype))

    def swiglu(self, x, name):
        gate = self.silu(self.linear(x, name + ".gate_proj"))
        up = self.linear(x, name + ".up_proj")
        return self.linear(self.mul(gate, up), name + ".down_proj")

    def gather_embedding(self, ids, table):
        return self.net.add_gather(table, ids, 0).get_output(0)

    def rotate(self, x, cos, sin, *, qwen):
        width = x.shape[-1] // 2
        second = self.unary(self.slice(x, -1, width, width), trt.UnaryOperation.NEG)
        turned = self.concat([second, self.slice(x, -1, 0, width)], 3)
        if qwen:
            return self.add(self.mul(x, cos), self.mul(turned, sin))
        wide_x, wide_turned = self.cast(x, FP32), self.cast(turned, FP32)
        return self.cast(self.add(self.mul(wide_x, cos), self.mul(wide_turned, sin)), x.dtype)

    def attention(self, x, source, name, heads, kv_heads, *, rotation=None, mask=None, qwen=False):
        q_length, k_length = x.shape[1], source.shape[1]
        width = 128
        q = self.reshape(
            self.linear(x, name + (".q_proj" if qwen else ".to_q")), (1, q_length, heads, width)
        )
        k = self.reshape(
            self.linear(source, name + (".k_proj" if qwen else ".to_k")),
            (1, k_length, kv_heads, width),
        )
        v = self.reshape(
            self.linear(source, name + (".v_proj" if qwen else ".to_v")),
            (1, k_length, kv_heads, width),
        )
        q = self.rms(q, name + (".q_norm" if qwen else ".norm_q"))
        k = self.rms(k, name + (".k_norm" if qwen else ".norm_k"))
        q, k, v = (self.transpose(t, (0, 2, 1, 3)) for t in (q, k, v))
        if rotation is not None:
            q = self.rotate(q, *rotation, qwen=qwen)
            k = self.rotate(k, *rotation, qwen=qwen)
        # Group Q heads with each KV head, broadcasting K/V instead of materializing repeated copies.
        groups = heads // kv_heads
        q = self.reshape(self.cast(q, FP32), (1, kv_heads, groups, q_length, width))
        k = self.reshape(self.cast(k, FP32), (1, kv_heads, 1, k_length, width))
        v = self.reshape(self.cast(v, FP32), (1, kv_heads, 1, k_length, width))
        logits = self.mm(q, k, transpose_b=True)
        logits = self.mul(logits, self.scalar(logits, 1 / math.sqrt(width)))
        if mask is not None:
            logits = self.add(logits, mask)
        probability = self.net.add_softmax(logits)
        probability.axes = 1 << (len(logits.shape) - 1)
        y = self.mm(probability.get_output(0), v)
        y = self.reshape(self.cast(y, x.dtype), (1, heads, q_length, width))
        y = self.reshape(self.transpose(y, (0, 2, 1, 3)), (1, q_length, heads * width))
        return self.linear(y, name + (".o_proj" if qwen else ".to_out.0"))

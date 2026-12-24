# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly typed TensorRT graph primitives for ACE-Step 1.5."""

from __future__ import annotations

import math
from pathlib import Path

import ml_dtypes
import numpy as np
import tensorrt as trt
from safetensors import safe_open

from .model import validate_weight_headers
from .quantization import fp8_linear

BF16 = trt.bfloat16
FP32 = trt.float32
EW = trt.ElementWiseOperation


def read_weights(
    path: Path,
    expected_shapes: dict[str, tuple[int, ...]],
) -> dict[str, np.ndarray]:
    import torch

    validate_weight_headers(path, expected_shapes)
    weights: dict[str, np.ndarray] = {}
    with safe_open(path, framework="pt", device="cpu") as source:
        for key, shape in expected_shapes.items():
            value = source.get_tensor(key)
            if value.dtype != torch.bfloat16:
                raise ValueError(f"expected BF16 weight for {key}, found {value.dtype}")
            if tuple(value.shape) != shape:
                raise ValueError(
                    f"unexpected shape for {key}: expected {shape}, found {tuple(value.shape)}"
                )
            if not bool(torch.isfinite(value).all()):
                raise ValueError(f"non-finite ACE-Step 1.5 checkpoint weight: {key}")
            weights[key] = value.contiguous().view(torch.int16).numpy().view(ml_dtypes.bfloat16)
    return weights


def read_silence_latent(path: Path, frames: int, channels: int) -> np.ndarray:
    import torch

    tensor = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(tensor, torch.Tensor):
        raise ValueError("ACE-Step 1.5 silence_latent.pt must store a tensor")
    if tensor.dtype not in (torch.bfloat16, torch.float32, torch.float16):
        raise ValueError(f"unsupported ACE-Step 1.5 silence_latent dtype: {tensor.dtype}")
    if (
        tensor.ndim != 3
        or tensor.shape[0] != 1
        or tensor.shape[1] != channels
        or tensor.shape[2] < frames
    ):
        raise ValueError(f"ACE-Step 1.5 silence_latent must have shape (1, {channels}, >={frames})")
    sliced = tensor.transpose(1, 2)[:, :frames, :].to(torch.bfloat16).contiguous()
    if not bool(torch.isfinite(sliced).all()):
        raise ValueError("ACE-Step 1.5 silence_latent contains non-finite values")
    return sliced.view(torch.int16).numpy().view(ml_dtypes.bfloat16)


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

    def validate_bindings(
        self,
        expected_inputs: dict[str, tuple[trt.DataType, tuple[int, ...]]],
        expected_outputs: dict[str, tuple[trt.DataType, tuple[int, ...]]],
    ) -> None:
        actual_inputs = {
            t.name: (t.dtype, tuple(t.shape))
            for i in range(self.net.num_inputs)
            if (t := self.net.get_input(i)) is not None
        }
        actual_outputs = {
            t.name: (t.dtype, tuple(t.shape))
            for i in range(self.net.num_outputs)
            if (t := self.net.get_output(i)) is not None
        }
        if actual_inputs != expected_inputs:
            raise ValueError(
                f"ACE-Step 1.5 engine inputs {actual_inputs} do not match contract {expected_inputs}"
            )
        if actual_outputs != expected_outputs:
            raise ValueError(
                f"ACE-Step 1.5 engine outputs {actual_outputs} do not match contract "
                f"{expected_outputs}"
            )

    def write(
        self,
        tensor,
        name: str,
        section,
        *,
        expected_inputs: dict[str, tuple[trt.DataType, tuple[int, ...]]] | None = None,
        expected_outputs: dict[str, tuple[trt.DataType, tuple[int, ...]]] | None = None,
    ) -> None:
        tensor = self.cast(tensor, FP32)
        tensor.name = name
        self.net.mark_output(tensor)
        if expected_inputs is not None and expected_outputs is not None:
            self.validate_bindings(expected_inputs, expected_outputs)
        plan = self.builder.build_serialized_network(self.net, self.config)
        if plan is None:
            raise RuntimeError(f"TensorRT failed to build ACE-Step 1.5 engine for {name}")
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
            raise ValueError(f"invalid ACE-Step 1.5 linear weight shape: {name}")
        width = weight.shape[0]
        if name in self.fp8_scales:
            if bias:
                raise ValueError(f"ACE-Step 1.5 FP8 projection must not have a bias: {name}")
            return fp8_linear(self, x, weight, self.fp8_scales[name])
        if bias:
            value = self.weights[name + ".bias"]
            if value.shape != (width,):
                raise ValueError(f"invalid ACE-Step 1.5 linear bias shape: {name}")
            wide_weight = self.const(weight.reshape((1,) * (rank - 2) + weight.shape), FP32)
            wide_y = self.mm(self.cast(x, FP32), wide_weight, transpose_b=True)
            wide_bias = self.const(value.reshape((1,) * (rank - 1) + (width,)), FP32)
            return self.cast(self.add(wide_y, wide_bias), x.dtype)
        weight = self.const(weight.reshape((1,) * (rank - 2) + weight.shape), x.dtype)
        return self.mm(x, weight, transpose_b=True)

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
            raise ValueError(f"invalid ACE-Step 1.5 RMSNorm shape: {name}")
        gamma = gamma.reshape((1,) * (len(x.shape) - 1) + gamma.shape)
        return self.mul(self.cast(normalized, x.dtype), self.const(gamma, x.dtype))

    def swiglu(self, x, name):
        gate = self.cast(self.linear(x, name + ".gate_proj"), FP32)
        sigmoid = self.net.add_activation(gate, trt.ActivationType.SIGMOID).get_output(0)
        up = self.cast(self.linear(x, name + ".up_proj"), FP32)
        # SiLU and the product stay FP32 and are rounded once to the work type, as the BF16
        # reference feeds down_proj; an FP32 down_proj GEMM was half of the DiT step time.
        gated = self.cast(self.mul(self.mul(gate, sigmoid), up), x.dtype)
        return self.linear(gated, name + ".down_proj")

    def gather_embedding(self, ids, table):
        return self.net.add_gather(table, ids, 0).get_output(0)

    def rotate(self, x, cos, sin):
        width = x.shape[-1] // 2
        second = self.unary(self.slice(x, -1, width, width), trt.UnaryOperation.NEG)
        turned = self.concat([second, self.slice(x, -1, 0, width)], 3)
        return self.add(self.mul(x, cos), self.mul(turned, sin))

    def attention(self, x, source, name, heads, kv_heads, *, rotation=None, mask=None):
        q_length, k_length = x.shape[1], source.shape[1]
        width = 128
        q = self.reshape(self.linear(x, name + ".q_proj"), (1, q_length, heads, width))
        k = self.reshape(self.linear(source, name + ".k_proj"), (1, k_length, kv_heads, width))
        v = self.reshape(self.linear(source, name + ".v_proj"), (1, k_length, kv_heads, width))
        q = self.rms(q, name + ".q_norm")
        k = self.rms(k, name + ".k_norm")
        q, k, v = (self.transpose(t, (0, 2, 1, 3)) for t in (q, k, v))
        if rotation is not None:
            q = self.rotate(q, *rotation)
            k = self.rotate(k, *rotation)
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
        return self.linear(y, name + ".o_proj")

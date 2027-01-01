# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Typed TensorRT operations local to SkyReels V2."""

import ml_dtypes
import numpy as np
import tensorrt as trt


class Graph:
    def __init__(self, *, verbose):
        self.logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
        self.builder = trt.Builder(self.logger)
        flags = 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
        self.net = self.builder.create_network(flags)
        self.refs = []

    def builder_config(self, workspace_gib, *, strict_fp32=False, detailed=False):
        cfg = self.builder.create_builder_config()
        cfg.builder_optimization_level = 1
        cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_gib << 30)
        if strict_fp32:
            cfg.clear_flag(trt.BuilderFlag.TF32)
        if detailed:
            # Keep per-layer tactic names so the FP8 lowering can be inspected.
            cfg.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
        return cfg

    def serialize(self, name, workspace_gib, *, strict_fp32=False, detailed=False):
        cfg = self.builder_config(workspace_gib, strict_fp32=strict_fp32, detailed=detailed)
        plan = self.builder.build_serialized_network(self.net, cfg)
        if plan is None:
            raise RuntimeError(f"TensorRT could not build the SkyReels V2 {name}")
        return memoryview(plan)

    def constant(self, value, dtype=trt.float32):
        np_dtype = {trt.float32: np.float32, trt.bfloat16: ml_dtypes.bfloat16, trt.int32: np.int32}[
            dtype
        ]
        array = np.ascontiguousarray(value, dtype=np_dtype)
        self.refs.append(array)
        weight = trt.Weights(dtype, array.ctypes.data, array.size)
        return self.net.add_constant(tuple(array.shape), weight).get_output(0)

    def cast(self, tensor, dtype):
        if tensor.dtype == dtype:
            return tensor
        return self.net.add_cast(tensor, dtype).get_output(0)

    def reshape(self, tensor, shape, *, before=None, after=None):
        layer = self.net.add_shuffle(tensor)
        if before is not None:
            layer.first_transpose = trt.Permutation(before)
        layer.reshape_dims = shape
        if after is not None:
            layer.second_transpose = trt.Permutation(after)
        return layer.get_output(0)

    def scalar(self, value, rank):
        return self.constant(np.full((1,) * rank, value))

    def binary(self, lhs, rhs, operation):
        return self.net.add_elementwise(lhs, rhs, operation).get_output(0)

    def product(self, lhs, rhs):
        return self.binary(lhs, rhs, trt.ElementWiseOperation.PROD)

    def add(self, lhs, rhs):
        return self.binary(lhs, rhs, trt.ElementWiseOperation.SUM)

    def matmul(self, lhs, rhs, *, transpose=False):
        mode = trt.MatrixOperation.TRANSPOSE if transpose else trt.MatrixOperation.NONE
        return self.net.add_matrix_multiply(lhs, trt.MatrixOperation.NONE, rhs, mode).get_output(0)

    def linear(self, x, weight, bias=None, *, dtype=trt.bfloat16):
        x = self.cast(x, dtype)
        if bias is not None and dtype == trt.bfloat16:
            # Add the bias in the GEMM accumulator before the BF16 store.
            # A BF16 GEMM followed by a separate sum rounds once too early.
            # Pad the extra coordinate to keep the contracted axis aligned.
            out_features, in_features = weight.shape
            padding = 32 - in_features % 32
            packed_weights = np.zeros((out_features, in_features + padding), dtype=np.float32)
            packed_weights[:, :in_features] = weight
            packed_weights[:, in_features] = bias
            homogeneous = np.zeros((x.shape[0], padding), dtype=np.float32)
            homogeneous[:, 0] = 1.0
            concat = self.net.add_concatenation([x, self.constant(homogeneous, dtype)])
            concat.axis = 1
            x = concat.get_output(0)
            weight = packed_weights
            bias = None

        # Both operands retain their BF16 storage and rounding. Request
        # FP32 accumulation explicitly before rounding the GEMM result.
        rhs = self.constant(weight, dtype)
        result = self.matmul(self.cast(x, trt.float32), self.cast(rhs, trt.float32), transpose=True)
        if bias is not None:
            result = self.add(result, self.constant(bias.reshape(1, -1)))
        return self.cast(result, dtype)

    def activate(self, tensor, op):
        return self.net.add_activation(self.cast(tensor, trt.float32), op).get_output(0)

    def silu(self, tensor):
        fp32 = self.cast(tensor, trt.float32)
        return self.product(fp32, self.activate(fp32, trt.ActivationType.SIGMOID))

    def layer_norm(self, tensor, width, epsilon, weight=None, bias=None):
        tensor = self.cast(tensor, trt.float32)
        scale = self.constant(np.ones((1, width)) if weight is None else weight.reshape(1, width))
        shift = self.constant(np.zeros((1, width)) if bias is None else bias.reshape(1, width))
        layer = self.net.add_normalization_v2(tensor, scale, shift, 1 << 1)
        layer.epsilon = epsilon
        return layer.get_output(0)

    def rms_norm(self, tensor, weights, epsilon, *, round_before_affine=True):
        tensor = self.cast(tensor, trt.float32)
        # Divide before squaring so BF16 inputs near its maximum exponent
        # do not overflow even when the reduction itself runs in FP32.
        magnitude = self.net.add_unary(tensor, trt.UnaryOperation.ABS).get_output(0)
        peak = self.net.add_reduce(magnitude, trt.ReduceOperation.MAX, 1 << 1, True).get_output(0)
        scale = self.binary(peak, self.scalar(1.0, 2), trt.ElementWiseOperation.MAX)
        scaled = self.binary(tensor, scale, trt.ElementWiseOperation.DIV)
        squared = self.product(scaled, scaled)
        mean = self.net.add_reduce(squared, trt.ReduceOperation.AVG, 1 << 1, True).get_output(0)
        scaled_eps = self.binary(self.scalar(epsilon, 2), scale, trt.ElementWiseOperation.DIV)
        scaled_eps = self.binary(scaled_eps, scale, trt.ElementWiseOperation.DIV)
        root = self.net.add_unary(self.add(mean, scaled_eps), trt.UnaryOperation.SQRT).get_output(0)
        normalized = self.binary(scaled, root, trt.ElementWiseOperation.DIV)
        if round_before_affine:
            normalized = self.cast(normalized, trt.bfloat16)
        multiplier = self.constant(weights.reshape(1, -1), trt.bfloat16)
        return self.cast(
            self.product(self.cast(normalized, trt.float32), self.cast(multiplier, trt.float32)),
            trt.bfloat16,
        )

    def mark(self, tensor, name, dtype=trt.float32):
        output = self.cast(tensor, dtype)
        output.name = name
        self.net.mark_output(output)

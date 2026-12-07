# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CLAP text graph operations."""

import numpy as np
import tensorrt as trt

from . import graph as g


_DUAL_GEMM_KNOB = "peep:match_dual_gemm"


class Graph:
    """One strongly typed network whose matmuls, attention and activations run in
    ``precision`` (fp16 or fp32); the layer norms take their statistics in fp32."""

    def __init__(self, weights, verbose, precision="fp32", quant=None):
        self.logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
        self.builder = trt.Builder(self.logger)
        self.net = self.builder.create_network(
            1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
        )
        self.options = self.builder.create_builder_config()
        self.options.builder_optimization_level = 3
        if precision == "fp32":
            self.options.clear_flag(trt.BuilderFlag.TF32)
        self.dtype = np.float16 if precision == "fp16" else np.float32
        self.trt_dtype = trt.float16 if precision == "fp16" else trt.float32
        self.quant = quant
        if quant is not None:
            # Keep layer names so the plan inspector shows which kernels run.
            self.options.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
            routes = getattr(self.options, "all_build_routes", "")
            if quant.has_fp8_weights and _DUAL_GEMM_KNOB in routes:
                # TensorRT's fused dual-GEMM kernel fails to compile with scalar-scale FP8.
                # The route is set only when this TensorRT build lists the knob.
                self.options.build_route = f"-{_DUAL_GEMM_KNOB}=off"
        self.weights = weights

    def const(self, x, dtype=None):
        x = np.ascontiguousarray(x, dtype=self.dtype if dtype is None else dtype)
        return self.net.add_constant(x.shape, x).get_output(0)

    def cast(self, x, dtype):
        return x if x.dtype == dtype else self.net.add_cast(x, dtype).get_output(0)

    def reshape(self, x, shape):
        layer = self.net.add_shuffle(x)
        layer.reshape_dims = shape
        return layer.get_output(0)

    def add(self, a, b):
        return self.net.add_elementwise(a, b, trt.ElementWiseOperation.SUM).get_output(0)

    def mul(self, a, b):
        return self.net.add_elementwise(a, b, trt.ElementWiseOperation.PROD).get_output(0)

    def linear(self, x, name):
        matmul = self.quant.matmul(name) if self.quant is not None else None
        return g.add_linear(
            self.net,
            x,
            self.weights[name + ".weight"],
            self.weights.get(name + ".bias"),
            dtype=self.dtype,
            matmul=matmul,
        )

    def norm(self, x, name, eps):
        return g.add_layer_norm(
            self.net, x, self.weights[name + ".weight"], self.weights[name + ".bias"], eps
        )

    def attention(self, q, k, v, heads, mask=None):
        qlen, width = q.shape
        klen = k.shape[0]
        dim = width // heads

        def split(x, length):
            layer = self.net.add_shuffle(x)
            layer.reshape_dims = (1, length, heads, dim)
            layer.second_transpose = (0, 2, 1, 3)
            return layer.get_output(0)

        scores = self.net.add_matrix_multiply(
            split(q, qlen), trt.MatrixOperation.NONE, split(k, klen), trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        scores = self.mul(scores, self.const(np.full((1, 1, 1, 1), dim**-0.5)))
        if mask is not None:
            scores = self.add(scores, mask)
        softmax = self.net.add_softmax(scores)
        softmax.axes = 8
        context = self.net.add_matrix_multiply(
            softmax.get_output(0),
            trt.MatrixOperation.NONE,
            split(v, klen),
            trt.MatrixOperation.NONE,
        ).get_output(0)
        layer = self.net.add_shuffle(context)
        layer.first_transpose = (0, 2, 1, 3)
        layer.reshape_dims = (qlen, width)
        return layer.get_output(0)

    def finish(self):
        plan = self.builder.build_serialized_network(self.net, self.options)
        if plan is None:
            raise RuntimeError("CLAP engine build failed")
        return bytes(plan)

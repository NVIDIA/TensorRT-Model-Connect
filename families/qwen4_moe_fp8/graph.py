# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Typed operations for Qwen4 FP8 engine construction."""

import ml_dtypes
import numpy as np
import tensorrt as trt


class Graph:
    def __init__(self, network, checkpoint):
        self.network = network
        self.checkpoint = checkpoint
        self._weights = []

    def constant(self, values, dtype=None):
        values = np.asarray(values, dtype=dtype, order="C")
        self._weights.append(values)
        weight = (
            trt.Weights(trt.bfloat16, values.ctypes.data, values.size)
            if values.dtype == ml_dtypes.bfloat16
            else trt.Weights(values)
        )
        return self.network.add_constant(values.shape, weight).get_output(0)

    def weight(self, name, shape):
        return self.constant(self.checkpoint.tensor(name, np.dtype(ml_dtypes.bfloat16), shape))

    def cast(self, values, dtype):
        return (
            values if values.dtype == dtype else self.network.add_cast(values, dtype).get_output(0)
        )

    def f32(self, values):
        return self.cast(values, trt.float32)

    def bf16(self, values):
        return self.cast(values, trt.bfloat16)

    def round_bf16(self, values):
        """Apply the checkpoint's BF16 rounding while keeping wide values finite."""
        values = self.f32(values)
        limit = self.constant(float(ml_dtypes.finfo(ml_dtypes.bfloat16).max), np.float32)
        outside = self.elt(self.unary(values, "ABS"), limit, "GREATER")
        zero = self.constant(np.zeros((1,) * len(values.shape), dtype=np.float32))
        safe = self.select(outside, zero, values)
        return self.select(outside, values, self.f32(self.bf16(safe)))

    def attention_scores(self, dots, scale):
        dots = self.round_bf16(dots)
        return self.round_bf16(self.elt(dots, self.constant(scale, np.float32), "PROD"))

    def reshape(self, values, shape):
        layer = self.network.add_shuffle(values)
        layer.reshape_dims = shape
        return layer.get_output(0)

    def transpose(self, values, axes):
        layer = self.network.add_shuffle(values)
        layer.first_transpose = axes
        return layer.get_output(0)

    def gather(self, values, indices, axis=0):
        return self.network.add_gather(values, indices, axis).get_output(0)

    def concat(self, values, axis):
        layer = self.network.add_concatenation(values)
        layer.axis = axis
        return layer.get_output(0)

    def elt(self, left, right, op):
        if not left.shape and right.shape:
            left = self.reshape(left, (1,) * len(right.shape))
        elif not right.shape and left.shape:
            right = self.reshape(right, (1,) * len(left.shape))
        return self.network.add_elementwise(
            left, right, getattr(trt.ElementWiseOperation, op)
        ).get_output(0)

    def unary(self, values, op):
        return self.network.add_unary(values, getattr(trt.UnaryOperation, op)).get_output(0)

    def reduce(self, values, op, axis, *, keepdims=False):
        return self.network.add_reduce(
            values, getattr(trt.ReduceOperation, op), 1 << axis, keepdims
        ).get_output(0)

    def select(self, condition, yes, no):
        if not no.shape and yes.shape:
            no = self.reshape(no, (1,) * len(yes.shape))
        return self.network.add_select(condition, yes, no).get_output(0)

    def matmul(self, left, right, *, transpose_right=False):
        mat = trt.MatrixOperation
        return self.network.add_matrix_multiply(
            left, mat.NONE, right, mat.TRANSPOSE if transpose_right else mat.NONE
        ).get_output(0)

    def linear(self, values, name, shape):
        return self.matmul(
            self.f32(values), self.f32(self.weight(name, shape)), transpose_right=True
        )

    def sigmoid(self, values):
        return self.network.add_activation(self.f32(values), trt.ActivationType.SIGMOID).get_output(
            0
        )

    def silu(self, values):
        values = self.f32(values)
        return self.elt(values, self.sigmoid(values), "PROD")

    def _normalize(self, values, eps, axis, *, center):
        values = self.f32(values)
        magnitude = self.reduce(self.unary(values, "ABS"), "MAX", axis, keepdims=True)
        # Pre-scale before squaring so BF16-range inputs stay finite.
        scale = self.elt(magnitude, self.constant(np.sqrt(eps), np.float32), "MAX")
        unit = self.elt(values, scale, "DIV")
        if center:
            unit = self.elt(unit, self.reduce(unit, "AVG", axis, keepdims=True), "SUB")
        variance = self.reduce(self.elt(unit, unit, "PROD"), "AVG", axis, keepdims=True)
        scaled_eps = self.elt(self.constant(np.sqrt(eps), np.float32), scale, "DIV")
        denominator = self.unary(
            self.elt(variance, self.elt(scaled_eps, scaled_eps, "PROD"), "SUM"), "SQRT"
        )
        denominator = self.elt(
            denominator, self.constant(np.finfo(np.float32).tiny, np.float32), "MAX"
        )
        return self.elt(unit, denominator, "DIV")

    def rms(self, values, eps, axis, gamma):
        """Normalize and apply the FP32 affine weight before any BF16 cast."""
        return self.elt(self._normalize(values, eps, axis, center=False), gamma, "PROD")

    def layer_norm(self, values, eps, axis, gamma, bias):
        unit = self._normalize(values, eps, axis, center=True)
        return self.elt(self.elt(unit, gamma, "PROD"), bias, "SUM")

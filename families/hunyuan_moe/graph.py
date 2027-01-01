# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Family-private typed BF16 arithmetic and explicit reference FP32 boundaries."""

import ml_dtypes
import numpy as np
import tensorrt as trt


class Graph:
    def __init__(self, network, weights, fp8=False):
        self.n, self.w = network, weights
        self.storage = []
        self.projection_unit = None
        # quantization="fp8": decoder linears use FP8 weights (W8A16).
        self.fp8 = fp8

    def weight(self, name, dtype=None):
        if name not in self.w:
            raise ValueError(f"hunyuan_moe missing checkpoint tensor {name}")
        value = np.ascontiguousarray(self.w[name], dtype=dtype)
        if not np.isfinite(value).all():
            raise ValueError(f"hunyuan_moe nonfinite checkpoint tensor {name}")
        return value

    def constant(self, value, dtype=None):
        if dtype is None and not isinstance(value, np.ndarray):
            dtype = np.float32
        value = np.ascontiguousarray(np.asarray(value, dtype=dtype))
        if not value.ndim:
            value = value.reshape(1)
        self.storage.append(value)
        if value.dtype == ml_dtypes.bfloat16:
            weights = trt.Weights(trt.bfloat16, value.ctypes.data, value.size)
        else:
            weights = trt.Weights(value)
        return self.n.add_constant(value.shape, weights).get_output(0)

    def cast(self, value, dtype):
        return value if value.dtype == dtype else self.n.add_cast(value, dtype).get_output(0)

    def binary(self, x, y, op):
        if not isinstance(y, trt.ITensor):
            dtype = ml_dtypes.bfloat16 if x.dtype == trt.bfloat16 else np.float32
            y = self.constant(np.full((1,) * len(x.shape), y, dtype=dtype))
        original = x.dtype
        # PyTorch BF16 pointwise kernels compute in FP32 and round each result.
        # Explicit casts retain those boundaries when TensorRT fuses operations.
        if original == trt.bfloat16:
            x, y = self.cast(x, trt.float32), self.cast(y, trt.float32)
        return self.cast(self.n.add_elementwise(x, y, op).get_output(0), original)

    def add(self, x, y):
        return self.binary(x, y, trt.ElementWiseOperation.SUM)

    def mul(self, x, y):
        return self.binary(x, y, trt.ElementWiseOperation.PROD)

    def div(self, x, y):
        return self.binary(x, y, trt.ElementWiseOperation.DIV)

    def reshape(self, x, shape, transpose=None):
        layer = self.n.add_shuffle(x)
        layer.reshape_dims = tuple(shape)
        if transpose is not None:
            layer.second_transpose = tuple(transpose)
        return layer.get_output(0)

    def transpose(self, x, order):
        layer = self.n.add_shuffle(x)
        layer.first_transpose = tuple(order)
        return layer.get_output(0)

    def cat(self, values, axis):
        layer = self.n.add_concatenation(values)
        layer.axis = axis
        return layer.get_output(0)

    def take(self, x, indices, axis):
        return self.n.add_gather(x, self.constant(indices, np.int32), axis).get_output(0)

    def unit(self):
        if self.projection_unit is None:
            self.projection_unit = self.n.add_input("projection_unit", trt.float32, (1, 1, 1))
        return self.projection_unit

    def scalar(self, value):
        value = np.array(value, dtype=np.float32).reshape(())
        self.storage.append(value)
        return self.n.add_constant((), trt.Weights(value)).get_output(0)

    def fp8_linear(self, x, name):
        """FP8 weight, BF16 input; K/V keep the runtime unit input of the BF16 profile."""
        from .quantization import quantize_weight

        codes, scale = quantize_weight(self.weight(name + ".weight", ml_dtypes.bfloat16))
        codes = codes.reshape((1,) * (len(x.shape) - 2) + codes.shape)
        self.storage.append(codes)
        weight = self.n.add_constant(
            codes.shape, trt.Weights(trt.fp8, codes.ctypes.data, codes.size)
        ).get_output(0)
        weight = self.n.add_dequantize(weight, self.scalar(scale), x.dtype).get_output(0)
        value = self.matmul(x, weight, transpose=True)
        if name.endswith((".k_proj", ".v_proj")):
            value = self.cast(self.mul(self.cast(value, trt.float32), self.unit()), x.dtype)
        return value

    def linear(self, x, name):
        from .quantization import is_quantized

        if self.fp8 and is_quantized(name):
            return self.fp8_linear(x, name)
        dtype = ml_dtypes.bfloat16 if x.dtype == trt.bfloat16 else np.float32
        weight = self.weight(name + ".weight", dtype)
        weight = self.constant(weight.reshape((1,) * (len(x.shape) - 2) + weight.shape))
        if x.dtype == trt.bfloat16 and name.endswith((".k_proj", ".v_proj")):
            # Keep the reference K/V accumulator in FP32 before BF16 rounding.
            # The private runtime unit preserves this boundary without expanding
            # the compact checkpoint constants during constant folding.
            weight = self.mul(self.cast(weight, trt.float32), self.unit())
            value = self.matmul(self.cast(x, trt.float32), weight, transpose=True)
            return self.cast(value, trt.bfloat16)
        return self.matmul(x, weight, transpose=True)

    def matmul(self, x, y, transpose=False):
        return self.n.add_matrix_multiply(
            x,
            trt.MatrixOperation.NONE,
            y,
            trt.MatrixOperation.TRANSPOSE if transpose else trt.MatrixOperation.NONE,
        ).get_output(0)

    def rms(self, x, name, eps):
        original = x.dtype
        x = self.cast(x, trt.float32)
        mean = self.n.add_reduce(
            self.mul(x, x),
            trt.ReduceOperation.AVG,
            1 << (len(x.shape) - 1),
            True,
        ).get_output(0)
        root = self.n.add_unary(self.add(mean, eps), trt.UnaryOperation.SQRT).get_output(0)
        inverse = self.div(self.constant(np.ones((1,) * len(x.shape), np.float32)), root)
        x = self.cast(self.mul(x, inverse), original)
        dtype = ml_dtypes.bfloat16 if original == trt.bfloat16 else np.float32
        weight = self.weight(name + ".weight", dtype)
        return self.mul(x, self.constant(weight.reshape((1,) * (len(x.shape) - 1) + (-1,))))

    def silu(self, x):
        original = x.dtype
        x = self.cast(x, trt.float32)
        sigmoid = self.n.add_activation(x, trt.ActivationType.SIGMOID).get_output(0)
        return self.cast(self.mul(x, sigmoid), original)

    def mlp(self, x, name):
        gate = self.silu(self.linear(x, name + ".gate_proj"))
        return self.linear(self.mul(gate, self.linear(x, name + ".up_proj")), name + ".down_proj")

    def output(self, x, name):
        x = self.n.add_identity(x).get_output(0)
        x.name = name
        self.n.mark_output(x)

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Private BF16 boundaries and the checkpoint's block FP8 linear computation."""

import ml_dtypes
import numpy as np
import tensorrt as trt


def fp8_scale_row_indices(rows, scale_rows, rows_per_head=None):
    indices = np.arange(rows)
    if rows % 128 == 0 and scale_rows == rows // 128:
        return indices // 128
    if rows_per_head and rows % rows_per_head == 0:
        blocks_per_head = (rows_per_head + 127) // 128
        if scale_rows == (rows // rows_per_head) * blocks_per_head:
            # Full-attention keys restart the 128-row block grid at each KV head.
            return (indices // rows_per_head) * blocks_per_head + (indices % rows_per_head) // 128
    raise ValueError("mimo_v2_flash invalid block FP8 parameter shape")


class Graph:
    def __init__(self, network, weights):
        self.n, self.w = network, weights
        self.storage = []
        self.parameters = {}

    def weight(self, name, dtype=None):
        if name not in self.w:
            raise ValueError(f"mimo_v2_flash missing checkpoint tensor {name}")
        value = np.ascontiguousarray(self.w[name], dtype=dtype)
        if not np.isfinite(value).all():
            raise ValueError(f"mimo_v2_flash nonfinite checkpoint tensor {name}")
        return value

    def constant(self, value, dtype=None):
        if dtype is None and not isinstance(value, np.ndarray):
            dtype = np.float32
        value = np.ascontiguousarray(np.asarray(value, dtype=dtype))
        if not value.ndim:
            value = value.reshape(1)
        self.storage.append(value)
        if value.dtype in (ml_dtypes.bfloat16, ml_dtypes.float8_e4m3fn):
            dtype = trt.bfloat16 if value.dtype == ml_dtypes.bfloat16 else trt.fp8
            weights = trt.Weights(dtype, value.ctypes.data, value.size)
        else:
            weights = trt.Weights(value)
        return self.n.add_constant(value.shape, weights).get_output(0)

    def cast(self, value, dtype):
        return value if value.dtype == dtype else self.n.add_cast(value, dtype).get_output(0)

    def binary(self, x, y, op):
        if not isinstance(y, trt.ITensor):
            y = self.constant(np.full((1,) * len(x.shape), y, dtype=np.float32))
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

    def linear(self, x, name, *, rows_per_head=None):
        if name + ".weight_scale_inv" in self.w:
            return self.fp8_linear(x, name, rows_per_head=rows_per_head)
        dtype = ml_dtypes.bfloat16 if x.dtype == trt.bfloat16 else np.float32
        weight = self.weight(name + ".weight")
        if weight.dtype == ml_dtypes.float8_e4m3fn:
            raise ValueError(f"mimo_v2_flash missing block FP8 scales for {name}")
        weight = weight.astype(dtype, copy=False)
        weight = self.constant(weight.reshape((1,) * (len(x.shape) - 2) + weight.shape))
        return self.matmul(x, weight, transpose=True)

    def quantized_activation(self, x):
        """Per token and 128 features: E4M3(round(x / max(amax/448, 1e-12)))."""
        width = x.shape[-1]
        if width <= 0 or width % 128:
            raise ValueError("mimo_v2_flash requires complete 128-feature FP8 blocks")
        shape = tuple(x.shape)
        blocks = self.reshape(self.cast(x, trt.float32), shape[:-1] + (width // 128, 128))
        absolute = self.n.add_unary(blocks, trt.UnaryOperation.ABS).get_output(0)
        maximum = self.n.add_reduce(
            absolute, trt.ReduceOperation.MAX, 1 << (len(blocks.shape) - 1), True
        ).get_output(0)
        scale = self.div(maximum, 448)
        divisor = self.binary(scale, 1e-12, trt.ElementWiseOperation.MAX)
        normalized = self.div(blocks, divisor)
        unit = self.constant(np.ones((1,), np.float32))
        quantized = self.n.add_quantize(normalized, unit, trt.fp8).get_output(0)
        values = self.n.add_dequantize(quantized, unit, trt.float32).get_output(0)
        return values, divisor

    def fp8_weight(self, name, indices=None, *, rows_per_head=None):
        """Dequantize compact E4M3 weights in groups of four feature blocks."""
        raw = self.weight(name + ".weight")
        scales = self.weight(name + ".weight_scale_inv", np.float32)
        if raw.dtype != ml_dtypes.float8_e4m3fn or raw.ndim not in (2, 3):
            raise ValueError("mimo_v2_flash requires E4M3 checkpoint weights")
        rows, cols = raw.shape[-2:]
        block_count = cols // 128
        if (
            cols % 128
            or scales.ndim != raw.ndim
            or scales.shape[:-2] != raw.shape[:-2]
            or scales.shape[-1] != block_count
        ):
            raise ValueError("mimo_v2_flash invalid block FP8 parameter shape")
        scale_rows = fp8_scale_row_indices(rows, scales.shape[-2], rows_per_head)
        if np.any(scales <= 0):
            raise ValueError("mimo_v2_flash requires positive block FP8 scales")
        parameter = f"parameter_{len(self.parameters)}"
        self.parameters[parameter] = scales
        scale_input = self.n.add_input(parameter, trt.float32, scales.shape)
        expanded = self.take(scale_input, scale_rows, scales.ndim - 2)
        if indices is not None:
            expanded = self.n.add_gather(expanded, indices, 0).get_output(0)
        unit = self.constant(np.ones(1, dtype=np.float32))
        for start in range(0, block_count, 4):
            end = min(start + 4, block_count)
            chunk = self.constant(raw[..., 128 * start : 128 * end])
            values = self.n.add_dequantize(chunk, unit, trt.float32).get_output(0)
            if indices is not None:
                values = self.n.add_gather(values, indices, 0).get_output(0)
            yield (
                start,
                end,
                values,
                self.take(expanded, np.arange(start, end), len(expanded.shape) - 1),
            )

    def fp8_linear(self, x, name, indices=None, *, rows_per_head=None):
        """Scale each 128-feature dot product before accumulating blocks in order."""
        values, scale = self.quantized_activation(x)
        if indices is None:
            values = self.transpose(values, (0, 2, 1, 3))
            scale = self.transpose(scale, (0, 2, 1, 3))
            axis = 1
        else:
            values = self.transpose(values, (0, 1, 3, 2, 4))
            scale = self.transpose(scale, (0, 1, 3, 2, 4))
            axis = 2

        result = None
        for start, end, weight, weight_scale in self.fp8_weight(
            name, indices, rows_per_head=rows_per_head
        ):
            rows = weight.shape[-2]
            blocks = end - start
            if indices is None:
                weight = self.transpose(self.reshape(weight, (1, rows, blocks, 128)), (0, 2, 1, 3))
                weight_scale = self.reshape(
                    self.transpose(weight_scale, (1, 0)), (1, blocks, 1, rows)
                )
                shape = (1, -1, rows)
            else:
                batch = tuple(weight.shape[:-2])
                weight = self.transpose(
                    self.reshape(weight, batch + (rows, blocks, 128)), (0, 1, 3, 2, 4)
                )
                weight_scale = self.reshape(
                    self.transpose(weight_scale, (0, 1, 3, 2)), batch + (blocks, 1, rows)
                )
                shape = batch + (1, rows)
            selected = np.arange(start, end)
            partial = self.mul(
                self.mul(
                    self.matmul(self.take(values, selected, axis), weight, transpose=True),
                    self.take(scale, selected, axis),
                ),
                weight_scale,
            )
            for block in range(blocks):
                value = self.take(partial, [block], axis)
                result = value if result is None else self.add(result, value)
        return self.cast(self.reshape(result, shape), x.dtype)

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

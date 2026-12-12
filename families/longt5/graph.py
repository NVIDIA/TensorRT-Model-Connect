# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly typed LongT5 graph operations (float32 or bf16 work tensors)."""

import numpy as np
import tensorrt as trt


EW = trt.ElementWiseOperation
MM = trt.MatrixOperation
UNARY = trt.UnaryOperation


# Graph precision -> NumPy and TensorRT types of the work tensors.
WORK_TYPES = {
    "fp32": (np.float32, trt.float32),
    "bf16": (None, trt.bfloat16),
}


class Graph:
    """Graph helpers. Floating-point constants default to the work type of ``precision``;
    the RMS-norm statistics and the engine inputs and outputs stay float32."""

    def __init__(self, network, weights, epsilon, precision="fp32", fp8_scales=None):
        self.network = network
        self.weights = weights
        self.constants = []
        # Module name (``encoder.block.N.layer.M.<attention>.q``, ...) -> static FP8 input
        # scale of the projections that run as FP8 W8A8 (see ``quantization.py``).
        self.fp8_scales = fp8_scales or {}
        self.quantized_inputs = {}
        self.dtype, self.work = WORK_TYPES[precision]
        if self.dtype is None:
            import ml_dtypes

            self.dtype = ml_dtypes.bfloat16
        self.epsilon = self.scalar(epsilon, dtype=np.float32)

    def constant(self, values, dtype=None):
        values = np.ascontiguousarray(values, dtype=self.dtype if dtype is None else dtype)
        self.constants.append(values)
        if values.dtype == self.dtype and self.work == trt.bfloat16:
            weights = trt.Weights(trt.bfloat16, values.ctypes.data, values.size)
            return self.network.add_constant(values.shape, weights).get_output(0)
        return self.network.add_constant(values.shape, values).get_output(0)

    def scalar(self, value, rank=2, dtype=None):
        dtype = self.dtype if dtype is None else dtype
        return self.constant(np.full((1,) * rank, value, dtype=dtype), dtype=dtype)

    def cast(self, value, dtype):
        if value.dtype == dtype:
            return value
        return self.network.add_cast(value, dtype).get_output(0)

    def reshape(self, value, shape, permutation=None):
        layer = self.network.add_shuffle(value)
        layer.reshape_dims = shape
        if permutation is not None:
            layer.second_transpose = permutation
        return layer.get_output(0)

    def gather(self, value, index, axis=0):
        return self.network.add_gather(value, index, axis).get_output(0)

    def binary(self, a, b, op):
        return self.network.add_elementwise(a, b, op).get_output(0)

    def sum(self, a, b):
        return self.binary(a, b, EW.SUM)

    def product(self, a, b):
        return self.binary(a, b, EW.PROD)

    def select(self, condition, yes, no):
        return self.network.add_select(condition, yes, no).get_output(0)

    def matmul(self, a, b, *, transpose_rhs=False):
        return self.network.add_matrix_multiply(
            a, MM.NONE, b, MM.TRANSPOSE if transpose_rhs else MM.NONE
        ).get_output(0)

    def linear(self, value, prefix):
        scale = self.fp8_scales.get(prefix)
        if scale is None:
            weight = self.constant(self.weights[f"{prefix}.weight"])
            return self.matmul(value, weight, transpose_rhs=True)
        return self.matmul(
            self.fp8_input(value, scale), self.fp8_weight(prefix), transpose_rhs=True
        )

    def linear_group(self, value, prefixes):
        """Run sibling projections on ``value``, merging FP8 projections that share
        the same effective activation scale into one per-row FP8 MatMul + slices.

        Preserves exact per-row weight quantization and keeps BF16 (``None``) or
        differently scaled projections unmerged (avoids NVBug 7227492).
        """
        outputs = {}
        fp8_by_scale = {}
        for prefix in prefixes:
            scale = self.fp8_scales.get(prefix)
            if scale is None:
                outputs[prefix] = self.linear(value, prefix)
            else:
                fp8_by_scale.setdefault(scale, []).append(prefix)
        for scale, group in fp8_by_scale.items():
            if len(group) == 1:
                outputs[group[0]] = self.linear(value, group[0])
                continue
            combined = np.concatenate([self.weights[f"{p}.weight"] for p in group], axis=0)
            merged = self.matmul(
                self.fp8_input(value, scale), self._fp8_weight_tensor(combined), transpose_rhs=True
            )
            rows = value.shape[0]
            offset = 0
            for prefix in group:
                width = self.weights[f"{prefix}.weight"].shape[0]
                outputs[prefix] = self.network.add_slice(
                    merged, (0, offset), (rows, width), (1, 1)
                ).get_output(0)
                offset += width
        return [outputs[prefix] for prefix in prefixes]

    def fp8_input(self, value, scale):
        """Quantize -> Dequantize of a GEMM input; projections of one input share it."""
        key = (value.name, scale)
        if key not in self.quantized_inputs:
            factor = self.constant(np.array([scale]), np.float32)
            quantized = self.network.add_quantize(value, factor, trt.DataType.FP8).get_output(0)
            self.quantized_inputs[key] = self.network.add_dequantize(
                quantized, factor, self.work
            ).get_output(0)
        return self.quantized_inputs[key]

    def _fp8_weight_tensor(self, array):
        """FP8 weight with one scale per output row, dequantized to the work type."""
        from .quantization import quantize_fp8_weight

        packed, row_scale = quantize_fp8_weight(array)
        self.constants.append(packed)
        stored = self.network.add_constant(
            packed.shape, trt.Weights(trt.DataType.FP8, packed.ctypes.data, packed.size)
        ).get_output(0)
        dequantize = self.network.add_dequantize(
            stored, self.constant(row_scale, np.float32), self.work
        )
        dequantize.axis = 0
        return dequantize.get_output(0)

    def fp8_weight(self, prefix):
        """FP8 weight with one scale per output row, dequantized to the work type."""
        return self._fp8_weight_tensor(self.weights[f"{prefix}.weight"])

    def concat(self, values, axis):
        layer = self.network.add_concatenation(values)
        layer.axis = axis
        return layer.get_output(0)

    def output(self, value, name):
        value.name = name
        self.network.mark_output(value)

    def rms_norm(self, value, prefix):
        # Statistics in float32, as in the reference's float32 variance.
        value = self.cast(value, trt.float32)
        square = self.product(value, value)
        mean = self.network.add_reduce(square, trt.ReduceOperation.AVG, 1 << 1, True)
        stabilized = self.sum(mean.get_output(0), self.epsilon)
        root = self.network.add_unary(stabilized, UNARY.SQRT).get_output(0)
        unit = self.cast(self.binary(value, root, EW.DIV), self.work)
        weight = self.constant(self.weights[f"{prefix}.weight"][None, :])
        return self.product(unit, weight)

    def gelu(self, value):
        # Multiply by the small coefficient before forming the cubic term.
        cubic = self.product(self.product(value, self.scalar(0.044715)), value)
        polynomial = self.product(value, self.sum(self.scalar(1.0), cubic))
        tanh_input = self.product(polynomial, self.scalar(np.sqrt(2.0 / np.pi)))
        tanh = self.network.add_activation(tanh_input, trt.ActivationType.TANH).get_output(0)
        return self.product(self.product(value, self.scalar(0.5)), self.sum(self.scalar(1.0), tanh))

    def feed_forward(self, hidden, prefix):
        normalized = self.rms_norm(hidden, f"{prefix}.layer_norm")
        dense = f"{prefix}.DenseReluDense"
        wi_0, wi_1 = self.linear_group(normalized, [f"{dense}.wi_0", f"{dense}.wi_1"])
        gates = self.gelu(wi_0)
        gated = self.product(gates, wi_1)
        return self.sum(hidden, self.linear(gated, f"{dense}.wo"))

    def attend(self, queries, keys, values, bias, visible):
        scores = self.sum(self.matmul(queries, keys, transpose_rhs=True), bias)
        # Select a finite score directly so a masked dot product cannot affect Softmax.
        axis = len(scores.shape) - 1
        scores = self.select(visible, scores, self.scalar(-1.0e30, axis + 1))
        probabilities = self.network.add_softmax(scores)
        probabilities.axes = 1 << axis
        return self.matmul(probabilities.get_output(0), values)


def network_builder(verbose):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 1
    options.clear_flag(trt.BuilderFlag.TF32)
    options.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
    return logger, builder, network, options


def serialize(builder, network, options, name):
    plan = builder.build_serialized_network(network, options)
    if plan is None:
        raise RuntimeError(f"TensorRT failed to build the LongT5 {name} engine")
    return bytes(plan)

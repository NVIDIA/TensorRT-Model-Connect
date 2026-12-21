# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly typed TensorRT operations for the T5Gemma equations (FP32 or BF16 work tensors)."""

import numpy as np
import tensorrt as trt

from .geometry import rotary_tables


EW = trt.ElementWiseOperation
MM = trt.MatrixOperation

# Graph precision -> TensorRT type of the work tensors.
WORK_TYPES = {"fp32": trt.float32, "bf16": trt.bfloat16}


class Graph:
    """Graph helpers. Floating-point constants use the work type of ``precision``; the RMS-norm
    statistics, the Softmax, the final logit soft-cap and the engine inputs and outputs stay
    FP32."""

    def __init__(self, network, weights, precision="fp32", fp8_scales=None):
        self.network = network
        self.weights = weights
        # TensorRT borrows NumPy constant buffers until serialization returns.
        self.constants = []
        self.work = WORK_TYPES[precision]
        # Projection stem (``model.encoder.layers.N.self_attn.q_proj``, ...) -> static FP8
        # input scale of the projections that run as FP8 W8A8 (see ``quantization.py``).
        self.fp8_scales = fp8_scales or {}
        self.quantized_inputs = {}

    def constant(self, value, dtype=np.float32):
        """A constant; FP32 values become work-type constants unless ``dtype`` is ``None``
        (always FP32)."""
        if dtype is None:
            dtype = np.float32
        elif dtype is np.float32 and self.work == trt.bfloat16:
            import ml_dtypes

            array = np.ascontiguousarray(value, dtype=ml_dtypes.bfloat16)
            self.constants.append(array)
            weights = trt.Weights(trt.bfloat16, array.ctypes.data, array.size)
            return self.network.add_constant(array.shape, weights).get_output(0)
        array = np.ascontiguousarray(value, dtype=dtype)
        self.constants.append(array)
        return self.network.add_constant(array.shape, array).get_output(0)

    def scalar(self, value, rank=2, dtype=np.float32):
        return self.constant(np.full((1,) * rank, value, dtype=dtype), dtype=dtype)

    def cast(self, value, dtype):
        if value.dtype == dtype:
            return value
        return self.network.add_cast(value, dtype).get_output(0)

    def binary(self, left, right, op):
        return self.network.add_elementwise(left, right, op).get_output(0)

    def add(self, left, right):
        return self.binary(left, right, EW.SUM)

    def multiply(self, left, right):
        return self.binary(left, right, EW.PROD)

    def reshape(self, value, shape, *, before=None, after=None):
        layer = self.network.add_shuffle(value)
        if before is not None:
            layer.first_transpose = before
        layer.reshape_dims = shape
        if after is not None:
            layer.second_transpose = after
        return layer.get_output(0)

    def gather(self, values, index, axis=0):
        return self.network.add_gather(values, index, axis).get_output(0)

    def matmul(self, left, right, *, transpose=False):
        rhs_op = MM.TRANSPOSE if transpose else MM.NONE
        return self.network.add_matrix_multiply(left, MM.NONE, right, rhs_op).get_output(0)

    def weight(self, name):
        return self.weights[name].get_tensor(name).float().numpy()

    def linear(self, value, stem):
        return self.linear_group(value, [stem])[0]

    def linear_group(self, value, stems):
        """Projections of one input. FP8 projections with the same input scale run as one
        per-row FP8 MatMul followed by slices: TensorRT 11.5 fails to build sibling FP8
        MatMuls that share one Quantize/Dequantize input and have per-row weight scales."""
        outputs = {}
        fp8_groups = {}
        for stem in stems:
            scale = self.fp8_scales.get(stem)
            if scale is None:
                weight = self.constant(self.weight(f"{stem}.weight"))
                outputs[stem] = self.matmul(value, weight, transpose=True)
            else:
                fp8_groups.setdefault(scale, []).append(stem)
        for scale, group in fp8_groups.items():
            matrices = [self.weight(f"{stem}.weight") for stem in group]
            merged = self.matmul(
                self.fp8_input(value, scale),
                self.fp8_weight(np.concatenate(matrices, axis=0)),
                transpose=True,
            )
            if len(group) == 1:
                outputs[group[0]] = merged
                continue
            rows, offset = merged.shape[0], 0
            for stem, matrix in zip(group, matrices):
                width = matrix.shape[0]
                outputs[stem] = self.network.add_slice(
                    merged, (0, offset), (rows, width), (1, 1)
                ).get_output(0)
                offset += width
        return [outputs[stem] for stem in stems]

    def fp8_input(self, value, scale):
        """Quantize -> Dequantize of a GEMM input with its static per-tensor scale."""
        key = (value.name, scale)
        if key not in self.quantized_inputs:
            factor = self.constant(np.array([scale]), None)
            quantized = self.network.add_quantize(value, factor, trt.DataType.FP8).get_output(0)
            self.quantized_inputs[key] = self.network.add_dequantize(
                quantized, factor, self.work
            ).get_output(0)
        return self.quantized_inputs[key]

    def fp8_weight(self, matrix):
        """FP8 weight ``[out, in]`` with one scale per output row, dequantized to the work
        type."""
        from .quantization import quantize_fp8_weight

        packed, row_scale = quantize_fp8_weight(matrix)
        self.constants.append(packed)
        stored = self.network.add_constant(
            packed.shape, trt.Weights(trt.DataType.FP8, packed.ctypes.data, packed.size)
        ).get_output(0)
        dequantize = self.network.add_dequantize(stored, self.constant(row_scale, None), self.work)
        dequantize.axis = 0
        return dequantize.get_output(0)

    def output(self, value, name):
        value = self.cast(value, trt.float32)
        value.name = name
        self.network.mark_output(value)

    def tanh(self, value):
        return self.network.add_activation(value, trt.ActivationType.TANH).get_output(0)

    def softcap(self, value, cap):
        if cap is None:
            return value
        rank = len(value.shape)
        dtype = np.float32 if value.dtype == self.work else None
        divisor = self.scalar(cap, rank, dtype)
        scaled = self.binary(value, divisor, EW.DIV)
        return self.multiply(self.tanh(scaled), divisor)

    def rms_norm(self, value, prefix, epsilon):
        # Statistics and the (1 + weight) product in FP32, as in the reference.
        value = self.cast(value, trt.float32)
        square = self.multiply(value, value)
        mean = self.network.add_reduce(square, trt.ReduceOperation.AVG, 1 << 1, True).get_output(0)
        variance = self.add(mean, self.scalar(epsilon, dtype=None))
        root = self.network.add_unary(variance, trt.UnaryOperation.SQRT).get_output(0)
        unit = self.binary(value, root, EW.DIV)
        weight = self.constant(1.0 + self.weight(f"{prefix}.weight")[None, :], None)
        return self.cast(self.multiply(unit, weight), self.work)

    def gelu(self, value):
        cubic_factor = self.multiply(self.multiply(value, self.scalar(0.044715)), value)
        polynomial = self.multiply(value, self.add(self.scalar(1.0), cubic_factor))
        tanh = self.tanh(self.multiply(polynomial, self.scalar(np.sqrt(2.0 / np.pi))))
        return self.multiply(
            self.multiply(value, self.scalar(0.5)), self.add(self.scalar(1.0), tanh)
        )

    def feed_forward(self, value, prefix):
        gate, up = self.linear_group(value, [f"{prefix}.gate_proj", f"{prefix}.up_proj"])
        return self.linear(self.multiply(self.gelu(gate), up), f"{prefix}.down_proj")

    def rotate(self, value, head_dim, position_embeddings):
        cos, sin = position_embeddings
        rows, width = tuple(value.shape)
        heads = width // head_dim
        half = head_dim // 2
        shaped = self.reshape(value, (rows, heads, head_dim))
        lower = self.network.add_slice(shaped, (0, 0, 0), (rows, heads, half), (1, 1, 1))
        upper = self.network.add_slice(shaped, (0, 0, half), (rows, heads, half), (1, 1, 1))
        neg = self.network.add_unary(upper.get_output(0), trt.UnaryOperation.NEG).get_output(0)
        parts = self.network.add_concatenation([neg, lower.get_output(0)])
        parts.axis = 2
        rotated = self.add(self.multiply(shaped, cos), self.multiply(parts.get_output(0), sin))
        return self.reshape(rotated, (rows, width))

    def position_embeddings(self, module, capacity, position=None):
        result = []
        for array in rotary_tables(capacity, module.head_dim, module.theta):
            table = self.constant(array[:, None, :])
            result.append(table if position is None else self.gather(table, position))
        return tuple(result)

    def attention(self, module, query, key, value, visible):
        query_len, key_len = query.shape[0], key.shape[0]
        groups = module.heads // module.kv_heads
        dims = (module.kv_heads, module.head_dim)
        query = self.reshape(query, (query_len, dims[0], groups, dims[1]), after=(1, 2, 0, 3))
        key = self.reshape(key, (key_len, dims[0], 1, dims[1]), after=(1, 2, 0, 3))
        value = self.reshape(value, (key_len, dims[0], 1, dims[1]), after=(1, 2, 0, 3))
        scores = self.multiply(
            self.matmul(query, key, transpose=True), self.scalar(module.scale, 4)
        )
        scores = self.cast(self.softcap(scores, module.attention_cap), trt.float32)
        scores = self.network.add_select(
            visible, scores, self.scalar(np.finfo(np.float32).min, 4, None)
        ).get_output(0)
        softmax = self.network.add_softmax(scores)
        softmax.axes = 1 << 3
        context = self.matmul(self.cast(softmax.get_output(0), self.work), value)
        return self.reshape(
            context, (query_len, module.heads * module.head_dim), before=(2, 0, 1, 3)
        )


def network_builder(verbose, *, quantized=False):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 1
    options.clear_flag(trt.BuilderFlag.TF32)
    options.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
    if quantized:
        # Quantized plans keep per-layer details, so the FP8 lowering can be inspected.
        options.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    return logger, builder, network, options

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly typed Persimmon decoder and Fuyu patch embedding."""

import numpy as np
import tensorrt as trt

from .checkpoint import BF16

PREFILL_ROWS = 128
OP = trt.ElementWiseOperation
FP32 = trt.float32


class Graph:
    def __init__(self, verbose=False, quant=None, observer=None):
        self.quant = quant
        self.observer = observer
        self.logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
        self.builder = trt.Builder(self.logger)
        self.net = self.builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
        self.config = self.builder.create_builder_config()
        self.config.builder_optimization_level = 3
        self.config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
        self.config.clear_flag(trt.BuilderFlag.TF32)
        self.profile = self.builder.create_optimization_profile()
        self.storage = []

    def const(self, data):
        array = np.asarray(data, order="C")
        self.storage.append(array)
        if array.dtype == BF16:
            data = trt.Weights(trt.bfloat16, array.ctypes.data, array.size)
        else:
            data = trt.Weights(array)
        return self.net.add_constant(array.shape, data).get_output(0)

    def scalar(self, number, rank):
        return self.const(np.full((1,) * rank, number, dtype=np.float32))

    def cast(self, value, dtype=FP32):
        return value if value.dtype == dtype else self.net.add_cast(value, dtype).get_output(0)

    def elt(self, x, y, op):
        return self.net.add_elementwise(x, y, op).get_output(0)

    def add(self, x, y):
        return self.elt(x, y, OP.SUM)

    def mul(self, x, y):
        return self.elt(x, y, OP.PROD)

    def permute(self, value, shape, permutation=None, *, before=False):
        layer = self.net.add_shuffle(value)
        if permutation is not None and before:
            layer.first_transpose = permutation
        layer.reshape_dims = shape
        if permutation is not None and not before:
            layer.second_transpose = permutation
        return layer.get_output(0)

    def gather(self, value, indexes, axis):
        return self.net.add_gather(value, indexes, axis).get_output(0)

    def join(self, values, axis):
        layer = self.net.add_concatenation(values)
        layer.axis = axis
        return layer.get_output(0)

    def matmul(self, left, right, transpose=False):
        matrix = trt.MatrixOperation
        return self.net.add_matrix_multiply(
            left, matrix.NONE, right, matrix.TRANSPOSE if transpose else matrix.NONE
        ).get_output(0)

    def affine(self, value, weights, prefix, *, dtype=trt.bfloat16, bias=True):
        name = prefix.removeprefix("language_model.model.")
        if self.observer is not None:
            self.observer.observe(self, name, value)
        if self.quant is not None and self.quant.quantized(name):
            # FP8 GEMM; its output is cast to ``dtype`` before the bias.
            product = self.quant.linear(self.net, value, weights[prefix + ".weight"], name)
            product = self.cast(product, dtype)
        else:
            weight = self.cast(self.const(weights[prefix + ".weight"]), dtype)
            product = self.matmul(self.cast(value, dtype), weight, transpose=True)
        if bias:
            offset = self.cast(self.const(weights[prefix + ".bias"][None, :]), dtype)
            product = self.add(product, offset)
        return product

    def layer_norm(self, value, scale, bias, eps):
        x = self.cast(value)
        rank = len(value.shape)
        axis = 1 << (rank - 1)
        # Scale before centering so summing finite BF16 values or squaring
        # their deviations cannot overflow the reduction.
        absolute = self.net.add_unary(x, trt.UnaryOperation.ABS).get_output(0)
        magnitude = self.net.add_reduce(absolute, trt.ReduceOperation.MAX, axis, True).get_output(0)
        magnitude = self.elt(magnitude, self.scalar(1.0, rank), OP.MAX)
        scaled = self.elt(x, magnitude, OP.DIV)
        mean = self.net.add_reduce(scaled, trt.ReduceOperation.AVG, axis, True).get_output(0)
        centered = self.elt(scaled, mean, OP.SUB)
        variance = self.net.add_reduce(
            self.mul(centered, centered), trt.ReduceOperation.AVG, axis, True
        ).get_output(0)
        # A zero centered row must still produce bias when the scaled epsilon
        # is smaller than float32 can represent.
        epsilon = self.elt(self.scalar(eps ** 0.5, rank), magnitude, OP.DIV)
        denominator = self.net.add_unary(
            self.add(variance, self.mul(epsilon, epsilon)), trt.UnaryOperation.SQRT
        ).get_output(0)
        zero = self.elt(denominator, self.scalar(0, rank), OP.EQUAL)
        denominator = self.net.add_select(zero, self.scalar(1, rank), denominator).get_output(0)
        normalized = self.elt(centered, denominator, OP.DIV)
        return self.add(self.mul(normalized, scale), bias)

    def squared_relu(self, value):
        positive = self.net.add_activation(self.cast(value), trt.ActivationType.RELU).get_output(0)
        return self.mul(positive, positive)

    def attention(self, query, key, value, mask, head_width):
        scaled_query = self.mul(self.cast(query), self.scalar(head_width ** -0.5, 3))
        scores = self.matmul(scaled_query, self.cast(key), transpose=True)
        masked = self.net.add_select(mask, scores, self.scalar(-np.inf, 3)).get_output(0)
        probability = self.net.add_softmax(masked)
        probability.axes = 1 << 2
        return self.matmul(probability.get_output(0), self.cast(value))

    def input(self, name, dtype, declared, minimum, optimal, maximum):
        self.profile.set_shape(name, minimum, optimal, maximum)
        return self.net.add_input(name, dtype, declared)

    def output(self, tensor, name):
        tensor.name = name
        self.net.mark_output(tensor)

    def build(self):
        self.config.add_optimization_profile(self.profile)
        plan = self.builder.build_serialized_network(self.net, self.config)
        if plan is None:
            raise RuntimeError("Fuyu TensorRT network serialization failed")
        return plan


def build_engine(config, weights, capacity, *, verbose=False, quant=None, observer=None):
    """``quant`` (a ``quantization.QuantContext``) makes the projections it lists FP8;
    ``observer`` (a ``quantization.Observer``) adds the calibration outputs."""
    g = Graph(verbose, quant, observer)
    if quant is not None:
        quant.configure(g.config)
    width, heads, head_dim = config.width, config.heads, config.head_dim
    rotary = config.rotary_width
    maximum = min(capacity, PREFILL_ROWS)
    optimum = min(maximum, 32)

    def rows(name, dtype, following=()):
        return g.input(name, dtype, (-1, *following), (1, *following),
                       (optimum, *following), (maximum, *following))

    ids = rows("input_ids", trt.int32)
    patches = rows("patch_values", FP32, (config.patch_values,))
    is_patch = rows("is_patch", trt.int32, (1,))
    is_patch = g.elt(is_patch, g.const(np.zeros((1, 1), dtype=np.int32)), OP.GREATER)
    cos = g.permute(rows("rope_cos", FP32, (rotary,)), (1, -1, rotary))
    sin = g.permute(rows("rope_sin", FP32, (rotary,)), (1, -1, rotary))
    mask = g.input("causal_mask", trt.int32, (1, -1, -1), (1, 1, capacity + 1),
                   (1, optimum, capacity + optimum), (1, maximum, capacity + maximum))

    mask = g.elt(mask, g.const(np.zeros((1, 1, 1), dtype=np.int32)), OP.GREATER)

    text = "language_model.model."
    embedded = g.gather(g.const(weights[text + "embed_tokens.weight"]), ids, 0)
    visual = g.affine(patches, weights, "vision_embed_tokens")
    x = g.net.add_select(is_patch, visual, embedded).get_output(0)
    rotate = g.const(np.r_[np.arange(rotary // 2, rotary), np.arange(rotary // 2)].astype(np.int32))
    keep = g.const(np.arange(rotary, dtype=np.int32))
    signs = g.const(np.repeat(np.array([-1, 1], dtype=np.float32), rotary // 2).reshape(1, 1, rotary))
    tail = g.const(np.arange(rotary, head_dim, dtype=np.int32)) if rotary < head_dim else None
    split = [g.const(np.array([i], dtype=np.int32)) for i in range(3)]

    def apply_rope(value):
        value = g.permute(value, (-1, heads, head_dim), (1, 0, 2))
        first = g.gather(value, keep, 2)
        rotated = g.mul(g.gather(first, rotate, 2), signs)
        result = g.add(g.mul(first, cos), g.mul(rotated, sin))
        return g.join([result, g.gather(value, tail, 2)], 2) if tail is not None else result

    def norm(value, prefix):
        broadcast = (1,) * (len(value.shape) - 1) + (-1,)
        scale = weights[prefix + ".weight"].astype(np.float32).reshape(broadcast)
        bias = weights[prefix + ".bias"].astype(np.float32).reshape(broadcast)
        return g.layer_norm(value, g.const(scale), g.const(bias), config.eps)

    def residual(left, right):
        return g.cast(g.add(g.cast(left), g.cast(right)), trt.bfloat16)

    for layer in range(config.layers):
        prefix = f"{text}layers.{layer}."
        attn = prefix + "self_attn."
        qkv = g.affine(norm(x, prefix + "input_layernorm"), weights, attn + "query_key_value")
        qkv = g.permute(qkv, (-1, heads, 3, head_dim))
        q, k, v = [
            g.permute(g.gather(qkv, index, 2), (-1, heads, head_dim))
            for index in split
        ]
        q = apply_rope(norm(q, attn + "q_layernorm"))
        k = g.cast(apply_rope(norm(k, attn + "k_layernorm")), trt.bfloat16)
        v = g.permute(v, (-1, heads, head_dim), (1, 0, 2))
        cached = []
        for name, value in (("k", k), ("v", v)):
            past = g.net.add_input(f"cache_{name}_{layer}", trt.bfloat16, (heads, capacity, head_dim))
            cached.append(g.join([past, value], 1))
            g.output(value, f"present_{name}_{layer}")
        mixed = g.attention(q, *cached, mask, head_dim)
        mixed = g.permute(mixed, (-1, width), (1, 0, 2), before=True)
        x = residual(x, g.affine(mixed, weights, attn + "dense"))

        normalized = norm(x, prefix + "post_attention_layernorm")
        # BF16 GEMMs; the squared ReLU and the residual sum stay FP32.
        widened = g.affine(normalized, weights, prefix + "mlp.dense_h_to_4h")
        activated = g.squared_relu(widened)
        x = residual(x, g.affine(activated, weights, prefix + "mlp.dense_4h_to_h"))

    # The native Task only samples the final position of each launch.
    shape = g.net.add_shape(x).get_output(0)
    length = g.net.add_slice(shape, (0,), (1,), (1,)).get_output(0)
    index = g.elt(length, g.const(np.ones(1, dtype=np.int64)), OP.SUB)
    last = g.gather(x, g.cast(index, trt.int32), 0)
    logits = g.affine(norm(last, text + "final_layernorm"), weights, "language_model.lm_head",
                      dtype=FP32, bias=False)
    g.output(logits, "logits")
    return g.build()

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One causal Griffin step with explicit convolution, recurrent, and KV state."""

from __future__ import annotations

import numpy as np
import tensorrt as trt
import torch

from .config import GemmaConfig


Op = trt.ElementWiseOperation
Unary = trt.UnaryOperation
Mat = trt.MatrixOperation


class StepGraph:
    def __init__(self, network, config: GemmaConfig, weights: dict, capacity: int, quant=None):
        self.network = network
        self.quant = quant
        self.config = config
        self.weights = weights
        self.capacity = capacity
        self.constants = []

    def constant(self, value, dtype=np.float32):
        data = np.ascontiguousarray(value, dtype=dtype)
        self.constants.append(data)
        return self.network.add_constant(data.shape, trt.Weights(data)).get_output(0)

    def scalar(self, value, rank):
        return self.constant(np.full((1,) * rank, value, dtype=np.float32))

    def weight(self, name, shape=None):
        tensor = self.weights[name]
        # Preserve the checkpoint's BF16 payload and keep it live through serialization.
        data = tensor.view(dtype=torch.int16).numpy()
        if shape is not None:
            data = data.reshape(shape)
        self.constants.append(data)
        weights = trt.Weights(trt.bfloat16, data.ctypes.data, data.size)
        return self.network.add_constant(data.shape, weights).get_output(0)

    def ew(self, left, right, op):
        return self.network.add_elementwise(left, right, op).get_output(0)

    def unary(self, value, op):
        return self.network.add_unary(value, op).get_output(0)

    def cast(self, value, dtype):
        return value if value.dtype == dtype else self.network.add_cast(value, dtype).get_output(0)

    def reshape(self, value, shape):
        layer = self.network.add_shuffle(value)
        layer.reshape_dims = shape
        return layer.get_output(0)

    def concat(self, values, axis):
        layer = self.network.add_concatenation(values)
        layer.axis = axis
        return layer.get_output(0)

    def slice(self, value, axis, start, count):
        shape = list(value.shape)
        starts = [0] * len(shape)
        starts[axis] = start
        shape[axis] = count
        return self.network.add_slice(value, starts, shape, [1] * len(shape)).get_output(0)

    def reduce(self, value, axis, op):
        return self.network.add_reduce(value, op, 1 << axis, True).get_output(0)

    def mm(self, left, right, transpose=False):
        flag = Mat.TRANSPOSE if transpose else Mat.NONE
        return self.network.add_matrix_multiply(left, Mat.NONE, right, flag).get_output(0)

    def select(self, condition, yes, no):
        return self.network.add_select(condition, yes, no).get_output(0)

    def scale(self, value, factor):
        return self.ew(value, self.scalar(factor, len(value.shape)), Op.PROD)

    def linear(self, value, name, *, bias=True):
        """``value @ W.T (+ b)``; FP8 when ``quant`` lists projection ``name``."""
        key = name.removeprefix("model.")
        if self.quant is not None and self.quant.quantized(key):
            product = self.quant.linear(self.network, value, self.weights[name + ".weight"], key)
        else:
            product = self.mm(value, self.weight(name + ".weight"), transpose=True)
        if bias:
            fp32 = self.cast(product, trt.float32)
            bias_tensor = self.cast(
                self.weight(name + ".bias", (1, product.shape[-1])), trt.float32
            )
            product = self.cast(self.ew(fp32, bias_tensor, Op.SUM), value.dtype)
        return product

    def rms(self, value, name):
        fp32 = self.cast(value, trt.float32)
        peak = self.reduce(self.unary(fp32, Unary.ABS), 1, trt.ReduceOperation.MAX)
        scale = self.ew(peak, self.scalar(1, 2), Op.MAX)
        normalized = self.ew(fp32, scale, Op.DIV)
        square = self.ew(normalized, normalized, Op.PROD)
        mean = self.reduce(square, 1, trt.ReduceOperation.AVG)
        eps = self.ew(self.ew(self.scalar(self.config.eps, 2), scale, Op.DIV), scale, Op.DIV)
        inverse_rms = self.unary(self.ew(mean, eps, Op.SUM), Unary.SQRT)
        unit = self.ew(normalized, inverse_rms, Op.DIV)
        weight = self.cast(self.weight(name, (1, self.config.hidden)), trt.float32)
        gain = self.ew(weight, self.scalar(1, 2), Op.SUM)
        return self.cast(self.ew(unit, gain, Op.PROD), value.dtype)

    def gelu(self, value):
        fp32 = self.cast(value, trt.float32)
        layer = self.network.add_activation(fp32, trt.ActivationType.GELU_TANH)
        return layer.get_output(0)

    def sigmoid(self, value):
        return self.network.add_activation(value, trt.ActivationType.SIGMOID).get_output(0)

    def output(self, value, name):
        value.name = name
        self.network.mark_output(value)

    def gate(self, value, prefix):
        cfg = self.config
        grouped = self.reshape(value, (cfg.query_heads, 1, cfg.head_dim))
        weight = self.cast(self.weight(prefix + "_weight"), trt.float32)
        bias = self.cast(
            self.weight(prefix + "_bias", (cfg.query_heads, 1, cfg.head_dim)), trt.float32
        )
        gate = self.sigmoid(self.ew(self.mm(grouped, weight), bias, Op.SUM))
        return self.reshape(gate, (1, cfg.hidden))

    def recurrence(self, value, old, initial, prefix):
        input_gate = self.gate(value, prefix + ".input_gate")
        recurrent_gate = self.gate(value, prefix + ".recurrent_gate")
        values = self.weights[prefix + ".recurrent_param"].float().numpy()
        softplus = self.constant(np.logaddexp(0, values).reshape(1, -1))
        log_decay = self.scale(self.ew(recurrent_gate, softplus, Op.PROD), -8)
        decay = self.unary(log_decay, Unary.EXP)
        progress = self.decay_complement(self.scale(log_decay, 2))
        gain = self.select(initial, self.scalar(1, 2), self.unary(progress, Unary.SQRT))
        gated = self.ew(self.ew(value, input_gate, Op.PROD), gain, Op.PROD)
        carried = self.select(initial, self.scalar(0, 2), self.ew(decay, old, Op.PROD))
        return self.ew(gated, carried, Op.SUM)

    def decay_complement(self, log_value):
        """Compute -expm1 with a local series where direct subtraction loses precision."""
        one = self.scalar(1, 2)
        regular = self.ew(one, self.unary(log_value, Unary.EXP), Op.SUB)
        polynomial = self.ew(
            one,
            self.scale(log_value, 1 / 3),
            Op.SUM,
        )
        polynomial = self.ew(one, self.scale(self.ew(log_value, polynomial, Op.PROD), 0.5), Op.SUM)
        small = self.scale(self.ew(log_value, polynomial, Op.PROD), -1)
        near_zero = self.ew(log_value, self.scalar(-0.01, 2), Op.GREATER)
        return self.select(near_zero, small, regular)

    def convolution(self, current, history, prefix):
        cfg = self.config
        rows = self.concat([history, current], 0)
        new_history = self.slice(rows, 0, 1, cfg.conv_width - 1)
        taps = self.weight(prefix + ".weight", (cfg.hidden, cfg.conv_width))
        permutation = self.network.add_shuffle(taps)
        permutation.first_transpose = (1, 0)
        taps = self.cast(permutation.get_output(0), trt.float32)
        products = self.ew(self.cast(rows, trt.float32), taps, Op.PROD)
        summed = self.reduce(products, 0, trt.ReduceOperation.SUM)
        bias = self.cast(self.weight(prefix + ".bias", (1, cfg.hidden)), trt.float32)
        return self.ew(summed, bias, Op.SUM), new_history

    def recurrent_block(self, value, position, prefix, layer):
        cfg = self.config
        conv = self.network.add_input(
            f"conv_{layer}", trt.bfloat16, (cfg.conv_width - 1, cfg.hidden)
        )
        old = self.network.add_input(f"rnn_{layer}", trt.float32, (1, cfg.hidden))
        initial = self.ew(self.reshape(position, (1, 1)), self.constant([[0]], np.int32), Op.EQUAL)
        x = self.linear(value, prefix + ".linear_x")
        convolved, history = self.convolution(x, conv, prefix + ".conv_1d")
        state = self.recurrence(convolved, old, initial, prefix + ".rg_lru")
        y = self.gelu(self.linear(value, prefix + ".linear_y"))
        self.output(history, f"next_conv_{layer}")
        self.output(state, f"next_rnn_{layer}")
        combined = self.cast(self.ew(state, y, Op.PROD), trt.bfloat16)
        return self.linear(combined, prefix + ".linear_out")

    def rope_tables(self, position):
        cfg = self.config
        inverse_freq = cfg.theta ** (
            -np.arange(0, cfg.rotary_width, 2, dtype=np.float32) / cfg.rotary_width
        )
        angle = np.arange(self.capacity, dtype=np.float32)[:, None] * inverse_freq[None, :]
        angle = np.concatenate([angle, angle], axis=1)
        return tuple(
            self.network.add_gather(self.constant(fn(angle)), position, 0).get_output(0)
            for fn in (np.cos, np.sin)
        )

    def rotate(self, value, cos, sin):
        width = self.config.rotary_width
        fp32 = self.cast(self.slice(value, 1, 0, width), trt.float32)
        left = self.slice(fp32, 1, 0, width // 2)
        right = self.slice(fp32, 1, width // 2, width // 2)
        swapped = self.concat([self.unary(right, Unary.NEG), left], 1)
        rotated = self.ew(self.ew(fp32, cos, Op.PROD), self.ew(swapped, sin, Op.PROD), Op.SUM)
        passthrough = self.slice(value, 1, width, self.config.head_dim - width)
        return self.concat([self.cast(rotated, trt.bfloat16), passthrough], 1)

    def attention(self, value, position, cos, sin, prefix, layer):
        cfg = self.config
        window = min(cfg.window, self.capacity)
        cache_shape = (cfg.kv_heads, window, cfg.head_dim)
        key_cache = self.network.add_input(f"key_{layer}", trt.bfloat16, cache_shape)
        value_cache = self.network.add_input(f"value_{layer}", trt.bfloat16, cache_shape)
        q = self.reshape(
            self.linear(value, prefix + ".q_proj", bias=False), (cfg.query_heads, cfg.head_dim)
        )
        k = self.reshape(
            self.linear(value, prefix + ".k_proj", bias=False), (cfg.kv_heads, cfg.head_dim)
        )
        v = self.reshape(
            self.linear(value, prefix + ".v_proj", bias=False), (cfg.kv_heads, 1, cfg.head_dim)
        )
        q = self.rotate(q, cos, sin)
        k = self.reshape(self.rotate(k, cos, sin), (cfg.kv_heads, 1, cfg.head_dim))
        slots = self.constant(np.arange(window, dtype=np.int32).reshape(1, window, 1), np.int32)
        pos = self.reshape(position, (1, 1, 1))
        size = self.constant([[[window]]], np.int32)
        quotient = self.ew(pos, size, Op.FLOOR_DIV)
        slot = self.ew(pos, self.ew(quotient, size, Op.PROD), Op.SUB)
        write = self.ew(slots, slot, Op.EQUAL)
        k = self.select(write, k, key_cache)
        v = self.select(write, v, value_cache)
        self.output(k, f"next_key_{layer}")
        self.output(v, f"next_value_{layer}")

        groups = cfg.query_heads // cfg.kv_heads
        q = self.reshape(self.cast(q, trt.float32), (cfg.kv_heads, groups, cfg.head_dim))
        q = self.scale(q, cfg.head_dim**-0.5)
        scores = self.mm(q, self.cast(k, trt.float32), transpose=True)
        valid = self.reshape(self.ew(slots, pos, Op.LESS), (1, 1, window))
        written = self.reshape(write, (1, 1, window))
        valid = self.ew(valid, written, Op.OR)
        scores = self.select(valid, scores, self.scalar(-np.inf, 3))
        softmax = self.network.add_softmax(scores)
        softmax.axes = 1 << 2
        weighted = self.mm(softmax.get_output(0), self.cast(v, trt.float32))
        return self.linear(
            self.cast(self.reshape(weighted, (1, cfg.hidden)), trt.bfloat16), prefix + ".o_proj"
        )

    def mlp(self, value, prefix):
        gate = self.gelu(self.linear(value, prefix + ".gate_proj"))
        up = self.cast(self.linear(value, prefix + ".up_proj"), trt.float32)
        hidden = self.cast(self.ew(gate, up, Op.PROD), trt.bfloat16)
        return self.linear(hidden, prefix + ".down_proj")

    def build(self):
        cfg = self.config
        token = self.network.add_input("token", trt.int32, (1,))
        position = self.network.add_input("position", trt.int32, (1,))
        table = self.weight("model.embed_tokens.weight")
        value = self.network.add_gather(table, token, 0).get_output(0)
        # Transformers stores the square-root normalizer as a BF16 scalar.
        scale = self.cast(self.scalar(cfg.hidden**0.5, 2), trt.bfloat16)
        value = self.ew(value, scale, Op.PROD)
        cos, sin = self.rope_tables(position)
        for layer, block in enumerate(cfg.blocks):
            prefix = f"model.layers.{layer}"
            normalized = self.rms(value, prefix + ".temporal_pre_norm.weight")
            if block == "attention":
                temporal = self.attention(
                    normalized, position, cos, sin, prefix + ".temporal_block", layer
                )
            else:
                temporal = self.recurrent_block(
                    normalized, position, prefix + ".temporal_block", layer
                )
            residual = self.ew(value, temporal, Op.SUM)
            normalized = self.rms(residual, prefix + ".channel_pre_norm.weight")
            value = self.ew(residual, self.mlp(normalized, prefix + ".mlp_block"), Op.SUM)

        value = self.rms(value, "model.final_norm.weight")
        logits = self.cast(self.mm(value, table, transpose=True), trt.float32)
        scaled = self.scale(logits, 1 / cfg.soft_cap)
        capped = self.network.add_activation(scaled, trt.ActivationType.TANH).get_output(0)
        self.output(self.scale(capped, cfg.soft_cap), "logits")

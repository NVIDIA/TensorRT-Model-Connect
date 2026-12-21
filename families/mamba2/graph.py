# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly typed graph for the Mamba-2 state update and language head."""

import math

import numpy as np
import tensorrt as trt

EW = trt.ElementWiseOperation
MM = trt.MatrixOperation
REDUCE = trt.ReduceOperation
UNARY = trt.UnaryOperation


class DecoderGraph:
    def __init__(self, network, config, weights):
        self.net = network
        self.cfg = config
        self.weights = weights
        self.constants = []

    def constant(self, value):
        array = np.ascontiguousarray(value, dtype=np.float32)
        self.constants.append(array)
        return self.net.add_constant(array.shape, trt.Weights(array)).get_output(0)

    def binary(self, op, x, y):
        return self.net.add_elementwise(x, y, op).get_output(0)

    def reshape(self, x, shape):
        layer = self.net.add_shuffle(x)
        layer.reshape_dims = shape
        return layer.get_output(0)

    def slice(self, x, offsets, shape):
        return self.net.add_slice(x, offsets, shape, (1,) * len(shape)).get_output(0)

    def matmul(self, x, y, right=MM.NONE):
        return self.net.add_matrix_multiply(x, MM.NONE, y, right).get_output(0)

    def linear(self, x, weight):
        return self.matmul(x, self.constant(self.weights[weight]), MM.TRANSPOSE)

    def rms_norm(self, x, weight):
        # Normalizing the row scale first keeps finite FP32 inputs from overflowing on square.
        absolute = self.net.add_unary(x, UNARY.ABS).get_output(0)
        largest = self.net.add_reduce(absolute, REDUCE.MAX, 1 << 1, True).get_output(0)
        scale = self.binary(EW.MAX, largest, self.constant([[1.0]]))
        scaled = self.binary(EW.DIV, x, scale)
        squared = self.binary(EW.PROD, scaled, scaled)
        variance = self.net.add_reduce(squared, REDUCE.AVG, 1 << 1, True).get_output(0)
        epsilon = self.binary(EW.DIV, self.constant([[self.cfg.epsilon]]), scale)
        epsilon = self.binary(EW.DIV, epsilon, scale)
        stabilized = self.binary(EW.SUM, variance, epsilon)
        root = self.net.add_unary(stabilized, UNARY.SQRT).get_output(0)
        normalized = self.binary(EW.DIV, scaled, root)
        return self.binary(EW.PROD, normalized, self.constant(self.weights[weight][None, :]))

    def silu(self, x):
        sigmoid = self.net.add_activation(x, trt.ActivationType.SIGMOID).get_output(0)
        return self.binary(EW.PROD, x, sigmoid)

    def output(self, tensor, name):
        tensor.name = name
        self.net.mark_output(tensor)

    def convolve(self, xbc, layer, mixer):
        cfg = self.cfg
        conv = cfg.conv_width
        previous = self.net.add_input(f"conv_in_{layer}", trt.float32, (conv, cfg.kernel))
        oldest_removed = self.slice(previous, (0, 1), (conv, cfg.kernel - 1))
        append = self.net.add_concatenation([oldest_removed, self.reshape(xbc, (conv, 1))])
        append.axis = 1
        current = append.get_output(0)
        self.output(current, f"conv_out_{layer}")
        kernel = self.constant(self.weights[f"{mixer}.conv1d.weight"].reshape(conv, cfg.kernel))
        product = self.binary(EW.PROD, current, kernel)
        summed = self.net.add_reduce(product, REDUCE.SUM, 1 << 1, False).get_output(0)
        return self.silu(
            self.binary(EW.SUM, summed, self.constant(self.weights[f"{mixer}.conv1d.bias"]))
        )

    def stable_softplus(self, x):
        one = self.constant([[1.0]])
        positive = self.binary(EW.MAX, x, self.constant([[0.0]]))
        absolute = self.net.add_unary(x, UNARY.ABS).get_output(0)
        negative = self.net.add_unary(absolute, UNARY.NEG).get_output(0)
        u = self.net.add_unary(negative, UNARY.EXP).get_output(0)
        total = self.binary(EW.SUM, one, u)
        lost_increment = self.binary(EW.EQUAL, total, one)
        diff = self.binary(EW.SUB, total, one)
        denominator = self.net.add_select(lost_increment, one, diff).get_output(0)
        logarithm = self.net.add_unary(total, UNARY.LOG).get_output(0)
        # Correct for rounding of 1 + u, including when its low-order increment vanishes.
        correction = self.binary(EW.DIV, self.binary(EW.PROD, logarithm, u), denominator)
        log1p = self.net.add_select(lost_increment, u, correction).get_output(0)
        return self.binary(EW.SUM, positive, log1p)

    def time_step(self, dt, mixer):
        cfg = self.cfg
        biased = self.binary(EW.SUM, dt, self.constant(self.weights[f"{mixer}.dt_bias"][None, :]))
        dt = self.stable_softplus(biased)
        if cfg.dt_min > 0:
            dt = self.binary(EW.MAX, dt, self.constant([[cfg.dt_min]]))
        if math.isfinite(cfg.dt_max):
            dt = self.binary(EW.MIN, dt, self.constant([[cfg.dt_max]]))
        return self.reshape(dt, (cfg.heads, 1, 1))

    def spread_groups(self, x):
        cfg = self.cfg
        values = self.reshape(x, (cfg.groups, 1, cfg.state))
        broadcast = self.constant(np.zeros((1, cfg.heads // cfg.groups, 1), dtype=np.float32))
        return self.reshape(self.binary(EW.SUM, values, broadcast), (cfg.heads, 1, cfg.state))

    def mixer(self, x, layer, prefix):
        cfg = self.cfg
        mixer = f"{prefix}.mixer"
        p = self.linear(x, f"{mixer}.in_proj.weight")
        gate = self.slice(p, (0, 0), (1, cfg.inner))
        xbc = self.slice(p, (0, cfg.inner), (1, cfg.conv_width))
        dt = self.slice(p, (0, cfg.inner + cfg.conv_width), (1, cfg.heads))
        values = self.convolve(xbc, layer, mixer)
        group_width = cfg.groups * cfg.state
        u = self.reshape(self.slice(values, (0,), (cfg.inner,)), (cfg.heads, cfg.head_dim, 1))
        b = self.spread_groups(self.slice(values, (cfg.inner,), (group_width,)))
        c = self.spread_groups(self.slice(values, (cfg.inner + group_width,), (group_width,)))

        dt = self.time_step(dt, mixer)
        a = self.constant(
            -np.exp(self.weights[f"{mixer}.A_log"].astype(np.float64))
            .astype(np.float32)
            .reshape(cfg.heads, 1, 1)
        )
        decay = self.net.add_unary(self.binary(EW.PROD, a, dt), UNARY.EXP).get_output(0)
        previous = self.net.add_input(f"ssm_in_{layer}", trt.float32, (cfg.inner, cfg.state))
        previous = self.reshape(previous, (cfg.heads, cfg.head_dim, cfg.state))
        delta = self.binary(EW.PROD, self.binary(EW.PROD, dt, b), u)
        current = self.binary(EW.SUM, self.binary(EW.PROD, previous, decay), delta)
        self.output(self.reshape(current, (cfg.inner, cfg.state)), f"ssm_out_{layer}")
        skip = self.binary(
            EW.PROD, u, self.constant(self.weights[f"{mixer}.D"].reshape(cfg.heads, 1, 1))
        )
        scanned = self.binary(EW.SUM, self.matmul(current, c, MM.TRANSPOSE), skip)
        gated = self.binary(EW.PROD, self.reshape(scanned, (1, cfg.inner)), self.silu(gate))
        return self.linear(self.rms_norm(gated, f"{mixer}.norm.weight"), f"{mixer}.out_proj.weight")

    def build(self):
        token = self.net.add_input("token_id", trt.int32, (1,))
        embedding = self.constant(self.weights["backbone.embeddings.weight"])
        x = self.net.add_gather(embedding, token, 0).get_output(0)
        for layer in range(self.cfg.layers):
            prefix = f"backbone.layers.{layer}"
            residual = self.mixer(self.rms_norm(x, f"{prefix}.norm.weight"), layer, prefix)
            x = self.binary(EW.SUM, x, residual)
        x = self.rms_norm(x, "backbone.norm_f.weight")
        self.output(self.linear(x, "lm_head.weight"), "logits")


def compile_engine(config, weights, verbose):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.clear_flag(trt.BuilderFlag.TF32)
    options.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    graph = DecoderGraph(network, config, weights)
    graph.build()
    plan = builder.build_serialized_network(network, options)
    if plan is None:
        raise RuntimeError("Mamba-2 TensorRT decoder build failed")
    return bytes(plan)

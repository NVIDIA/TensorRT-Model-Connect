# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly typed BF16 NanoChat network with FP32 probability and reduction paths."""

import numpy as np
import tensorrt as trt

from .checkpoint import uses_value_embedding

E = trt.ElementWiseOperation
U = trt.UnaryOperation
M = trt.MatrixOperation
R = trt.ReduceOperation


class Graph:
    def __init__(self, network):
        self.network = network
        self.storage = []

    def constant(self, value, dtype=np.float32):
        array = np.ascontiguousarray(value, dtype=dtype)
        self.storage.append(array)
        return self.network.add_constant(array.shape, array).get_output(0)

    def parameter(self, tensor):
        import torch

        bits = tensor.detach().to(torch.bfloat16).contiguous().view(torch.int16).numpy()
        self.storage.append(bits)
        weights = trt.Weights(trt.bfloat16, bits.ctypes.data, bits.size)
        return self.network.add_constant(bits.shape, weights).get_output(0)

    def scalar(self, value, rank, *, dtype=np.float32):
        return self.constant(np.full((1,) * rank, value, dtype=dtype), dtype=dtype)

    def cast(self, tensor, dtype):
        if tensor.dtype == dtype:
            return tensor
        return self.network.add_cast(tensor, dtype).get_output(0)

    def fp32(self, tensor):
        return self.cast(tensor, trt.float32)

    def bf16(self, tensor):
        return self.cast(tensor, trt.bfloat16)

    def binary(self, left, right, op):
        return self.network.add_elementwise(left, right, op).get_output(0)

    def add(self, left, right):
        return self.binary(left, right, E.SUM)

    def mul(self, left, right):
        return self.binary(left, right, E.PROD)

    def unary(self, tensor, operation):
        return self.network.add_unary(tensor, operation).get_output(0)

    def gather(self, tensor, indices, axis=0):
        return self.network.add_gather(tensor, indices, axis).get_output(0)

    def reshape(self, tensor, dims, *, first=None, second=None):
        layer = self.network.add_shuffle(tensor)
        if first is not None:
            layer.first_transpose = first
        layer.reshape_dims = dims
        if second is not None:
            layer.second_transpose = second
        return layer.get_output(0)

    def matmul(self, left, right, *, transpose=False):
        return self.network.add_matrix_multiply(
            left, M.NONE, right, M.TRANSPOSE if transpose else M.NONE
        ).get_output(0)

    def rms_norm(self, tensor):
        values = self.fp32(tensor)
        rank = len(values.shape)
        axis = 1 << (rank - 1)
        largest = self.network.add_reduce(self.unary(values, U.ABS), R.MAX, axis, True).get_output(
            0
        )
        scale = self.binary(largest, self.scalar(1, rank), E.MAX)
        normalized = self.binary(values, scale, E.DIV)
        squares = self.mul(normalized, normalized)
        mean = self.network.add_reduce(squares, R.AVG, axis, True).get_output(0)
        epsilon = self.binary(self.scalar(np.finfo(np.float32).eps, rank), scale, E.DIV)
        epsilon = self.binary(epsilon, scale, E.DIV)
        denominator = self.unary(self.add(mean, epsilon), U.SQRT)
        return self.cast(self.binary(normalized, denominator, E.DIV), tensor.dtype)

    def squared_relu_projection(self, tensor, weight):
        relu = self.network.add_activation(self.fp32(tensor), trt.ActivationType.RELU).get_output(0)
        largest = self.network.add_reduce(relu, R.MAX, 1 << 1, True).get_output(0)
        scale = self.binary(largest, self.scalar(2**30, 2), E.DIV)
        scale = self.binary(scale, self.scalar(1, 2), E.MAX)
        # Binary scaling commutes with BF16 rounding in the normal range.
        exponent = self.unary(
            self.mul(self.unary(scale, U.LOG), self.scalar(np.log2(np.e), 2)), U.CEIL
        )
        scale = self.binary(self.scalar(2, 2), exponent, E.POW)
        narrowed = self.binary(relu, scale, E.DIV)
        squared = self.mul(narrowed, narrowed)
        # Preserve the model's activation rounding before the dot and its
        # projection rounding before the residual addition: the BF16 GEMM
        # accumulates in FP32 and rounds the projection once, as the model's
        # BF16 linear does.
        rounded = self.cast(squared, tensor.dtype)
        projected = self.matmul(rounded, self.cast(weight, rounded.dtype), transpose=True)
        projected = self.mul(self.mul(self.fp32(projected), scale), scale)
        return self.cast(projected, tensor.dtype)


def _build_decoder(g, ids, positions, last_position, weights, config):
    def table(name):
        return g.parameter(weights[name])

    def project(x, name):
        return g.matmul(x, g.cast(table(name), x.dtype), transpose=True)

    def sum_bf16(left, right):
        return g.bf16(g.add(g.fp32(left), g.fp32(right)))

    def product_bf16(left, right):
        return g.bf16(g.mul(g.fp32(left), g.fp32(right)))

    def sigmoid(x):
        layer = g.network.add_activation(g.fp32(x), trt.ActivationType.SIGMOID)
        return g.bf16(layer.get_output(0))

    def first_channels(x, count):
        return g.gather(x, g.constant(np.arange(count), np.int32), 1)

    def weight_scalar(name, index=0):
        return g.constant(weights[name][index].detach().float().numpy().reshape(1, 1))

    width, heads, head_dim = config.width, config.heads, config.head_dim
    half = head_dim // 2
    shape = (0, heads, head_dim)
    to_heads = (1, 0, 2)
    rope_order = g.constant(np.r_[half:head_dim, :half], np.int32)
    rope_signs = g.constant(np.r_[np.ones(half), -np.ones(half)].reshape(1, 1, -1))
    rope = []
    for name in ("cos", "sin"):
        rows = weights[name][0, : config.length, 0].detach().float().numpy()
        rope.append(
            g.reshape(
                g.gather(g.constant(np.concatenate([rows, rows], axis=-1)), positions),
                (-1, 1, head_dim),
            )
        )

    def rotate(x):
        x = g.fp32(g.reshape(x, shape))
        swapped = g.mul(g.gather(x, rope_order, 2), rope_signs)
        rotated = g.add(g.mul(x, rope[0]), g.mul(swapped, rope[1]))
        query = product_bf16(g.bf16(g.rms_norm(rotated)), g.scalar(1.2, 3))
        return g.fp32(g.reshape(query, shape, second=to_heads))

    query_position = g.reshape(positions, (1, -1, 1))
    key_position = g.reshape(positions, (1, 1, -1))
    future = g.binary(key_position, query_position, E.GREATER)
    causal_mask = g.network.add_select(future, g.scalar(-np.inf, 3), g.scalar(0, 3)).get_output(0)

    x = g.rms_norm(g.gather(table("transformer.wte.weight"), ids))
    previous = g.binary(positions, g.scalar(1, 1, dtype=np.int32), E.SUB)
    previous = g.binary(previous, g.scalar(0, 1, dtype=np.int32), E.MAX)
    prev_x = g.gather(x, previous)
    smear_gate = sigmoid(project(first_channels(x, 24), "smear_gate.weight"))
    smear_gate = product_bf16(smear_gate, weight_scalar("smear_lambda"))
    without_first = g.reshape(
        g.binary(positions, g.scalar(0, 1, dtype=np.int32), E.GREATER), (-1, 1)
    )
    x = g.network.add_select(
        without_first, sum_bf16(x, product_bf16(prev_x, smear_gate)), x
    ).get_output(0)
    original = x
    backout = None
    for index in range(config.layers):
        prefix = f"transformer.h.{index}"
        x = sum_bf16(
            product_bf16(x, weight_scalar("resid_lambdas", index)),
            product_bf16(original, weight_scalar("x0_lambdas", index)),
        )
        source = g.rms_norm(x)
        q = rotate(project(source, f"{prefix}.attn.c_q.weight"))
        k = rotate(project(source, f"{prefix}.attn.c_k.weight"))
        v = g.reshape(project(source, f"{prefix}.attn.c_v.weight"), shape)
        if uses_value_embedding(index, config):
            bias = g.reshape(g.gather(table(f"value_embeds.{index}.weight"), ids), shape)
            gate = sigmoid(project(first_channels(source, 12), f"{prefix}.attn.ve_gate.weight"))
            gate = product_bf16(gate, g.scalar(3, 2))
            v = sum_bf16(v, product_bf16(bias, g.reshape(gate, (0, heads, 1))))
        v = g.fp32(g.reshape(v, shape, second=to_heads))
        scores = g.matmul(g.mul(q, g.scalar(head_dim**-0.5, 3)), k, transpose=True)
        probabilities = g.network.add_softmax(g.add(scores, causal_mask))
        probabilities.axes = 1 << 2
        values = g.bf16(g.matmul(probabilities.get_output(0), v))
        values = g.reshape(values, (0, width), first=to_heads)
        x = sum_bf16(x, project(values, f"{prefix}.attn.c_proj.weight"))

        mlp = project(g.rms_norm(x), f"{prefix}.mlp.c_fc.weight")
        down = g.squared_relu_projection(mlp, table(f"{prefix}.mlp.c_proj.weight"))
        x = sum_bf16(x, down)
        if index == config.layers // 2:
            backout = x

    hidden = g.bf16(
        g.binary(g.fp32(x), g.fp32(product_bf16(backout, weight_scalar("backout_lambda"))), E.SUB)
    )
    selected = g.gather(g.rms_norm(hidden), last_position)
    logits = g.fp32(project(selected, "lm_head.weight"))
    scaled = g.binary(logits, g.scalar(15, 2), E.DIV)
    tanh = g.network.add_activation(scaled, trt.ActivationType.TANH).get_output(0)
    return g.mul(tanh, g.scalar(15, 2))


def build_engine(weights, config, maximum, *, verbose=False):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    settings = builder.create_builder_config()
    settings.builder_optimization_level = 3
    settings.clear_flag(trt.BuilderFlag.TF32)
    settings.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 6 << 30)
    graph = Graph(network)
    ids = network.add_input("input_ids", trt.int32, (-1,))
    positions = network.add_input("position_ids", trt.int32, (-1,))
    ids.set_dimension_name(0, "prefix_length")
    positions.set_dimension_name(0, "prefix_length")
    last = graph.cast(network.add_shape(ids).get_output(0), trt.int32)
    last = graph.binary(last, graph.scalar(1, 1, dtype=np.int32), E.SUB)
    logits = _build_decoder(graph, ids, positions, last, weights, config)
    logits.name = "logits"
    network.mark_output(logits)
    profile = builder.create_optimization_profile()
    for name in ("input_ids", "position_ids"):
        profile.set_shape(name, (1,), (min(64, maximum),), (maximum,))
    if not profile or settings.add_optimization_profile(profile) < 0:
        raise RuntimeError("NanoChat could not set the prefix optimization profile")
    plan = builder.build_serialized_network(network, settings)
    if plan is None:
        raise RuntimeError("NanoChat TensorRT engine build failed")
    return bytes(plan)

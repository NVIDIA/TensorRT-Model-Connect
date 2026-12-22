# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly typed Unlimited-OCR decoder with checkpoint MoE routing."""

import numpy as np
import tensorrt as trt

FP8_MAX = 448.0


def fp8_experts(values):
    """Return the E4M3 bytes and the per-tensor scale of one stacked expert projection."""
    import torch

    scale = float(np.abs(values).max()) / FP8_MAX
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Unlimited-OCR FP8 expert weights need a finite, positive scale")
    tensor = torch.from_numpy(np.ascontiguousarray(values, dtype=np.float32)) / scale
    data = tensor.clamp_(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).view(torch.uint8).numpy()
    return np.ascontiguousarray(data), scale


class _Graph:
    def __init__(self, network, weights, fp8=False):
        self.network = network
        self.weights = weights
        self.fp8 = fp8
        self.storage = []

    def array(self, name):
        return self.weights.get_tensor(name).astype(np.float32)

    def const(self, value):
        value = np.ascontiguousarray(value)
        self.storage.append(value)
        return self.network.add_constant(value.shape, trt.Weights(value)).get_output(0)

    def scalar(self, value, rank=2):
        return self.const(np.full((1,) * rank, value, dtype=np.float32))

    def binary(self, op, x, y):
        return self.network.add_elementwise(x, y, op).get_output(0)

    def add(self, x, y):
        return self.binary(trt.ElementWiseOperation.SUM, x, y)

    def mul(self, x, y):
        return self.binary(trt.ElementWiseOperation.PROD, x, y)

    def unary(self, op, x):
        return self.network.add_unary(x, op).get_output(0)

    def reshape(self, x, shape, first=None, second=None):
        layer = self.network.add_shuffle(x)
        if first is not None:
            layer.first_transpose = first
        if second is not None:
            layer.second_transpose = second
        layer.reshape_dims = shape
        return layer.get_output(0)

    def gather(self, x, indices, axis=0):
        return self.network.add_gather(x, indices, axis).get_output(0)

    def matmul(self, x, weight, transpose=True):
        flag = trt.MatrixOperation.TRANSPOSE if transpose else trt.MatrixOperation.NONE
        return self.network.add_matrix_multiply(x, trt.MatrixOperation.NONE, weight, flag).get_output(0)

    def linear(self, x, name):
        return self.matmul(x, self.const(self.array(name + ".weight")))

    def silu(self, x):
        activation = self.network.add_activation(x, trt.ActivationType.SIGMOID).get_output(0)
        return self.mul(activation, x)

    def softmax(self, x, axis):
        layer = self.network.add_softmax(x)
        layer.axes = 1 << axis
        return layer.get_output(0)

    def norm(self, x, name, epsilon):
        mean = self.network.add_reduce(self.mul(x, x), trt.ReduceOperation.AVG, 2, True)
        inv = self.unary(
            trt.UnaryOperation.RECIP,
            self.unary(trt.UnaryOperation.SQRT, self.add(mean.get_output(0), self.scalar(epsilon))),
        )
        return self.mul(self.mul(inv, x), self.const(self.array(name + ".weight")[None]))

    def mlp(self, x, prefix):
        gate = self.silu(self.linear(x, prefix + ".gate_proj"))
        return self.linear(self.mul(gate, self.linear(x, prefix + ".up_proj")), prefix + ".down_proj")

    def routed(self, x, prefix, config):
        # One query row routes to K experts. Gather only the selected weight
        # slices, then use a batched matrix multiplication for all K experts.
        scores = self.softmax(self.linear(x, prefix + ".gate"), 1)
        count = config.num_experts_per_tok
        top = self.network.add_topk(scores, trt.TopKOperation.MAX, count, 2)
        ids = self.reshape(top.get_output(1), (count,))

        def weights(projection, after):
            values = np.stack([
                self.array(f"{prefix}.experts.{expert}.{projection}_proj.weight")
                for expert in range(config.num_experts)
            ])
            if not self.fp8:
                return self.gather(self.const(values), ids)
            # TensorRT cannot gather FP8 constants, so the whole FP8 stack is dequantized in
            # front of the gather (weight-only FP8). The scale is multiplied by a run-time
            # one so that TensorRT keeps the FP8 constant instead of folding it to FP32.
            data, scale = fp8_experts(values)
            self.storage.append(data)
            stack = self.network.add_constant(
                values.shape, trt.Weights(trt.DataType.FP8, data.ctypes.data, data.size)
            ).get_output(0)
            scale = self.mul(self.const(np.array([scale], dtype=np.float32)), self.one(after))
            dequantized = self.network.add_dequantize(stack, scale, trt.float32).get_output(0)
            return self.gather(dequantized, ids)

        row = self.reshape(x, (1, 1, config.hidden_size))
        gate = self.matmul(row, weights("gate", ids))
        up = self.matmul(row, weights("up", gate))
        hidden = self.mul(self.silu(gate), up)
        routed = self.matmul(hidden, weights("down", up))
        scale = self.mul(self.reshape(top.get_output(0), (count, 1, 1)),
                         self.scalar(config.routed_scaling_factor, 3))
        summed = self.network.add_reduce(self.mul(routed, scale), trt.ReduceOperation.SUM, 1, False)
        return self.add(summed.get_output(0), self.mlp(x, prefix + ".shared_experts"))

    def one(self, after):
        """Return a run-time [1] tensor equal to one that depends on the first value of `after`."""
        rank = len(after.shape)
        first = self.network.add_slice(after, (0,) * rank, (1,) * rank, (1,) * rank).get_output(0)
        if first.dtype != trt.float32:
            first = self.network.add_cast(first, trt.float32).get_output(0)
        zero = self.mul(first, self.const(np.zeros((1,) * rank, dtype=np.float32)))
        return self.reshape(self.add(zero, self.scalar(1.0, rank)), (1,))

    def mark(self, x, name):
        x.name = name
        self.network.mark_output(x)


def _rotary(g, x, cos, sin, heads, width):
    rows = g.reshape(x, (heads, 1, width))
    indices = g.const(np.concatenate((np.arange(width // 2, width), np.arange(width // 2))).astype(np.int32))
    sign = g.const(np.concatenate((-np.ones(width // 2), np.ones(width // 2))).astype(np.float32)[None, None])
    return g.add(g.mul(rows, cos), g.mul(g.mul(g.gather(rows, indices, 2), sign), sin))


def _cache(g, current, position, stem, capacity, heads, width):
    current = g.reshape(current, (1, heads * width))
    g.mark(current, "present_" + stem)
    cache = g.network.add_input("cache_" + stem, trt.float32, (capacity, heads * width))
    updated = g.network.add_scatter(cache, position, current, trt.ScatterMode.ND).get_output(0)
    return g.reshape(updated, (capacity, heads, width), second=(1, 0, 2))


def _decoder(g, config, capacity):
    n = g.network
    heads, width = config.num_attention_heads, config.head_dim
    slots = np.arange(capacity, dtype=np.float32)[:, None]
    inverse = np.float32(config.rope_parameters["rope_theta"]) ** (
        -np.arange(0, width, 2, dtype=np.float32) / width
    )
    angle = slots * inverse
    angle = np.concatenate((angle, angle), axis=1)
    position = n.add_input("position", trt.int32, (1,))
    cos, sin = (
        g.reshape(g.gather(g.const(table), position), (1, 1, width))
        for table in (np.cos(angle), np.sin(angle))
    )
    position = g.reshape(position, (1, 1))
    mask = g.reshape(n.add_input("attention_mask", trt.float32, (capacity,)), (1, 1, capacity))
    x = n.add_input("embedding", trt.float32, (1, config.hidden_size))
    eps = config.rms_norm_eps
    for layer in range(config.num_hidden_layers):
        prefix = f"model.layers.{layer}"
        h = g.norm(x, prefix + ".input_layernorm", eps)
        attn = prefix + ".self_attn"
        q = _rotary(g, g.linear(h, attn + ".q_proj"), cos, sin, heads, width)
        k = _rotary(g, g.linear(h, attn + ".k_proj"), cos, sin, heads, width)
        v = g.linear(h, attn + ".v_proj")
        k = _cache(g, k, position, f"k_{layer}", capacity, heads, width)
        v = _cache(g, v, position, f"v_{layer}", capacity, heads, width)
        # Scale the query rows, not the scores: with the scale after the product, TensorRT 11.5
        # fuses each layer into one decode attention kernel that is far slower than this graph.
        q = g.mul(q, g.scalar(width**-0.5, 3))
        scores = g.add(g.matmul(q, k), mask)
        context = g.reshape(g.matmul(g.softmax(scores, 2), v, transpose=False),
                            (1, heads * width))
        x = g.add(x, g.linear(context, attn + ".o_proj"))
        h = g.norm(x, prefix + ".post_attention_layernorm", eps)
        mlp = prefix + ".mlp"
        delta = g.routed(h, mlp, config) if config.mlp_layer_types[layer] == "sparse" else g.mlp(h, mlp)
        x = g.add(x, delta)
    g.mark(g.linear(g.norm(x, "model.norm", eps), "lm_head"), "logits")


class _Writer(trt.IStreamWriter):
    def __init__(self, output):
        super().__init__()
        self.output = output

    def write(self, data):
        return self.output.write(data)


def write_plan(output, weights, config, capacity, verbose, fp8=False):
    logger = trt.Logger(trt.Logger.INFO if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    settings = builder.create_builder_config()
    settings.builder_optimization_level = 1
    settings.clear_flag(trt.BuilderFlag.TF32)
    if fp8 and "peep:match_dual_gemm" in getattr(settings, "all_build_routes", ""):
        # Same route as the measured FP8 build: no dual-GEMM match on the gate and up products.
        settings.build_route = "-peep:match_dual_gemm=off"
    graph = _Graph(network, weights, fp8)
    _decoder(graph, config, capacity)
    stream = _Writer(output)
    if not builder.build_serialized_network_to_stream(network, settings, stream):
        raise RuntimeError("Unlimited-OCR decoder engine build failed")

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""TensorRT graph for V-SPLADE's SigLIP, ModernBERT, and sparse expansion head."""

import math

import numpy as np
import tensorrt as trt

from .weights import CONNECTOR, HEAD, TEXT, VISION

SPECIAL_TERMS = (50280, 50281, 50282, 50283, 50284)


class Graph:
    def __init__(self, network, weights):
        self.network = network
        self.weights = weights
        self.arrays = []

    def constant(self, values):
        array = np.ascontiguousarray(values)
        self.arrays.append(array)
        weights = (
            trt.Weights(trt.bfloat16, array.ctypes.data, array.size)
            if array.dtype == np.uint16
            else trt.Weights(array)
        )
        return self.network.add_constant(array.shape, weights).get_output(0)

    def scalar(self, value, rank, dtype=np.float32):
        return self.constant(np.full((1,) * rank, value, dtype=dtype))

    def cast(self, value, dtype=trt.float32):
        return value if value.dtype == dtype else self.network.add_cast(value, dtype).get_output(0)

    def reshape(self, value, shape, perm=None):
        layer = self.network.add_shuffle(value)
        layer.reshape_dims = shape
        if perm is not None:
            layer.second_transpose = perm
        return layer.get_output(0)

    def transpose(self, value, perm):
        layer = self.network.add_shuffle(value)
        layer.first_transpose = perm
        return layer.get_output(0)

    def ew(self, left, right, operation):
        return self.network.add_elementwise(left, right, operation).get_output(0)

    def unary(self, value, operation):
        return self.network.add_unary(value, operation).get_output(0)

    def add(self, left, right):
        return self.ew(left, right, trt.ElementWiseOperation.SUM)

    def mul(self, left, right):
        return self.ew(left, right, trt.ElementWiseOperation.PROD)

    def reduce(self, value, op, axis, keep_dims):
        return self.network.add_reduce(value, op, 1 << axis, keep_dims).get_output(0)

    def matmul(self, left, right, transpose=False):
        # BF16 GEMM inputs; the kernel accumulates in FP32, and the BF16 product is promoted
        # to FP32 for the bias, scale, mask and softmax that follow.
        op = trt.MatrixOperation.TRANSPOSE if transpose else trt.MatrixOperation.NONE
        product = self.network.add_matrix_multiply(
            self.cast(left, trt.bfloat16),
            trt.MatrixOperation.NONE,
            self.cast(right, trt.bfloat16),
            op,
        ).get_output(0)
        return self.cast(product)

    def linear(self, value, prefix, output_dtype=trt.bfloat16, *, weight=None):
        if weight is None:
            weight = self.weights[f"{prefix}.weight"]
        result = self.matmul(value, self.constant(weight), transpose=True)
        bias = self.weights.get(f"{prefix}.bias")
        if bias is not None:
            result = self.add(result, self.cast(self.constant(bias.reshape(1, -1))))
        return self.cast(result, output_dtype)

    def norm(self, value, prefix, eps):
        x = self.cast(value)
        width = value.shape[-1]
        weight = self.cast(self.constant(self.weights[f"{prefix}.weight"].reshape(1, width)))
        bias_data = self.weights.get(f"{prefix}.bias", np.zeros(width, dtype=np.float32))
        bias = self.cast(self.constant(bias_data.reshape(1, width)))
        normal = self.network.add_normalization_v2(x, weight, bias, 1 << 1)
        normal.epsilon = eps
        return self.cast(normal.get_output(0), value.dtype)

    def gelu(self, value, approximate=False):
        x = self.cast(value)
        if approximate:
            cube = self.mul(self.mul(x, x), x)
            inner = self.add(x, self.mul(cube, self.scalar(0.044715, 2)))
            gate = self.network.add_activation(
                self.mul(inner, self.scalar(math.sqrt(2 / math.pi), 2)), trt.ActivationType.TANH
            ).get_output(0)
        else:
            scaled = self.mul(x, self.scalar(1 / math.sqrt(2), 2))
            gate = self.unary(scaled, trt.UnaryOperation.ERF)
        out = self.mul(self.mul(x, self.scalar(0.5, 2)), self.add(gate, self.scalar(1, 2)))
        return self.cast(out, value.dtype)

    def gather(self, data, indices, axis):
        return self.network.add_gather(data, indices, axis).get_output(0)

    def attention(self, query, key, value, heads, dim, mask=None):
        def split(rows):
            return self.reshape(rows, (-1, heads, dim), (1, 0, 2))

        scores = self.mul(self.matmul(split(query), split(key), True), self.scalar(dim**-0.5, 3))
        if mask is not None:
            scores = self.add(scores, mask)
        softmax = self.network.add_softmax(scores)
        softmax.axes = 1 << 2
        context = self.matmul(softmax.get_output(0), split(value))
        return self.cast(
            self.reshape(self.transpose(context, (1, 0, 2)), (-1, heads * dim)), query.dtype
        )

    def mark(self, tensor, name):
        tensor.name = name
        self.network.mark_output(tensor)


def vision_graph(graph, config):
    width, size, patch = (config[key] for key in ("hidden_size", "image_size", "patch_size"))
    heads = config["num_attention_heads"]
    dim = width // heads
    grid = size // patch
    eps = config["layer_norm_eps"]
    net = graph.network
    pixels = net.add_input("pixel_values", trt.float32, (1, 3, size, size))
    kernel = graph.weights[f"{VISION}.embeddings.patch_embedding.weight"]
    bias = graph.weights[f"{VISION}.embeddings.patch_embedding.bias"]
    # The patch convolution sees full-precision normalized input pixels.
    fp_kernel = (kernel.astype(np.uint32) << 16).view(np.float32)
    fp_bias = (bias.astype(np.uint32) << 16).view(np.float32)
    graph.arrays.extend((fp_kernel, fp_bias))
    convolution = net.add_convolution_nd(
        pixels, width, (patch, patch), trt.Weights(fp_kernel), trt.Weights(fp_bias)
    )
    convolution.stride_nd = (patch, patch)
    patches = graph.cast(
        graph.reshape(convolution.get_output(0), (width, grid * grid), (1, 0)), trt.bfloat16
    )
    positions = graph.constant(graph.weights[f"{VISION}.embeddings.position_embedding.weight"])
    hidden = graph.add(patches, positions)
    for index in range(config["num_hidden_layers"]):
        prefix = f"{VISION}.encoder.layers.{index}"
        normed = graph.norm(hidden, f"{prefix}.layer_norm1", eps)
        attention = f"{prefix}.self_attn"
        q, k, v = [graph.linear(normed, f"{attention}.{kind}_proj") for kind in ("q", "k", "v")]
        attended = graph.attention(q, k, v, heads, dim)
        hidden = graph.add(hidden, graph.linear(attended, f"{attention}.out_proj"))
        normed = graph.norm(hidden, f"{prefix}.layer_norm2", eps)
        inner = graph.gelu(graph.linear(normed, f"{prefix}.mlp.fc1"), approximate=True)
        hidden = graph.add(hidden, graph.linear(inner, f"{prefix}.mlp.fc2"))
    hidden = graph.norm(hidden, f"{VISION}.post_layernorm", eps)
    factor = config["pixel_shuffle_factor"]
    side = grid // factor
    rows = graph.reshape(hidden, (grid, side, width * factor), (1, 0, 2))
    rows = graph.reshape(rows, (side, side, width * factor * factor), (1, 0, 2))
    rows = graph.reshape(rows, (side * side, width * factor * factor))
    graph.mark(graph.cast(graph.linear(rows, CONNECTOR)), "image_features")


def _rotate(graph, value, positions, theta, maximum_length, heads, dim):
    frequency = theta ** (-np.arange(0, dim, 2, dtype=np.float32) / dim)
    phase = np.outer(np.arange(maximum_length, dtype=np.float32), frequency)
    phase = np.concatenate((phase, phase), axis=1)
    cos, sin = [
        graph.reshape(graph.gather(graph.constant(fn(phase)), positions, 0), (-1, 1, dim))
        for fn in (np.cos, np.sin)
    ]
    rows = graph.cast(graph.reshape(value, (-1, heads, dim)))
    rotated_order = np.roll(np.arange(dim, dtype=np.int32), dim // 2)
    flipped = graph.gather(rows, graph.constant(rotated_order), 2)
    sign = np.ones((1, 1, dim), dtype=np.float32)
    sign[..., : dim // 2] = -1
    rotated = graph.add(
        graph.mul(rows, cos), graph.mul(graph.mul(flipped, graph.constant(sign)), sin)
    )
    return graph.cast(graph.reshape(rotated, (-1, heads * dim)), value.dtype)


def _local_mask(graph, positions, half_window):
    rows = graph.reshape(positions, (1, -1, 1))
    cols = graph.reshape(positions, (1, 1, -1))
    delta = graph.unary(graph.ew(rows, cols, trt.ElementWiseOperation.SUB), trt.UnaryOperation.ABS)
    keep = graph.ew(
        delta, graph.scalar(half_window + 1, 3, np.int32), trt.ElementWiseOperation.LESS
    )
    return graph.network.add_select(keep, graph.scalar(0, 3), graph.scalar(-np.inf, 3)).get_output(
        0
    )


def _splade_pool(graph, logits, width, vocab):
    positive = graph.ew(logits, graph.scalar(0, 2), trt.ElementWiseOperation.MAX)
    maximum = graph.reduce(positive, trt.ReduceOperation.MAX, 0, False)
    x = graph.mul(maximum, graph.scalar(width**-0.25, 1))
    regular = graph.unary(graph.add(x, graph.scalar(1, 1)), trt.UnaryOperation.LOG)
    # A series near zero avoids rounding 1 + x to 1 before the logarithm.
    near_zero = graph.ew(x, graph.scalar(1e-4, 1), trt.ElementWiseOperation.LESS)
    series = graph.mul(x, graph.add(graph.scalar(1, 1), graph.mul(x, graph.scalar(-0.5, 1))))
    pooled = graph.network.add_select(near_zero, series, regular).get_output(0)
    enabled = np.ones(vocab, dtype=np.int32)
    enabled[list(SPECIAL_TERMS)] = 0
    enabled_mask = graph.ew(
        graph.constant(enabled), graph.scalar(0, 1, np.int32), trt.ElementWiseOperation.GREATER
    )
    return graph.network.add_select(enabled_mask, pooled, graph.scalar(0, 1)).get_output(0)


def document_graph(graph, config, sequence):
    width = config["hidden_size"]
    heads = config["num_attention_heads"]
    dim = width // heads
    eps = config["norm_eps"]
    base_vocab = config["base_vocabulary"]
    net = graph.network
    ids = net.add_input("input_ids", trt.int32, (-1,))
    positions = net.add_input("positions", trt.int32, (-1,))
    image_rows = net.add_input("image_rows", trt.float32, (-1, width))
    embeddings = np.concatenate(
        [
            graph.weights[f"{TEXT}.embeddings.tok_embeddings.{key}"]
            for key in ("weight", "additional_embedding.weight")
        ]
    )
    gathered = graph.gather(graph.constant(embeddings), ids, 0)
    mask = net.add_input("image_mask", trt.float32, (-1, 1))
    images = graph.ew(mask, graph.scalar(0, 2), trt.ElementWiseOperation.GREATER)
    hidden = net.add_select(images, graph.cast(image_rows, trt.bfloat16), gathered).get_output(0)
    hidden = graph.norm(hidden, f"{TEXT}.embeddings.norm", eps)
    local = _local_mask(graph, positions, config["local_attention"] // 2)
    for index, layer_type in enumerate(config["layer_types"]):
        prefix = f"{TEXT}.layers.{index}"
        inp = graph.norm(hidden, f"{prefix}.attn_norm", eps) if index else hidden
        packed = np.split(graph.weights[f"{prefix}.attn.Wqkv.weight"], 3)
        q, k, v = [graph.linear(inp, "", weight=part) for part in packed]
        theta = config["rope_parameters"][layer_type]["rope_theta"]
        q = _rotate(graph, q, positions, theta, sequence, heads, dim)
        k = _rotate(graph, k, positions, theta, sequence, heads, dim)
        mask = local if layer_type == "sliding_attention" else None
        attended = graph.attention(q, k, v, heads, dim, mask)
        hidden = graph.add(hidden, graph.linear(attended, f"{prefix}.attn.Wo"))
        normed = graph.norm(hidden, f"{prefix}.mlp_norm", eps)
        left, right = np.split(graph.weights[f"{prefix}.mlp.Wi.weight"], 2)
        gated = graph.mul(
            graph.gelu(graph.linear(normed, "", weight=left)),
            graph.linear(normed, "", weight=right),
        )
        hidden = graph.add(hidden, graph.linear(gated, f"{prefix}.mlp.Wo"))
    hidden = graph.norm(hidden, f"{TEXT}.final_norm", eps)
    expanded = graph.gelu(graph.linear(hidden, f"{HEAD}.dense"))
    expanded = graph.norm(expanded, f"{HEAD}.norm", 1e-5)
    logits = graph.linear(expanded, f"{HEAD}.decoder", trt.float32)
    graph.mark(_splade_pool(graph, logits, width, base_vocab), "embedding")

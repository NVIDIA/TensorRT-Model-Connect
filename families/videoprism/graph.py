# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly typed graphs for the VideoPrism spatial, temporal and text towers.

The work precision is fp16 (default) or fp32. In fp16 the layer norms take their
statistics in fp32, and the embedding normalization stays fp32. The engine inputs and
the embedding output are fp32 in both precisions.
"""

import numpy as np
import tensorrt as trt

from . import contract as c

EW = trt.ElementWiseOperation
UNARY = trt.UnaryOperation


# The text mask in fp16. Softcapped attention scores stay within +-SOFTCAP, so a score
# plus this value stays finite in fp16 and its softmax weight is exactly zero.
FP16_MASK = -30000.0


class Graph:
    def __init__(self, network, weights, dtype=np.float32):
        self.net = network
        self.weights = weights
        self.constants = []
        self.dtype = dtype
        self.work = trt.float16 if dtype == np.float16 else trt.float32

    def weight(self, name, shape):
        tensor = self.weights.get_tensor(name)
        if tensor.shape != shape or tensor.dtype != np.float32 or not np.isfinite(tensor).all():
            raise ValueError(f"Invalid VideoPrism weight {name}: expected finite FP32 {shape}")
        return tensor

    def constant(self, values, dtype=None):
        values = np.ascontiguousarray(values, dtype=self.dtype if dtype is None else dtype)
        self.constants.append(values)
        return self.net.add_constant(values.shape, values).get_output(0)

    def scalar(self, value, rank, dtype=None):
        return self.constant(np.full((1,) * rank, value, dtype=np.float32), dtype)

    def cast(self, value, dtype):
        if value.dtype == dtype:
            return value
        return self.net.add_cast(value, dtype).get_output(0)

    def op(self, left, right, operation):
        return self.net.add_elementwise(left, right, operation).get_output(0)

    def unary(self, value, operation):
        return self.net.add_unary(value, operation).get_output(0)

    def add(self, left, right):
        return self.op(left, right, EW.SUM)

    def scale(self, value, factor):
        return self.op(value, self.scalar(factor, len(value.shape)), EW.PROD)

    def reshape(self, value, shape, *, first=None, second=None):
        layer = self.net.add_shuffle(value)
        if first is not None:
            layer.first_transpose = first
        layer.reshape_dims = shape
        if second is not None:
            layer.second_transpose = second
        return layer.get_output(0)

    def matmul(self, left, right, transpose=False):
        right_op = trt.MatrixOperation.TRANSPOSE if transpose else trt.MatrixOperation.NONE
        return self.net.add_matrix_multiply(
            left, trt.MatrixOperation.NONE, right, right_op
        ).get_output(0)

    def affine(self, value, prefix, width):
        matrix = self.constant(self.weight(prefix + ".weight", (width, value.shape[-1]))[None])
        bias = self.constant(self.weight(prefix + ".bias", (width,))[None, None])
        return self.add(self.matmul(value, matrix, transpose=True), bias)

    def norm(self, value, prefix):
        # The statistics are taken in fp32 whatever the work precision.
        gamma = self.weight(prefix + ".weight", (c.WIDTH,)) + np.float32(1)
        beta = self.weight(prefix + ".bias", (c.WIDTH,))
        layer = self.net.add_normalization(
            self.cast(value, trt.float32),
            self.constant(gamma[None, None], np.float32),
            self.constant(beta[None, None], np.float32),
            1 << 2,
        )
        layer.epsilon = c.EPSILON
        return self.cast(layer.get_output(0), value.dtype)

    def attention(self, query, source, prefix, *, head_size, mask=None, pool_scale=None):
        projected_width = c.HEADS * head_size

        def project(value, name):
            batch, rows, _ = value.shape
            result = self.affine(value, prefix + "." + name + "_proj", projected_width)
            return self.reshape(result, (batch, rows, c.HEADS, head_size), second=(0, 2, 1, 3))

        q = project(query, "q")
        k = project(source, "k")
        v = project(source, "v")
        if pool_scale is not None:
            q = self.op(q, self.constant(pool_scale[None, None, None]), EW.PROD)
        scores = self.matmul(q, k, transpose=True)
        if pool_scale is None:
            scaled = self.scale(scores, (head_size**-0.5) / c.SOFTCAP)
            bounded = self.net.add_activation(scaled, trt.ActivationType.TANH).get_output(0)
            scores = self.scale(bounded, c.SOFTCAP)
        if mask is not None:
            scores = self.add(scores, mask)
        probs = self.net.add_softmax(scores)
        probs.axes = 1 << 3
        attended = self.matmul(probs.get_output(0), v)
        batch, rows, _ = query.shape
        merged = self.reshape(attended, (batch, rows, projected_width), first=(0, 2, 1, 3))
        return self.affine(merged, prefix + ".o_proj", c.WIDTH)

    def encoder(self, value, prefix, count, *, text=False, mask=None):
        for index in range(count):
            block = f"{prefix}.{index}"
            normalized = self.norm(value, block + ".layernorm_before")
            attended = self.attention(
                normalized,
                normalized,
                block + ".attention",
                head_size=c.WIDTH // c.HEADS,
                mask=mask,
            )
            value = self.add(value, attended)
            hidden = self.affine(
                self.norm(value, block + ".layernorm_after"), block + ".mlp.fc1", c.INTERMEDIATE
            )
            if text:
                hidden = self.net.add_activation(hidden, trt.ActivationType.RELU).get_output(0)
            else:
                # Exact GELU, x * Phi(x), with the erf and product in the work precision.
                gate = self.add(
                    self.unary(self.scale(hidden, 2**-0.5), UNARY.ERF), self.scalar(1, 3)
                )
                hidden = self.op(self.scale(hidden, 0.5), gate, EW.PROD)
            value = self.add(value, self.affine(hidden, block + ".mlp.fc2", c.WIDTH))
        return value

    def embedding(self, value):
        value = self.cast(value, trt.float32)
        squared = self.op(value, value, EW.PROD)
        norm_squared = self.net.add_reduce(
            squared, trt.ReduceOperation.SUM, 1 << 2, True
        ).get_output(0)
        norm = self.unary(self.add(norm_squared, self.scalar(c.EPSILON, 3, np.float32)), UNARY.SQRT)
        result = self.op(value, norm, EW.DIV)
        result = self.reshape(result, (c.WIDTH,))
        result.name = "embedding"
        self.net.mark_output(result)


def video_encoder(graph):
    root = "video_model."
    backbone = root + "vision_model."
    spatial = backbone + "spatial_embeddings."
    patch = spatial + "patch_embeddings.projection."
    pixels = graph.net.add_input("pixels", trt.float32, (c.FRAMES, 3, c.IMAGE, c.IMAGE))
    weight = graph.weight(patch + "weight", (c.WIDTH, 3, 1, c.PATCH, c.PATCH))[:, :, 0]
    weight = np.ascontiguousarray(weight, dtype=graph.dtype)
    bias = np.ascontiguousarray(graph.weight(patch + "bias", (c.WIDTH,)), dtype=graph.dtype)
    graph.constants.extend((weight, bias))
    conv = graph.net.add_convolution_nd(
        graph.cast(pixels, graph.work), c.WIDTH, (c.PATCH, c.PATCH), weight, bias
    )
    conv.stride_nd = (c.PATCH, c.PATCH)
    rows = graph.reshape(conv.get_output(0), (c.FRAMES, c.WIDTH, c.PATCHES), second=(0, 2, 1))
    positions = graph.weight(spatial + "position_embeddings", (1, c.PATCHES, c.WIDTH))
    rows = graph.encoder(
        graph.add(rows, graph.constant(positions)), backbone + "spatial_layers", c.SPATIAL_LAYERS
    )
    rows = graph.norm(rows, backbone + "layernorm1")
    rows = graph.reshape(rows, (c.FRAMES, c.PATCHES, c.WIDTH), second=(1, 0, 2))
    positions = graph.weight(
        backbone + "temporal_embeddings.position_embeddings", (1, c.FRAMES, c.WIDTH)
    )
    rows = graph.encoder(
        graph.add(rows, graph.constant(positions)), backbone + "temporal_layers", c.TEMPORAL_LAYERS
    )
    rows = graph.norm(rows, backbone + "layernorm2")
    rows = graph.reshape(rows, (1, c.FRAMES * c.PATCHES, c.WIDTH), first=(1, 0, 2))
    rows = graph.encoder(rows, root + "auxiliary_layers", c.AUXILIARY_LAYERS)
    head_size = c.INTERMEDIATE // c.HEADS
    scale = graph.weight(root + "head.per_dim_scale", (head_size,))
    scale = np.logaddexp(np.float32(0), scale) * np.float32(1.442695041 / head_size**0.5)
    query = graph.constant(graph.weight(root + "head.pooling_attention_query", (1, 1, c.WIDTH)))
    pooled = graph.attention(query, rows, root + "head", head_size=head_size, pool_scale=scale)
    graph.embedding(graph.norm(pooled, root + "head_layernorm"))


def text_encoder(graph):
    root = "text_model."
    prefix = root + "embeddings."
    ids = graph.net.add_input("ids", trt.int32, (c.TOKENS,))
    # The runtime supplies a finite FP32 additive mask for padded key positions.
    padding = graph.net.add_input("padding", trt.float32, (1, 1, 1, c.TOKENS + 1))
    mask = graph.op(graph.constant(c.attention_mask(), np.float32), padding, EW.MIN)
    if graph.work == trt.float16:
        mask = graph.op(mask, graph.scalar(FP16_MASK, 4, np.float32), EW.MAX)
        mask = graph.cast(mask, trt.float16)
    table = graph.constant(graph.weight(prefix + "token_embedding.weight", (c.VOCAB, c.WIDTH)))
    rows = graph.net.add_gather(table, ids, 0).get_output(0)
    rows = graph.reshape(rows, (1, c.TOKENS, c.WIDTH))
    positions = graph.weight(prefix + "position_embedding", (c.TOKENS, c.WIDTH))
    rows = graph.add(graph.scale(rows, c.WIDTH**0.5), graph.constant(positions[None]))
    cls = graph.weight(prefix + "cls_emb", (1, 1, c.WIDTH)) * np.float32(c.WIDTH**0.5)
    concat = graph.net.add_concatenation([rows, graph.constant(cls)])
    concat.axis = 1
    rows = graph.encoder(concat.get_output(0), root + "layers", c.TEXT_LAYERS, text=True, mask=mask)
    pooled = graph.net.add_slice(rows, (0, c.TOKENS, 0), (1, 1, c.WIDTH), (1, 1, 1)).get_output(0)
    graph.embedding(graph.norm(pooled, root + "layernorm"))


def build_plan(weights, populate, verbose, precision="fp32"):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    config = builder.create_builder_config()
    config.builder_optimization_level = 3
    config.clear_flag(trt.BuilderFlag.TF32)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    graph = Graph(network, weights, np.float16 if precision == "fp16" else np.float32)
    populate(graph)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError(f"VideoPrism TensorRT build failed for {populate.__name__}")
    return bytes(plan)

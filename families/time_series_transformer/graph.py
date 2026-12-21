# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TensorRT graph for the FP32 encoder and the fixed-horizon causal decoder."""

import numpy as np
import tensorrt as trt

from .model import CONTEXT, HEADS, HIDDEN, HORIZON, LAGS, LAYERS, NUMERIC_FEATURES


class Graph:
    def __init__(self, network, weights):
        self.network = network
        self.weights = weights
        self.constants = []

    def constant(self, value):
        array = np.ascontiguousarray(value)
        self.constants.append(array)
        return self.network.add_constant(array.shape, array).get_output(0)

    def add(self, left, right):
        return self.network.add_elementwise(left, right, trt.ElementWiseOperation.SUM).get_output(0)

    def layout(self, tensor, shape, order):
        layer = self.network.add_shuffle(tensor)
        layer.reshape_dims = shape
        layer.second_transpose = order
        return layer.get_output(0)

    def matmul(self, left, right, *, transpose_right=False):
        operation = trt.MatrixOperation.TRANSPOSE if transpose_right else trt.MatrixOperation.NONE
        return self.network.add_matrix_multiply(
            left, trt.MatrixOperation.NONE, right, operation
        ).get_output(0)

    def linear(self, tensor, name, *, bias=True):
        value = self.matmul(
            tensor, self.constant(self.weights[name + ".weight"][None]), transpose_right=True
        )
        return (
            self.add(value, self.constant(self.weights[name + ".bias"][None, None]))
            if bias
            else value
        )

    def norm(self, tensor, name):
        layer = self.network.add_normalization(
            tensor,
            self.constant(self.weights[name + ".weight"][None, None]),
            self.constant(self.weights[name + ".bias"][None, None]),
            1 << 2,
        )
        layer.epsilon = 1e-5
        return layer.get_output(0)

    def attention(self, queries, memory, name, mask=None):
        width = HIDDEN // HEADS

        def split(tensor, projection):
            return self.layout(
                self.linear(tensor, f"{name}.{projection}_proj"),
                (1, tensor.shape[1], HEADS, width),
                (0, 2, 1, 3),
            )

        query = split(queries, "q")
        key = split(memory, "k")
        value = split(memory, "v")
        scale = self.constant(np.full((1, 1, 1, 1), width**-0.5, dtype=np.float32))
        query = self.network.add_elementwise(
            query, scale, trt.ElementWiseOperation.PROD
        ).get_output(0)
        scores = self.matmul(query, key, transpose_right=True)
        if mask is not None:
            scores = self.add(scores, mask)
        softmax = self.network.add_softmax(scores)
        softmax.axes = 1 << 3
        mixed = self.matmul(softmax.get_output(0), value)
        layer = self.network.add_shuffle(mixed)
        layer.first_transpose = (0, 2, 1, 3)
        layer.reshape_dims = (1, queries.shape[1], HIDDEN)
        return self.linear(layer.get_output(0), name + ".out_proj")

    def embed(self, numeric, category, stack, offset, steps):
        embedding = self.constant(self.weights["model.embedder.embedders.0.weight"])
        embedding = self.network.add_gather(embedding, category, 0).get_output(0)
        repeated = self.network.add_slice(
            embedding, (0, 0, 0), (1, steps, embedding.shape[2]), (1, 0, 1)
        ).get_output(0)
        split = len(LAGS)
        lagged = self.network.add_slice(numeric, (0, 0, 0), (1, steps, split), (1, 1, 1))
        features = self.network.add_slice(
            numeric, (0, 0, split), (1, steps, NUMERIC_FEATURES - split), (1, 1, 1)
        )
        joined = self.network.add_concatenation(
            [lagged.get_output(0), repeated, features.get_output(0)]
        )
        joined.axis = 2
        values = self.linear(
            joined.get_output(0), stack + ".value_embedding.value_projection", bias=False
        )
        positions = self.weights[stack + ".embed_positions.weight"][offset : offset + steps]
        return self.norm(
            self.add(values, self.constant(positions[None])), stack + ".layernorm_embedding"
        )

    def transformer(self, hidden, stack, *, memory=None):
        mask = None
        if memory is not None:
            future = np.triu(np.ones((HORIZON, HORIZON), dtype=bool), k=1)
            mask = self.constant(np.where(future, -np.inf, 0.0).astype(np.float32)[None, None])
        for layer in range(LAYERS):
            name = f"{stack}.layers.{layer}"
            attention = self.attention(hidden, hidden, name + ".self_attn", mask)
            hidden = self.norm(self.add(hidden, attention), name + ".self_attn_layer_norm")
            if memory is not None:
                attention = self.attention(hidden, memory, name + ".encoder_attn")
                hidden = self.norm(self.add(hidden, attention), name + ".encoder_attn_layer_norm")
            inner = self.linear(hidden, name + ".fc1")
            gelu = self.network.add_activation(inner, trt.ActivationType.GELU_ERF).get_output(0)
            hidden = self.norm(
                self.add(hidden, self.linear(gelu, name + ".fc2")), name + ".final_layer_norm"
            )
        return hidden


def compile_engine(weights, *, decoder, verbose):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.clear_flag(trt.BuilderFlag.TF32)
    options.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 256 * 1024**2)
    graph = Graph(network, weights)
    name, steps, offset = ("decoder", HORIZON, CONTEXT) if decoder else ("encoder", CONTEXT, 0)
    stack = f"model.{name}"
    numeric = network.add_input("numeric", trt.float32, (1, steps, NUMERIC_FEATURES))
    category = network.add_input("category", trt.int32, (1, 1))
    hidden = graph.embed(numeric, category, stack, offset, steps)
    if decoder:
        memory = network.add_input("encoder_hidden", trt.float32, (1, CONTEXT, HIDDEN))
        hidden = graph.transformer(hidden, stack, memory=memory)
        # The Student-T head's location is its conditional mean in normalized units.
        prediction = graph.linear(hidden, "parameter_projection.proj.1")
        prediction.name = "normalized_mean"
    else:
        prediction = graph.transformer(hidden, stack)
        prediction.name = "encoder_hidden"
    network.mark_output(prediction)
    plan = builder.build_serialized_network(network, options)
    if plan is None:
        raise RuntimeError(f"Time Series Transformer {name} engine build failed")
    return bytes(plan)

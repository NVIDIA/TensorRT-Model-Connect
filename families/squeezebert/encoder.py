# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly typed SqueezeBERT TensorRT encoder graph."""

import math

import numpy as np
import tensorrt as trt

from .config import Config


class Encoder:
    def __init__(self, network, config: Config, weights: dict, seq_len: int):
        self.network = network
        self.config = config
        self.weights = weights
        self.seq_len = seq_len

    def constant(self, values, dtype=np.float32):
        array = np.ascontiguousarray(values, dtype=dtype)
        return self.network.add_constant(array.shape, array).get_output(0)

    def shuffle(self, tensor, shape=None, order=None):
        layer = self.network.add_shuffle(tensor)
        if order is not None:
            layer.first_transpose = order
        if shape is not None:
            layer.reshape_dims = shape
        return layer.get_output(0)

    def add(self, left, right):
        return self.network.add_elementwise(left, right, trt.ElementWiseOperation.SUM).get_output(0)

    def norm(self, hidden, key, epsilon):
        channels = self.config.hidden_size
        scale = self.constant(self.weights[key + ".weight"].reshape(channels, 1))
        bias = self.constant(self.weights[key + ".bias"].reshape(channels, 1))
        layer = self.network.add_normalization_v2(hidden, scale, bias, 1)
        layer.epsilon = epsilon
        return layer.get_output(0)

    def embed(self, token_ids):
        word = self.constant(self.weights["embeddings.word_embeddings.weight"])
        tokens = self.network.add_gather(word, token_ids, 0).get_output(0)
        position = self.weights["embeddings.position_embeddings.weight"][: self.seq_len]
        segment = self.weights["embeddings.token_type_embeddings.weight"][0:1]
        result = self.add(self.add(tokens, self.constant(position)), self.constant(segment))
        return self.norm(
            self.shuffle(result, order=(1, 0)),
            "embeddings.LayerNorm",
            self.config.layer_norm_eps,
        )

    def project(self, hidden, key, groups):
        kernel = self.weights[key + ".weight"][..., None]
        channels = kernel.shape[0]
        source = self.shuffle(hidden, (1, hidden.shape[0], 1, self.seq_len))
        convolution = self.network.add_convolution_nd(
            source, channels, (1, 1), kernel, self.weights[key + ".bias"]
        )
        convolution.num_groups = groups
        return self.shuffle(convolution.get_output(0), (channels, self.seq_len))

    def attention(self, hidden, key, mask):
        config = self.config
        depth = config.hidden_size // config.num_attention_heads
        heads = (config.num_attention_heads, depth, self.seq_len)
        query = self.shuffle(self.project(hidden, key + ".query", config.q_groups), heads)
        key_heads = self.shuffle(self.project(hidden, key + ".key", config.k_groups), heads)
        value = self.shuffle(self.project(hidden, key + ".value", config.v_groups), heads)
        return self.attention_context(query, key_heads, value, mask, depth)

    def attention_context(self, query, keys, values, mask, depth):
        # Scale in float32 before the product and keep the reduction and softmax in float32.
        scale = self.constant(np.full((1, 1, 1), 1.0 / math.sqrt(depth)))
        scaled = self.network.add_elementwise(query, scale, trt.ElementWiseOperation.PROD)
        matrix = trt.MatrixOperation
        scores = self.network.add_matrix_multiply(
            scaled.get_output(0), matrix.TRANSPOSE, keys, matrix.NONE
        ).get_output(0)
        floor = self.constant(np.full((1, 1, 1), np.finfo(np.float32).min))
        masked = self.network.add_select(mask, scores, floor).get_output(0)
        softmax = self.network.add_softmax(masked)
        softmax.axes = 1 << 2
        context = self.network.add_matrix_multiply(
            values, matrix.NONE, softmax.get_output(0), matrix.TRANSPOSE
        ).get_output(0)
        return self.shuffle(context, (self.config.hidden_size, self.seq_len))

    def block(self, hidden, index, mask):
        config = self.config
        block = f"encoder.layers.{index}."
        attended = self.attention(hidden, block + "attention", mask)
        projected = self.project(
            attended, block + "post_attention.conv1d", config.post_attention_groups
        )
        # The reference uses a fixed epsilon in the encoder blocks.
        post_attention = self.norm(
            self.add(hidden, projected), block + "post_attention.layernorm", 1e-12
        )
        intermediate = self.project(
            post_attention, block + "intermediate.conv1d", config.intermediate_groups
        )
        activated = self.network.add_activation(intermediate, trt.ActivationType.GELU_ERF)
        output = self.project(
            activated.get_output(0), block + "output.conv1d", config.output_groups
        )
        return self.norm(self.add(post_attention, output), block + "output.layernorm", 1e-12)

    def pool(self, features):
        hidden = self.config.hidden_size
        cls = self.network.add_slice(features, (0, 0), (1, hidden), (1, 1)).get_output(0)
        weight = self.constant(self.weights["pooler.dense.weight"])
        bias = self.constant(self.weights["pooler.dense.bias"].reshape(1, hidden))
        projection = self.network.add_matrix_multiply(
            cls, trt.MatrixOperation.NONE, weight, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        pooled = self.network.add_activation(self.add(projection, bias), trt.ActivationType.TANH)
        return self.shuffle(pooled.get_output(0), (hidden,))

    def build(self):
        ids = self.network.add_input("input_ids", trt.int32, (self.seq_len,))
        keep = self.network.add_input("attention_mask", trt.int32, (self.seq_len,))
        keep_bool = self.network.add_cast(keep, trt.bool).get_output(0)
        mask = self.shuffle(keep_bool, (1, 1, self.seq_len))
        state = self.embed(ids)
        for index in range(self.config.num_hidden_layers):
            state = self.block(state, index, mask)
        features = self.shuffle(state, order=(1, 0))
        pooled = self.pool(features)
        for name, output in (("last_hidden_state", features), ("pooler_output", pooled)):
            output.name = name
            self.network.mark_output(output)


def build_engine(config: Config, weights: dict, seq_len: int, *, verbose: bool) -> bytes:
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.clear_flag(trt.BuilderFlag.TF32)
    encoder = Encoder(network, config, weights, seq_len)
    encoder.build()
    plan = builder.build_serialized_network(network, options)
    if plan is None:
        raise RuntimeError("SqueezeBERT TensorRT engine build failed")
    return bytes(plan)

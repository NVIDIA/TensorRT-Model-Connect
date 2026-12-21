# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The DETR query decoder and semantic head of MaskFormer."""

import math

import numpy as np

from . import graph as g
from .config import DECODER_HEADS, DECODER_LAYERS, HIDDEN_SIZE, NORM_EPS, NUM_LABELS, QUERIES

PREFIX = "model.transformer_module"


def sine_position(height: int, width: int) -> np.ndarray:
    """The all-valid, row-major DETR position embedding for one image."""

    components = HIDDEN_SIZE // 2
    frequencies = np.float32(10000.0) ** (
        2 * (np.arange(components, dtype=np.float32) // 2) / components
    )

    def axis_embedding(length: int) -> np.ndarray:
        positions = np.arange(1, length + 1, dtype=np.float32)
        positions = positions / (np.float32(length) + np.float32(1e-6)) * np.float32(2 * math.pi)
        phases = positions[:, None] / frequencies
        phases[:, 0::2] = np.sin(phases[:, 0::2])
        phases[:, 1::2] = np.cos(phases[:, 1::2])
        return phases

    rows = np.broadcast_to(axis_embedding(height)[:, None], (height, width, components))
    cols = np.broadcast_to(axis_embedding(width)[None], (height, width, components))
    return np.concatenate((rows, cols), axis=-1).reshape(1, height * width, HIDDEN_SIZE)


def _linear(network, tensor, weights, prefix):
    return g.linear(network, tensor, weights[f"{prefix}.weight"], weights[f"{prefix}.bias"])


def _norm(network, tensor, weights, prefix):
    return g.layer_norm(
        network, tensor, weights[f"{prefix}.weight"], weights[f"{prefix}.bias"], NORM_EPS
    )


def _attention(network, query, key, value, weights, prefix):
    query = _linear(network, query, weights, f"{prefix}.q_proj")
    query = g.mul(
        network, query, g.scalar_like(network, (HIDDEN_SIZE // DECODER_HEADS) ** -0.5, query)
    )
    query = g.split_heads(network, query, DECODER_HEADS)
    key = g.split_heads(network, _linear(network, key, weights, f"{prefix}.k_proj"), DECODER_HEADS)
    value = g.split_heads(
        network, _linear(network, value, weights, f"{prefix}.v_proj"), DECODER_HEADS
    )
    scores = g.matmul(network, query, key, transpose_right=True)
    context = g.matmul(network, g.softmax(network, scores, 3), value)
    return _linear(network, g.merge_heads(network, context), weights, f"{prefix}.out_proj")


def _decode(network, image, weights):
    _, _, height, width = g.shape(image)
    image = g.conv2d(
        network,
        image,
        weights[f"{PREFIX}.input_projection.weight"],
        weights[f"{PREFIX}.input_projection.bias"],
    )
    memory = g.tokens_from_nchw(network, image)
    positioned_memory = g.add(
        network, memory, g.constant_like(network, sine_position(height, width), memory)
    )
    query_position = g.constant_like(
        network, weights[f"{PREFIX}.queries_embedder.weight"][None], memory
    )
    hidden = g.constant_like(network, np.zeros((1, QUERIES, HIDDEN_SIZE)), memory)
    for index in range(DECODER_LAYERS):
        prefix = f"{PREFIX}.decoder.layers.{index}"
        posed = g.add(network, hidden, query_position)
        attended = _attention(network, posed, posed, hidden, weights, f"{prefix}.self_attn")
        hidden = _norm(
            network, g.add(network, hidden, attended), weights, f"{prefix}.self_attn_layer_norm"
        )
        posed = g.add(network, hidden, query_position)
        attended = _attention(
            network, posed, positioned_memory, memory, weights, f"{prefix}.encoder_attn"
        )
        hidden = _norm(
            network, g.add(network, hidden, attended), weights, f"{prefix}.encoder_attn_layer_norm"
        )
        feedforward = g.relu(network, _linear(network, hidden, weights, f"{prefix}.fc1"))
        feedforward = _linear(network, feedforward, weights, f"{prefix}.fc2")
        hidden = _norm(
            network, g.add(network, hidden, feedforward), weights, f"{prefix}.final_layer_norm"
        )
    return _norm(network, hidden, weights, f"{PREFIX}.decoder.layernorm")


def build_semantic_scores(network, last_feature, mask_features, weights):
    queries = _decode(network, last_feature, weights)
    classes = _linear(network, queries, weights, "class_predictor")
    # Include the null class in the normalization and drop it from the output.
    probabilities = g.slice_static(
        network, g.softmax(network, classes, 2), (0, 0, 0), (1, QUERIES, NUM_LABELS)
    )
    masks = queries
    for index in range(3):
        masks = _linear(network, masks, weights, f"mask_embedder.{index}.0")
        if index < 2:
            masks = g.relu(network, masks)
    _, channels, height, width = g.shape(mask_features)
    pixels = g.reshape(network, mask_features, (1, channels, height * width))
    mask_probabilities = g.sigmoid(network, g.matmul(network, masks, pixels))
    scores = g.matmul(network, probabilities, mask_probabilities, transpose_left=True)
    return g.reshape(network, scores, (1, NUM_LABELS, height, width))

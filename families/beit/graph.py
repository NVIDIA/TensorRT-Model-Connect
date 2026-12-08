# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly typed FP32 DiT Base encoder and image-classification head."""

import math

import numpy as np
import tensorrt as trt

from .config import HEADS, IMAGE_SIZE, LAYERS, PATCH_COUNT, PATCH_SIZE, WIDTH


def _constant(network, data):
    array = np.ascontiguousarray(data, dtype=np.float32)
    return network.add_constant(array.shape, array).get_output(0)


def _add(network, left, right):
    return network.add_elementwise(left, right, trt.ElementWiseOperation.SUM).get_output(0)


def _multiply(network, left, right):
    return network.add_elementwise(left, right, trt.ElementWiseOperation.PROD).get_output(0)


def _linear(network, source, weights, name, *, bias=True):
    projected = network.add_matrix_multiply(
        source,
        trt.MatrixOperation.NONE,
        _constant(network, weights[f"{name}.weight"]),
        trt.MatrixOperation.TRANSPOSE,
    ).get_output(0)
    if bias:
        projected = _add(network, projected, _constant(network, weights[f"{name}.bias"][None, :]))
    return projected


def _layer_norm(network, source, weights, name, eps):
    layer = network.add_normalization(
        source,
        _constant(network, weights[f"{name}.weight"][None, :]),
        _constant(network, weights[f"{name}.bias"][None, :]),
        1 << 1,
    )
    layer.epsilon = eps
    return layer.get_output(0)


def _gelu(network, source):
    scaled = _multiply(network, source, _constant(network, [[1 / math.sqrt(2)]]))
    erf = network.add_unary(scaled, trt.UnaryOperation.ERF).get_output(0)
    gate = _add(network, erf, _constant(network, [[1.0]]))
    return _multiply(network, _multiply(network, source, _constant(network, [[0.5]])), gate)


def _attention(network, source, weights, block):
    tokens = PATCH_COUNT + 1
    head_dim = WIDTH // HEADS
    projections = []
    for name in ("query", "key", "value"):
        projection = _linear(
            network, source, weights, f"{block}.attention.attention.{name}", bias=name != "key"
        )
        shuffle = network.add_shuffle(projection)
        shuffle.reshape_dims = (tokens, HEADS, head_dim)
        shuffle.second_transpose = (1, 0, 2)
        projections.append(shuffle.get_output(0))
    query, key, value = projections
    query = _multiply(network, query, _constant(network, [[[1 / math.sqrt(head_dim)]]]))
    scores = network.add_matrix_multiply(
        query, trt.MatrixOperation.NONE, key, trt.MatrixOperation.TRANSPOSE
    ).get_output(0)
    probabilities = network.add_softmax(scores)
    probabilities.axes = 1 << 2
    context = network.add_matrix_multiply(
        probabilities.get_output(0), trt.MatrixOperation.NONE, value, trt.MatrixOperation.NONE
    ).get_output(0)
    merged = network.add_shuffle(context)
    merged.first_transpose = (1, 0, 2)
    merged.reshape_dims = (tokens, WIDTH)
    return _linear(network, merged.get_output(0), weights, f"{block}.attention.output.dense")


def _embed(network, pixels, weights):
    projection = "beit.embeddings.patch_embeddings.projection"
    patches = network.add_convolution_nd(
        pixels,
        WIDTH,
        (PATCH_SIZE, PATCH_SIZE),
        trt.Weights(weights[f"{projection}.weight"]),
        trt.Weights(weights[f"{projection}.bias"]),
    )
    patches.stride_nd = (PATCH_SIZE, PATCH_SIZE)
    rows = network.add_shuffle(patches.get_output(0))
    rows.reshape_dims = (WIDTH, PATCH_COUNT)
    rows.second_transpose = (1, 0)
    cls = _constant(network, weights["beit.embeddings.cls_token"][0])
    tokens = network.add_concatenation([cls, rows.get_output(0)])
    tokens.axis = 0
    return _add(
        network,
        tokens.get_output(0),
        _constant(network, weights["beit.embeddings.position_embeddings"][0]),
    )


def _encode(network, hidden, weights, eps):
    for index in range(LAYERS):
        block = f"beit.encoder.layer.{index}"
        attn_input = _layer_norm(network, hidden, weights, f"{block}.layernorm_before", eps)
        branch = _attention(network, attn_input, weights, block)
        hidden = _add(
            network,
            hidden,
            _multiply(network, branch, _constant(network, weights[f"{block}.lambda_1"][None, :])),
        )
        mlp_input = _layer_norm(network, hidden, weights, f"{block}.layernorm_after", eps)
        intermediate = _linear(network, mlp_input, weights, f"{block}.intermediate.dense")
        branch = _linear(network, _gelu(network, intermediate), weights, f"{block}.output.dense")
        hidden = _add(
            network,
            hidden,
            _multiply(network, branch, _constant(network, weights[f"{block}.lambda_2"][None, :])),
        )
    return hidden


def build_engine(config, weights, verbose):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    builder_config = builder.create_builder_config()
    builder_config.builder_optimization_level = 3
    builder_config.clear_flag(trt.BuilderFlag.TF32)
    pixels = network.add_input("pixel_values", trt.float32, (1, 3, IMAGE_SIZE, IMAGE_SIZE))
    hidden = _encode(network, _embed(network, pixels, weights), weights, config.eps)
    # The classifier pools only patch rows, then normalizes the pooled vector.
    patches = network.add_slice(hidden, (1, 0), (PATCH_COUNT, WIDTH), (1, 1)).get_output(0)
    pooled = network.add_reduce(patches, trt.ReduceOperation.AVG, 1, True).get_output(0)
    normalized = _layer_norm(network, pooled, weights, "beit.pooler.layernorm", config.eps)
    logits = _linear(network, normalized, weights, "classifier")
    if tuple(logits.shape) != (1, len(config.labels)) or logits.dtype != trt.float32:
        raise RuntimeError("BEiT graph returned unexpected classifier I/O")
    logits.name = "logits"
    network.mark_output(logits)

    plan = builder.build_serialized_network(network, builder_config)
    if plan is None:
        raise RuntimeError("BEiT engine build failed")
    return bytes(plan)

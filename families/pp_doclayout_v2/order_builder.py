# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The PP-DocLayoutV2 spatial transformer and pairwise reading-order head."""

import numpy as np
import tensorrt as trt

from . import graph as g
from .config import QUERIES, relation_frequencies

_TOKENS = QUERIES + 2
_WIDTH = 512
_HEADS = 8
_HEAD_DIM = _WIDTH // _HEADS
_ROOT = "reading_order"
_E = trt.ElementWiseOperation
_U = trt.UnaryOperation


def _elementwise(net, op, left, right):
    return net.add_elementwise(left, right, op).get_output(0)


def _reshape(net, x, dims, *, pre=None, post=None):
    layer = net.add_shuffle(x)
    if pre is not None:
        layer.first_transpose = pre
    layer.reshape_dims = dims
    if post is not None:
        layer.second_transpose = post
    return layer.get_output(0)


def _slice(net, x, starts, sizes):
    return net.add_slice(x, starts, sizes, (1,) * len(starts)).get_output(0)


def _linear(net, x, weights, prefix):
    return g.add_linear(net, x, weights[f"{prefix}.weight"], weights[f"{prefix}.bias"])


def _norm(net, x, weights, prefix):
    return g.add_layer_norm(net, x, weights[f"{prefix}.weight"], weights[f"{prefix}.bias"], 1e-5)


def _lookup(net, indices, weights, key):
    table = weights[f"{key}.weight"]
    return net.add_gather(g.add_constant(net, table.shape, table), indices, 0).get_output(0)


def _embeddings(net, inputs, weights):
    root = f"{_ROOT}.embeddings"
    position = _lookup(net, inputs["position_ids"], weights, f"{root}.position_embeddings")
    tokens = _lookup(net, inputs["token_ids"], weights, f"{root}.word_embeddings")
    token_type = g.add_constant(
        net, (1, 1, _WIDTH), weights[f"{root}.token_type_embeddings.weight"]
    )
    coords = inputs["spatial_ids"]
    lookups = []
    for column, kind in enumerate(("x", "y", "x", "y", "h", "w")):
        idx = _slice(net, coords, (0, 0, column), (1, _TOKENS, 1))
        lookups.append(
            _lookup(
                net, _reshape(net, idx, (1, _TOKENS)), weights, f"{root}.{kind}_position_embeddings"
            )
        )
    spatial = _linear(net, g.concat(net, lookups, 2), weights, f"{root}.spatial_proj")
    labels = _lookup(net, inputs["label_ids"], weights, f"{_ROOT}.label_embeddings")
    labels = _linear(net, labels, weights, f"{_ROOT}.label_features_projection")
    # Only the two outer positions have no label projection. Padding within
    # the detector's 300 slots still follows the reference's remapped class.
    zero = g.add_constant(net, (1, 1, _WIDTH), np.zeros(_WIDTH, np.float32))
    labels = g.concat(net, [zero, labels, zero], 1)
    token = g.add_sum(net, tokens, token_type)
    joined = g.add_sum(net, g.add_sum(net, g.add_sum(net, token, position), spatial), labels)
    return _norm(net, joined, weights, f"{root}.norm")


def _relationship_bias(net, centers, extents, weights):
    centers_row = _reshape(net, centers, (1, _TOKENS, 1, 2))
    centers_col = _reshape(net, centers, (1, 1, _TOKENS, 2))
    extents_row = _reshape(net, extents, (1, _TOKENS, 1, 2))
    extents_col = _reshape(net, extents, (1, 1, _TOKENS, 2))
    epsilon = g.add_constant(net, (1, 1, 1, 1), [1e-5])
    ones = g.add_constant(net, (1, 1, 1, 1), [1.0])
    delta = net.add_unary(_elementwise(net, _E.SUB, centers_row, centers_col), _U.ABS).get_output(0)
    source_size = g.add_sum(net, extents_row, epsilon)
    target_size = g.add_sum(net, extents_col, epsilon)
    distance = g.add_sum(net, _elementwise(net, _E.DIV, delta, source_size), ones)
    ratio = _elementwise(net, _E.DIV, source_size, target_size)
    logs = net.add_unary(g.concat(net, [distance, ratio], 3), _U.LOG).get_output(0)
    scaled = _elementwise(net, _E.PROD, logs, g.add_constant(net, (1, 1, 1, 1), [100.0]))
    angles = _elementwise(
        net,
        _E.PROD,
        _reshape(net, scaled, (1, _TOKENS, _TOKENS, 4, 1)),
        g.add_constant(net, (1, 1, 1, 1, 8), relation_frequencies()),
    )
    sine = net.add_unary(angles, _U.SIN).get_output(0)
    cosine = net.add_unary(angles, _U.COS).get_output(0)
    relations = _reshape(
        net, g.concat(net, [sine, cosine], 4), (1, _TOKENS, _TOKENS, 64), post=(0, 3, 1, 2)
    )
    root = f"{_ROOT}.encoder.rel_bias_module.pos_proj"
    return g.add_conv2d(net, relations, weights[f"{root}.weight"], weights[f"{root}.bias"])


def _attention(net, hidden, bias, weights, prefix):
    parts = [
        _reshape(
            net,
            _linear(net, hidden, weights, f"{prefix}.{name}"),
            (1, _TOKENS, _HEADS, _HEAD_DIM),
            post=(0, 2, 1, 3),
        )
        for name in ("query", "key", "value")
    ]
    query, key, value = parts
    query = _elementwise(net, _E.PROD, query, g.add_constant(net, (1, 1, 1, 1), [0.125]))
    scores = net.add_matrix_multiply(
        query, trt.MatrixOperation.NONE, key, trt.MatrixOperation.TRANSPOSE
    ).get_output(0)
    softmax = net.add_softmax(g.add_sum(net, scores, bias))
    softmax.axes = 1 << 3
    context = net.add_matrix_multiply(
        softmax.get_output(0), trt.MatrixOperation.NONE, value, trt.MatrixOperation.NONE
    ).get_output(0)
    return _reshape(net, context, (1, _TOKENS, _WIDTH), pre=(0, 2, 1, 3))


def build_order(net, weights):
    inputs = {
        "token_ids": net.add_input("token_ids", trt.int32, (1, _TOKENS)),
        "position_ids": net.add_input("position_ids", trt.int32, (1, _TOKENS)),
        "spatial_ids": net.add_input("spatial_ids", trt.int32, (1, _TOKENS, 6)),
        "label_ids": net.add_input("label_ids", trt.int32, (1, QUERIES)),
    }
    centers = net.add_input("centers", trt.float32, (1, _TOKENS, 2))
    extents = net.add_input("extents", trt.float32, (1, _TOKENS, 2))
    mask = net.add_input("attention_mask", trt.float32, (1, 1, 1, _TOKENS))
    bias = g.add_sum(net, _relationship_bias(net, centers, extents, weights), mask)
    hidden = _embeddings(net, inputs, weights)
    for index in range(6):
        layer = f"{_ROOT}.encoder.layer.{index}"
        attended = _attention(net, hidden, bias, weights, f"{layer}.attention.self")
        attended = _linear(net, attended, weights, f"{layer}.attention.output.dense")
        hidden = _norm(
            net, g.add_sum(net, hidden, attended), weights, f"{layer}.attention.output.norm"
        )
        expanded = g.add_gelu(net, _linear(net, hidden, weights, f"{layer}.intermediate.dense"))
        projected = _linear(net, expanded, weights, f"{layer}.output.dense")
        hidden = _norm(net, g.add_sum(net, hidden, projected), weights, f"{layer}.output.norm")

    regions = _slice(net, hidden, (0, 1, 0), (1, QUERIES, _WIDTH))
    projection = _linear(net, regions, weights, f"{_ROOT}.relative_head.dense")
    query = _slice(net, projection, (0, 0, 0), (1, QUERIES, 64))
    key = _slice(net, projection, (0, 0, 64), (1, QUERIES, 64))
    query = _elementwise(net, _E.PROD, query, g.add_constant(net, (1, 1, 1), [0.125]))
    scores = net.add_matrix_multiply(
        query, trt.MatrixOperation.NONE, key, trt.MatrixOperation.TRANSPOSE
    ).get_output(0)
    # Host vote accumulation reads only the strict upper triangle.
    return [("order_logits", scores)]

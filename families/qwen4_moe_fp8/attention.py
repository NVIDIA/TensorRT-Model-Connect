# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Block selection and grouped attention at one physical cache position."""

import numpy as np
import tensorrt as trt

from .config import (
    ATTENTION_HEADS,
    ATTENTION_WIDTH,
    INDEX_BUDGET,
    INDEX_GROUP,
    INDEX_HEADS,
    INDEX_WIDTH,
    KV_HEADS,
    ROPE_WIDTH,
    WIDTH,
)


def _columns(g, values, start, stop):
    return g.gather(
        values, g.constant(np.arange(start, stop, dtype=np.int32)), len(values.shape) - 1
    )


def _rotate(g, values, angles):
    half = ROPE_WIDTH // 2
    outer, heads, width = tuple(values.shape)
    left = _columns(g, g.f32(values), 0, half)
    right = _columns(g, g.f32(values), half, ROPE_WIDTH)
    # The host retains cos and sin for each physical token in its own M-RoPE coordinates.
    cosine = g.round_bf16(g.reshape(_columns(g, angles, 0, half), (outer, 1, half)))
    sine = g.round_bf16(g.reshape(_columns(g, angles, half, ROPE_WIDTH), (outer, 1, half)))
    a = g.elt(
        g.round_bf16(g.elt(left, cosine, "PROD")),
        g.round_bf16(g.elt(right, sine, "PROD")),
        "SUB",
    )
    b = g.elt(
        g.round_bf16(g.elt(right, cosine, "PROD")),
        g.round_bf16(g.elt(left, sine, "PROD")),
        "SUM",
    )
    return g.concat([g.bf16(a), g.bf16(b), _columns(g, values, ROPE_WIDTH, width)], 2)


def _valid_keys(g, scores, position, capacity):
    groups = capacity // INDEX_GROUP
    ids = np.arange(capacity, dtype=np.int32)
    group_ids = g.constant(np.arange(groups, dtype=np.int32).reshape(1, groups))
    complete_count = g.elt(
        g.elt(position, g.constant(1, np.int32), "SUM"),
        g.constant(INDEX_GROUP, np.int32),
        "FLOOR_DIV",
    )
    eligible = g.elt(group_ids, complete_count, "LESS")
    budget = INDEX_BUDGET // INDEX_GROUP
    if groups > budget:
        ranked = g.select(eligible, scores, g.constant(-np.inf, np.float32))
        selected = g.network.add_topk(ranked, trt.TopKOperation.MAX, budget, 1 << 1).get_output(1)
        zeros = g.constant(np.zeros((1, groups), np.int32))
        ones = g.constant(np.ones((1, budget), np.int32))
        update = g.network.add_scatter(zeros, selected, ones, trt.ScatterMode.ELEMENT)
        update.axis = 1
        eligible = g.elt(eligible, g.cast(update.get_output(0), trt.bool), "AND")
    by_group = g.gather(eligible, g.constant(ids // INDEX_GROUP), axis=1)
    tail = g.elt(g.constant((ids // INDEX_GROUP).reshape(1, capacity)), complete_count, "EQUAL")
    causal = g.unary(g.elt(g.constant(ids.reshape(1, capacity)), position, "GREATER"), "NOT")
    return g.elt(by_group, g.elt(tail, causal, "AND"), "OR")


def sparse_attention(g, hidden, position, rotary, old_key, old_value, old_index, name, eps):
    capacity = old_key.shape[0]
    groups = capacity // INDEX_GROUP
    kv_width = KV_HEADS * ATTENTION_WIDTH
    q_width = ATTENTION_HEADS * ATTENTION_WIDTH
    index_queries = INDEX_HEADS * INDEX_WIDTH
    query_group = ATTENTION_HEADS // KV_HEADS
    physical = g.reshape(position, (1, 1))
    angles = g.gather(rotary, position)

    def project(suffix, out_features, in_features=WIDTH, values=hidden):
        output = g.linear(values, f"{name}.{suffix}.weight", (out_features, in_features))
        return g.bf16(output)

    def norm(values, suffix):
        width = values.shape[-1]
        scale = g.reshape(g.f32(g.weight(f"{name}.{suffix}.weight", (width,))), (1, 1, width))
        gamma = g.elt(scale, g.constant(1.0, np.float32), "SUM")
        return g.bf16(g.rms(values, eps, 2, gamma))

    def append(old, current):
        return g.network.add_scatter(old, physical, current, trt.ScatterMode.ND).get_output(0)

    qg = g.reshape(project("q_proj", 2 * q_width), (1, ATTENTION_HEADS, 2 * ATTENTION_WIDTH))
    q = _rotate(g, norm(_columns(g, qg, 0, ATTENTION_WIDTH), "q_norm"), angles)
    gate = g.reshape(_columns(g, qg, ATTENTION_WIDTH, 2 * ATTENTION_WIDTH), (1, q_width))
    k = _rotate(
        g,
        norm(g.reshape(project("k_proj", kv_width), (1, KV_HEADS, ATTENTION_WIDTH)), "k_norm"),
        angles,
    )
    v = g.reshape(project("v_proj", kv_width), (1, KV_HEADS, ATTENTION_WIDTH))
    k, v = append(old_key, k), append(old_value, v)
    index = project("indexer.index_qk_proj", index_queries + INDEX_WIDTH)
    iq = g.reshape(_columns(g, index, 0, index_queries), (1, INDEX_HEADS, INDEX_WIDTH))
    iq = _rotate(g, norm(iq, "indexer.q_layernorm"), angles)
    ik = append(old_index, _columns(g, index, index_queries, index_queries + INDEX_WIDTH))
    block_keys = g.reshape(g.f32(ik), (groups, INDEX_GROUP, INDEX_WIDTH))
    pooled = g.bf16(g.reduce(block_keys, "AVG", 1, keepdims=True))
    group_angles = g.gather(rotary, g.constant(np.arange(0, capacity, INDEX_GROUP, dtype=np.int32)))
    compressed = _rotate(g, norm(pooled, "indexer.k_layernorm"), group_angles)
    score = g.matmul(
        g.reshape(g.f32(iq), (INDEX_HEADS, INDEX_WIDTH)),
        g.reshape(g.f32(compressed), (groups, INDEX_WIDTH)),
        transpose_right=True,
    )
    score = g.reduce(g.elt(score, g.constant(0, np.float32), "MAX"), "SUM", 0, keepdims=True)
    score = g.elt(score, g.constant(INDEX_WIDTH**-0.5, np.float32), "PROD")
    mask = _valid_keys(g, score, physical, capacity)

    query = g.reshape(g.f32(q), (KV_HEADS, query_group, ATTENTION_WIDTH))
    keys = g.transpose(g.f32(k), (1, 0, 2))
    logits = g.attention_scores(g.matmul(query, keys, transpose_right=True), ATTENTION_WIDTH**-0.5)
    logits = g.select(g.reshape(mask, (1, 1, capacity)), logits, g.constant(-np.inf, np.float32))
    probabilities = g.network.add_softmax(logits)
    probabilities.axes = 1 << 2
    context = g.matmul(g.round_bf16(probabilities.get_output(0)), g.transpose(g.f32(v), (1, 0, 2)))
    gated = g.elt(
        g.round_bf16(g.reshape(context, (1, q_width))), g.round_bf16(g.sigmoid(gate)), "PROD"
    )
    return project("o_proj", WIDTH, q_width, g.bf16(gated)), k, v, ik

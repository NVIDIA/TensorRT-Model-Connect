# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""mBART pre-normalized transformer decoder and its encoder-side projections."""

import numpy as np
import tensorrt as trt

from . import graph as g
from .config import Decoder

_PREFIX = "decoder.model.decoder"
_POSITION_OFFSET = 2


def cross_attention_inputs(network, encoder_rows, weights, dec: Decoder) -> None:
    seq, width = g.shape(encoder_rows)
    assert width == dec.hidden_size
    for kind, label in (("k", "cross_key"), ("v", "cross_value")):
        prefixes = [f"{_PREFIX}.layers.{i}.encoder_attn.{kind}_proj" for i in range(dec.num_layers)]
        matrix = np.concatenate([weights[f"{prefix}.weight"] for prefix in prefixes], axis=0)
        bias = np.concatenate([weights[f"{prefix}.bias"] for prefix in prefixes], axis=0)
        rows = g.linear(network, encoder_rows, matrix, bias)
        output = g.shuffle(
            network,
            rows,
            reshape=(seq, dec.num_layers, dec.num_heads, dec.head_dim),
            transpose=(1, 2, 0, 3),
        )
        output.name = label
        network.mark_output(output)


def _layer_cache(network, cache, index):
    _, heads, seq, width = g.shape(cache)
    return g.slice_static(network, cache, (index, 0, 0, 0), (1, heads, seq, width))


def _attend(network, query, key, value):
    scores = g.matmul(network, query, key, transpose_right=True)
    return g.matmul(network, g.softmax(network, scores, 3), value)


def _attend_with_cache(network, query, key, value, previous_key, previous_value, valid):
    _, heads, seq, _ = g.shape(previous_key)
    previous_scores = g.matmul(network, query, previous_key, transpose_right=True)
    masked = network.add_select(
        valid, previous_scores, g.scalar_like(network, -np.inf, 4, g.np_dtype(previous_scores))
    ).get_output(0)
    current = g.matmul(network, query, key, transpose_right=True)
    probs = g.softmax(network, g.concat(network, [masked, current], 3), 3)
    previous_probs = g.slice_static(network, probs, (0, 0, 0, 0), (1, heads, 1, seq))
    current_prob = g.slice_static(network, probs, (0, 0, 0, seq), (1, heads, 1, 1))
    previous = g.matmul(network, previous_probs, previous_value)
    return g.add(network, previous, g.mul(network, current_prob, value))


def _decoder_layer(network, hidden, weights, dec, index, caches, valid):
    prefix = f"{_PREFIX}.layers.{index}"
    past_key, past_value, cross_key, cross_value = [
        _layer_cache(network, cache, index) for cache in caches
    ]

    def project(source, name):
        return g.linear(
            network, source, weights[f"{prefix}.{name}.weight"], weights[f"{prefix}.{name}.bias"]
        )

    def norm(source, name):
        return g.layer_norm(
            network,
            source,
            weights[f"{prefix}.{name}.weight"],
            weights[f"{prefix}.{name}.bias"],
            dec.layer_norm_eps,
        )

    def heads(source, name):
        return g.split_heads(network, project(source, name), dec.num_heads)

    scale = g.scalar_like(network, dec.head_dim**-0.5, 4, g.np_dtype(hidden))
    source = norm(hidden, "self_attn_layer_norm")
    query = g.mul(network, heads(source, "self_attn.q_proj"), scale)
    key = heads(source, "self_attn.k_proj")
    value = heads(source, "self_attn.v_proj")
    context = _attend_with_cache(network, query, key, value, past_key, past_value, valid)
    hidden = g.add(network, hidden, project(g.merge_heads(network, context), "self_attn.out_proj"))

    source = norm(hidden, "encoder_attn_layer_norm")
    query = g.mul(network, heads(source, "encoder_attn.q_proj"), scale)
    context = _attend(network, query, cross_key, cross_value)
    hidden = g.add(
        network, hidden, project(g.merge_heads(network, context), "encoder_attn.out_proj")
    )

    source = norm(hidden, "final_layer_norm")
    inner = g.gelu(network, project(source, "fc1"))
    hidden = g.add(network, hidden, project(inner, "fc2"))
    return hidden, key, value


def decode(network, weights, dec: Decoder, encoder_seq: int, capacity: int, dtype) -> None:
    """One greedy step; the caches and the residual stream use ``dtype``, logits stay FP32."""
    work = g.TRT_DTYPES[dtype]
    token = network.add_input("token_id", trt.int32, (1,))
    position = network.add_input("position", trt.int32, (1,))
    cache_shape = (dec.num_layers, dec.num_heads, capacity, dec.head_dim)
    cross_shape = (dec.num_layers, dec.num_heads, encoder_seq, dec.head_dim)
    caches = (
        network.add_input("cache_key", work, cache_shape),
        network.add_input("cache_value", work, cache_shape),
        network.add_input("cross_key", work, cross_shape),
        network.add_input("cross_value", work, cross_shape),
    )
    embeddings = g.constant(network, weights[f"{_PREFIX}.embed_tokens.weight"], dtype)
    embedded = network.add_gather(embeddings, token, 0).get_output(0)
    embedded = g.mul(network, embedded, g.scalar_like(network, dec.hidden_size**0.5, 2, dtype))
    row = g.add(network, position, g.constant(network, [_POSITION_OFFSET], dtype=np.int32))
    all_positions = weights[f"{_PREFIX}.embed_positions.weight"]
    positions = g.constant(network, all_positions[: capacity + _POSITION_OFFSET], dtype)
    positioned = g.add(network, embedded, network.add_gather(positions, row, 0).get_output(0))
    hidden = g.layer_norm(
        network,
        positioned,
        weights[f"{_PREFIX}.layernorm_embedding.weight"],
        weights[f"{_PREFIX}.layernorm_embedding.bias"],
        dec.layer_norm_eps,
    )
    hidden = g.reshape(network, hidden, (1, 1, dec.hidden_size))

    rows = g.constant(network, np.arange(capacity, dtype=np.int32), dtype=np.int32)
    causal = g.elementwise(network, rows, position, trt.ElementWiseOperation.LESS)
    valid = g.reshape(network, causal, (1, 1, 1, capacity))
    keys, values = [], []
    for index in range(dec.num_layers):
        hidden, key, value = _decoder_layer(network, hidden, weights, dec, index, caches, valid)
        keys.append(key)
        values.append(value)

    hidden = g.layer_norm(
        network,
        hidden,
        weights[f"{_PREFIX}.layer_norm.weight"],
        weights[f"{_PREFIX}.layer_norm.bias"],
        dec.layer_norm_eps,
    )
    hidden = g.reshape(network, hidden, (1, dec.hidden_size))
    logits = g.cast(
        network, g.linear(network, hidden, weights["decoder.lm_head.weight"]), trt.float32
    )
    logits.name = "logits"
    network.mark_output(logits)
    for name, tensors in (("new_key", keys), ("new_value", values)):
        output = g.concat(network, tensors, 0)
        output.name = name
        network.mark_output(output)

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Single-token LongT5 decoder with a fixed self-attention cache."""

import numpy as np
import tensorrt as trt

from .attention_geometry import decoder_bucket_rows
from .graph import EW, Graph, network_builder, serialize


def _visibility(graph, length, capacity, *, with_current=False):
    positions = np.arange(capacity, dtype=np.int32)
    if with_current:
        positions = np.concatenate([positions, np.array([-1], dtype=np.int32)])
    return graph.binary(
        graph.constant(positions.reshape(1, 1, -1), np.int32),
        graph.reshape(length, (1, 1, 1)),
        EW.LESS,
    )


def _decoder_attention(g, cfg, queries, keys, values, key_count, bias, visible):
    query_heads = g.reshape(queries, (1, cfg.heads, cfg.head_dim), (1, 0, 2))
    kv_shape = (key_count, cfg.heads, cfg.head_dim)
    key_heads = g.reshape(keys, kv_shape, (1, 0, 2))
    value_heads = g.reshape(values, kv_shape, (1, 0, 2))
    return g.reshape(
        g.attend(query_heads, key_heads, value_heads, bias, visible), (1, cfg.attention_width)
    )


def _self_attention(g, cfg, hidden, layer, capacity, bias, visible):
    prefix = f"decoder.block.{layer}.layer.0"
    name = f"{prefix}.SelfAttention"
    normalized = g.rms_norm(hidden, f"{prefix}.layer_norm")
    query, present_k, present_v = g.linear_group(
        normalized, [f"{name}.q", f"{name}.k", f"{name}.v"]
    )
    cache = []
    for role, present in (("k", present_k), ("v", present_v)):
        prior = g.network.add_input(
            f"cache_{role}_{layer}", trt.float32, (capacity, cfg.attention_width)
        )
        # The self-attention cache stays float32 at the engine boundary.
        g.output(g.cast(present, trt.float32), f"present_{role}_{layer}")
        cache.append(g.concat([g.cast(prior, g.work), present], 0))
    rows = _decoder_attention(g, cfg, query, *cache, capacity + 1, bias, visible)
    return g.sum(hidden, g.linear(rows, f"{name}.o"))


def _cross_attention(g, cfg, hidden, layer, slots, visible):
    prefix = f"decoder.block.{layer}.layer.1"
    name = f"{prefix}.EncDecAttention"
    normalized = g.rms_norm(hidden, f"{prefix}.layer_norm")
    query = g.linear(normalized, f"{name}.q")
    keys = g.network.add_input(f"cross_k_{layer}", trt.float32, (slots, cfg.attention_width))
    values = g.network.add_input(f"cross_v_{layer}", trt.float32, (slots, cfg.attention_width))
    keys, values = g.cast(keys, g.work), g.cast(values, g.work)
    rows = _decoder_attention(g, cfg, query, keys, values, slots, g.scalar(0.0, 3), visible)
    return g.sum(hidden, g.linear(rows, f"{name}.o"))


def build_decoder(config, weights, slots, capacity, verbose, precision="fp32", fp8_scales=None):
    _logger, builder, network, options = network_builder(verbose)
    if fp8_scales:
        # Quantized plans keep per-layer details, so the FP8 lowering can be inspected.
        options.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    g = Graph(network, weights, config.epsilon, precision, fp8_scales)
    token_id = network.add_input("token_id", trt.int32, (1,))
    position = network.add_input("position", trt.int32, (1,))
    source_length = network.add_input("source_length", trt.int32, (1,))
    hidden = g.gather(g.constant(weights["shared.weight"]), token_id)
    buckets = g.constant(
        decoder_bucket_rows(capacity, config.buckets, config.bucket_distance), np.int32
    )
    row = g.gather(buckets, position)
    bias_weight = weights["decoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight"]
    biases = g.gather(g.constant(bias_weight), row)
    biases = g.reshape(biases, (1, capacity + 1, config.heads), (2, 0, 1))
    self_visible = _visibility(g, position, capacity, with_current=True)
    cross_visible = _visibility(g, source_length, slots)
    for layer in range(config.decoder_layers):
        hidden = _self_attention(g, config, hidden, layer, capacity, biases, self_visible)
        hidden = _cross_attention(g, config, hidden, layer, slots, cross_visible)
        hidden = g.feed_forward(hidden, f"decoder.block.{layer}.layer.2")
    hidden = g.rms_norm(hidden, "decoder.final_layer_norm")
    g.output(g.cast(g.linear(hidden, "lm_head"), trt.float32), "logits")
    return serialize(builder, network, options, "decoder")

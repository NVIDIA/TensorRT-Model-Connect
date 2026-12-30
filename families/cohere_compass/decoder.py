# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cohere Compass parallel residual decoder with interleaved multimodal RoPE."""

import numpy as np
import tensorrt as trt

from .checkpoint import TEXT
from .graph import Graph, attention, layer_norm, profile_rows, rotary, rotary_input


def _self_attention(g, normalized, cfg, name, mask, rope):
    proj = [g.linear(normalized, name + f".{x}_proj", bias=False) for x in "qkv"]
    q = g.reshape(proj[0], (0, cfg.heads, cfg.head_dim))
    k = g.reshape(proj[1], (0, cfg.kv_heads, cfg.head_dim))
    v = g.reshape(proj[2], (0, cfg.kv_heads, cfg.head_dim))
    if rope is not None:
        q = rotary(g, q, *rope, cfg.head_dim, round_products=True)
        k = rotary(g, k, *rope, cfg.head_dim, round_products=True)
    if cfg.heads != cfg.kv_heads:
        groups = cfg.heads // cfg.kv_heads
        ids = g.constant(np.repeat(np.arange(cfg.kv_heads, dtype=np.int32), groups))
        k, v = (g.gather(t, 1, ids) for t in (k, v))
    x = g.reshape(attention(g, q, k, v, cfg.head_dim, mask), (0, cfg.width))
    return g.linear(x, name + ".o_proj", bias=False)


def _layer(g, x, cfg, layer, mask, rope):
    name = f"{TEXT}.layers.{layer}"
    normalized = layer_norm(g, x, name + ".input_layernorm", cfg.norm_epsilon, bias=False)
    attended = _self_attention(g, normalized, cfg, name + ".self_attn", mask, rope)
    gate = g.linear(normalized, name + ".mlp.gate_proj", bias=False)
    up = g.linear(normalized, name + ".mlp.up_proj", bias=False)
    sigmoid = g.net.add_activation(g.fp32(gate), trt.ActivationType.SIGMOID).get_output(0)
    activated = g.bf16(g.multiply(g.fp32(gate), sigmoid))
    gated = g.bf16(g.multiply(g.fp32(activated), g.fp32(up)))
    down = g.linear(gated, name + ".mlp.down_proj", bias=False)
    residual = g.bf16(g.add(g.fp32(x), g.fp32(attended)))
    return g.bf16(g.add(g.fp32(residual), g.fp32(down)))


def define_decoder(network, profile, cfg, weights, max_tokens, deepstack_count, quant=None):
    g = Graph(network, weights, quant)
    ids = network.add_input("token_ids", trt.int32, (-1,))
    last = network.add_input("last_token", trt.int32, (1,))
    image_rows = network.add_input("image_mask", trt.int32, (-1, 1))
    image_mask = g.binary(
        image_rows, g.constant(np.zeros((1, 1), dtype=np.int32)), trt.ElementWiseOperation.GREATER
    )
    image_features = network.add_input("image_features", trt.float32, (-1, cfg.width))
    deepstack = [
        network.add_input(f"deepstack_{i}", trt.float32, (-1, cfg.width))
        for i in range(deepstack_count)
    ]
    masks = {
        sliding: network.add_input(
            "sliding_mask" if sliding else "causal_mask", trt.float32, (1, -1, -1)
        )
        for sliding in set(cfg.sliding_layers)
    }
    cos, sin = rotary_input(g, "text", cfg.head_dim)
    rope = tuple(g.fp32(g.bf16(factor)) for factor in (cos, sin))
    embedding = g.constant(weights(TEXT + ".embed_tokens.weight"))
    hidden = g.gather(embedding, 0, ids)
    hidden = network.add_select(image_mask, g.bf16(image_features), hidden).get_output(0)
    for index, sliding in enumerate(cfg.sliding_layers):
        hidden = _layer(g, hidden, cfg, index, masks[sliding], rope if sliding else None)
        if index < deepstack_count:
            added = g.bf16(g.add(g.fp32(hidden), deepstack[index]))
            hidden = network.add_select(image_mask, added, hidden).get_output(0)
    final = g.gather(hidden, 0, last)
    final = layer_norm(g, final, TEXT + ".norm", cfg.norm_epsilon, bias=False)
    logits = g.bf16(g.matmul(final, embedding, transpose=True))
    logits = g.bf16(g.multiply(g.fp32(logits), g.scalar(cfg.logit_scale, 2)))
    g.output("logits", g.fp32(logits))
    rows = (1, min(max_tokens, 256), max_tokens)
    for name, shapes in [
        ("token_ids", [(size,) for size in rows]),
        *((mask.name, [(1, size, size) for size in rows]) for mask in masks.values()),
    ]:
        profile.set_shape(name, *shapes)
    profile_rows(
        profile,
        {
            "image_mask": 1,
            "image_features": cfg.width,
            "text_cos": cfg.head_dim,
            "text_sin": cfg.head_dim,
            **{f"deepstack_{index}": cfg.width for index in range(deepstack_count)},
        },
        rows,
    )
    return g

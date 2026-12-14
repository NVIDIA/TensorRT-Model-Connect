# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Llama hidden-state text features and CLIP pooled conditioning."""

import numpy as np
import tensorrt as trt


def rotary(g, x, cos, sin, heads, dim):
    b, length, _ = x.shape
    x = g.reshape(x, (b, length, heads, dim))
    a = g.slice(x, (0, 0, 0, 0), (b, length, heads, dim // 2))
    z = g.slice(x, (0, 0, 0, dim // 2), (b, length, heads, dim // 2))
    rotated = g.cat([g.mul(z, -1), a], 3)
    return g.reshape(g.add(g.mul(x, cos), g.mul(rotated, sin)), (b, length, heads * dim))


def llama(g, c, capacity=111, crop=95, debug=False):
    import torch

    h, heads, kv = c["hidden_size"], c["num_attention_heads"], c["num_key_value_heads"]
    dim = c.get("head_dim", h // heads)
    ids = g.n.add_input("input_ids", trt.int32, (1, capacity))
    positions = g.n.add_input("position_ids", trt.int32, (1, capacity))
    mask = g.n.add_input("attention_bias", trt.float32, (1, 1, capacity, capacity))
    inv = (
        1.0 / (c["rope_theta"] ** (torch.arange(0, dim, 2, dtype=torch.int64).float() / dim))
    ).numpy()
    pos = g.n.add_cast(positions, trt.float32).get_output(0)
    angle = g.mul(g.reshape(pos, (1, capacity, 1, 1)), g.constant(inv.reshape(1, 1, 1, -1)))
    angle = g.cat([angle, angle], 3)
    cos, sin = g.unary(angle, trt.UnaryOperation.COS), g.unary(angle, trt.UnaryOperation.SIN)
    x = g.n.add_gather(g.constant(g.weight("embed_tokens.weight")), ids, 0).get_output(0)
    if debug:
        g.output(x, "llama_embedding")
    # Pipeline hidden_states[-3] selects the unnormalized output two layers before the end.
    for i in range(c["num_hidden_layers"] - 2):
        p = f"layers.{i}"
        y = g.rms(x, p + ".input_layernorm", c["rms_norm_eps"])
        q, k, v = [
            g.linear(y, p + ".self_attn." + name + "_proj", False) for name in ("q", "k", "v")
        ]
        q, k = rotary(g, q, cos, sin, heads, dim), rotary(g, k, cos, sin, kv, dim)
        y = g.attention(q, k, v, heads, kv, dim, mask)
        x = g.add(x, g.linear(y, p + ".self_attn.o_proj", False))
        x = g.add(
            x, g.mlp(g.rms(x, p + ".post_attention_layernorm", c["rms_norm_eps"]), p + ".mlp")
        )
        if debug:
            g.output(x, f"llama_{i}")
    g.output(g.slice(x, (0, crop, 0), (1, capacity - crop, h)), "text_hidden")


def clip(g, c, capacity=77, debug=False):
    h, heads = c["hidden_size"], c["num_attention_heads"]
    ids = g.n.add_input("input_ids", trt.int32, (1, capacity))
    pool = g.n.add_input("pool_index", trt.int32, (1,))
    x = g.n.add_gather(
        g.constant(g.weight("text_model.embeddings.token_embedding.weight")), ids, 0
    ).get_output(0)
    positions = g.constant(
        g.weight("text_model.embeddings.position_embedding.weight")[:capacity][None]
    )
    x = g.add(x, positions)
    mask = g.constant(
        np.where(np.arange(capacity)[None, :] > np.arange(capacity)[:, None], -1e30, 0).astype(
            np.float32
        )[None, None]
    )
    if debug:
        g.output(x, "clip_embedding")
    for i in range(c["num_hidden_layers"]):
        p = f"text_model.encoder.layers.{i}"
        y = g.norm(x, p + ".layer_norm1", c["layer_norm_eps"])
        q, k, v = [g.linear(y, p + ".self_attn." + n + "_proj") for n in ("q", "k", "v")]
        y = g.attention(q, k, v, heads, heads, h // heads, mask)
        x = g.add(x, g.linear(y, p + ".self_attn.out_proj"))
        y = g.linear(g.norm(x, p + ".layer_norm2", c["layer_norm_eps"]), p + ".mlp.fc1")
        y = g.mul(y, g.activate(g.mul(y, 1.702), trt.ActivationType.SIGMOID))
        x = g.add(x, g.linear(y, p + ".mlp.fc2"))
        if debug:
            g.output(x, f"clip_{i}")
    x = g.norm(x, "text_model.final_layer_norm", c["layer_norm_eps"])
    x = g.n.add_gather(x, pool, 1).get_output(0)
    g.output(g.reshape(x, (1, h)), "pooled_projection")

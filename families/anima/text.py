# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Family-owned Qwen3 text encoding and shared rotary algebra."""

import numpy as np
import tensorrt as trt


def rotate(g, x, heads, dim, theta=10000):
    batch, length = x.shape[:2]
    inv = np.float32(1) / np.float32(theta) ** (
        np.arange(0, dim, 2, dtype=np.float32) / np.float32(dim)
    )
    angle = np.tile(np.arange(length, dtype=np.float32)[:, None] * inv[None], (1, 2))[None, :, None]
    return rotate_angles(g, x, heads, dim, angle)


def rotate_angles(g, x, heads, dim, angle):
    batch, length = x.shape[:2]
    value = g.reshape(x, (batch, length, heads, dim))
    a = g.slice(value, (0, 0, 0, 0), (batch, length, heads, dim // 2))
    b = g.slice(value, (0, 0, 0, dim // 2), (batch, length, heads, dim // 2))
    result = g.add(
        g.mul(value, g.constant(np.cos(angle))),
        g.mul(g.cat([g.mul(b, -1), a], 3), g.constant(np.sin(angle))),
    )
    return g.reshape(result, (batch, length, heads * dim))


def head_norm(g, x, name, heads, dim, eps):
    shape = x.shape
    return g.reshape(g.rms(g.reshape(x, (shape[0], shape[1], heads, dim)), name, eps), shape)


def qwen(g, c, capacity=64, debug=False):
    dim, heads, kv = (
        c["head_dim"],
        c["num_attention_heads"],
        c["num_key_value_heads"],
    )
    ids = g.n.add_input("input_ids", trt.int32, (1, capacity))
    mask = g.n.add_input("attention_mask", trt.float32, (1, capacity))
    additive = g.mul(g.sub(g.reshape(mask, (1, 1, 1, capacity)), 1), 1e30)
    causal = g.constant(np.triu(np.full((1, 1, capacity, capacity), -1e30, np.float32), 1))
    additive = g.add(additive, causal)
    x = g.n.add_gather(g.constant(g.weight("embed_tokens.weight")), ids, 0).get_output(0)
    rope = c["rope_parameters"]
    for i in range(c["num_hidden_layers"]):
        b = f"layers.{i}"
        y = g.rms(x, b + ".input_layernorm", c["rms_norm_eps"])
        q = head_norm(
            g,
            g.linear(y, b + ".self_attn.q_proj", False),
            b + ".self_attn.q_norm",
            heads,
            dim,
            c["rms_norm_eps"],
        )
        k = head_norm(
            g,
            g.linear(y, b + ".self_attn.k_proj", False),
            b + ".self_attn.k_norm",
            kv,
            dim,
            c["rms_norm_eps"],
        )
        q, k = (
            rotate(g, q, heads, dim, rope["rope_theta"]),
            rotate(g, k, kv, dim, rope["rope_theta"]),
        )
        v = g.linear(y, b + ".self_attn.v_proj", False)
        x = g.add(
            x,
            g.linear(
                g.attention(q, k, v, heads, kv, dim, additive), b + ".self_attn.o_proj", False
            ),
        )
        x = g.add(
            x, g.mlp(g.rms(x, b + ".post_attention_layernorm", c["rms_norm_eps"]), b + ".mlp")
        )
        if debug:
            g.output(x, f"text_layer_{i}")
    x = g.mul(g.rms(x, "norm", c["rms_norm_eps"]), g.reshape(mask, (1, capacity, 1)))
    g.output(x, "text_hidden")

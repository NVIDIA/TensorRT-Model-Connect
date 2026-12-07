# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""T5 token queries attending to Qwen3 text states."""

import numpy as np
import tensorrt as trt
from .text import rotate, head_norm


def attention(g, x, source, c, prefix, mask):
    heads = c["num_attention_heads"]
    dim = c["model_dim"] // heads
    q = head_norm(g, g.linear(x, prefix + ".q_proj", False), prefix + ".q_norm", heads, dim, 1e-6)
    k = head_norm(
        g, g.linear(source, prefix + ".k_proj", False), prefix + ".k_norm", heads, dim, 1e-6
    )
    q, k = rotate(g, q, heads, dim), rotate(g, k, heads, dim)
    v = g.linear(source, prefix + ".v_proj", False)
    return g.linear(g.attention(q, k, v, heads, heads, dim, mask), prefix + ".o_proj", False)


def conditioner(g, c, capacity=64, debug=False):
    source = g.n.add_input("source_hidden", trt.float32, (1, capacity, c["source_dim"]))
    ids = g.n.add_input("target_ids", trt.int32, (1, capacity))
    source_mask = g.n.add_input("source_mask", trt.float32, (1, capacity))
    target_mask = g.n.add_input("target_mask", trt.float32, (1, capacity))
    sm = g.mul(g.sub(g.reshape(source_mask, (1, 1, 1, capacity)), 1), 1e30)
    tm = g.mul(g.sub(g.reshape(target_mask, (1, 1, 1, capacity)), 1), 1e30)
    x = g.n.add_gather(g.constant(g.weight("embed.weight")), ids, 0).get_output(0)
    if c["target_dim"] != c["model_dim"]:
        x = g.linear(x, "in_proj")
    for i in range(c["num_layers"]):
        b = f"blocks.{i}"
        if c["use_self_attention"]:
            y = g.rms(x, b + ".norm_self_attn", 1e-6)
            x = g.add(x, attention(g, y, y, c, b + ".self_attn", tm))
        y = g.rms(x, b + ".norm_cross_attn", 1e-6)
        x = g.add(x, attention(g, y, source, c, b + ".cross_attn", sm))
        y = g.rms(x, b + ".norm_mlp", 1e-6)
        x = g.add(x, g.linear(g.gelu(g.linear(y, b + ".mlp.0")), b + ".mlp.2"))
        if debug:
            g.output(x, f"conditioner_layer_{i}")
    x = g.mul(
        g.rms(g.linear(x, "out_proj"), "norm", 1e-6), g.reshape(target_mask, (1, capacity, 1))
    )
    if capacity < c["min_sequence_length"]:
        x = g.cat(
            [
                x,
                g.constant(
                    np.zeros((1, c["min_sequence_length"] - capacity, c["target_dim"]), np.float32)
                ),
            ],
            1,
        )
    g.output(x, "conditioning")

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ModernBERT text encoding and the joint audiovisual text projection."""

import numpy as np
import tensorrt as trt


def norm(g, x, name, eps):
    shape = (1,) * (len(x.shape) - 1) + (-1,)
    scale = g.constant(g.weight(name + ".weight").reshape(shape))
    bias = g.constant(np.zeros((1,) * (len(x.shape) - 1) + (x.shape[-1],), np.float32))
    layer = g.n.add_normalization(x, scale, bias, 1 << (len(x.shape) - 1))
    layer.epsilon = eps
    return layer.get_output(0)


def rotate(g, x, heads, dim, theta):
    batch, length = x.shape[:2]
    inv = np.float32(1) / np.float32(theta) ** (
        np.arange(0, dim, 2, dtype=np.float32) / np.float32(dim)
    )
    angles = np.tile(np.arange(length, dtype=np.float32)[:, None] * inv[None], (1, 2))[
        None, :, None
    ]
    value = g.reshape(x, (batch, length, heads, dim))
    a = g.slice(value, (0, 0, 0, 0), (batch, length, heads, dim // 2))
    b = g.slice(value, (0, 0, 0, dim // 2), (batch, length, heads, dim // 2))
    value = g.add(
        g.mul(value, g.constant(np.cos(angles))),
        g.mul(g.cat([g.mul(b, -1), a], 3), g.constant(np.sin(angles))),
    )
    return g.reshape(value, (batch, length, heads * dim))


def text(g, c, capacity=64, debug=False):
    h, heads = c["hidden_size"], c["num_attention_heads"]
    dim = h // heads
    ids = g.n.add_input("input_ids", trt.int32, (1, capacity))
    mask = g.n.add_input("attention_mask", trt.float32, (1, capacity))
    p = "text_model"
    x = g.n.add_gather(
        g.constant(g.weight(p + ".embeddings.tok_embeddings.weight")), ids, 0
    ).get_output(0)
    x = norm(g, x, p + ".embeddings.norm", c["norm_eps"])
    for i in range(c["num_hidden_layers"]):
        b = p + f".layers.{i}"
        y = x if i == 0 else norm(g, x, b + ".attn_norm", c["norm_eps"])
        qkv = g.linear(y, b + ".attn.Wqkv", False)
        q, k, v = [g.slice(qkv, (0, 0, j * h), (1, capacity, h)) for j in range(3)]
        layer_type = c["layer_types"][i]
        theta = c["rope_parameters"][layer_type]["rope_theta"]
        q, k = rotate(g, q, heads, dim, theta), rotate(g, k, heads, dim, theta)
        keep = g.reshape(mask, (1, 1, 1, capacity))
        if layer_type == "sliding_attention":
            window = c["local_attention"] // 2
            positions = np.arange(capacity)
            allowed = np.abs(positions[:, None] - positions[None, :]) <= window
            keep = g.mul(keep, g.constant(allowed.astype(np.float32)[None, None]))
        am = g.mul(g.sub(keep, 1), 1e30)
        # SDPA returns zero attention for a row with no visible keys.
        has_key = g.n.add_reduce(keep, trt.ReduceOperation.MAX, 8, True).get_output(0)
        has_key = g.reshape(has_key, (1, keep.shape[2], 1))
        attended = g.mul(g.attention(q, k, v, heads, heads, dim, am), has_key)
        x = g.add(x, g.linear(attended, b + ".attn.Wo", False))
        y = norm(g, x, b + ".mlp_norm", c["norm_eps"])
        both = g.linear(y, b + ".mlp.Wi", False)
        f = c["intermediate_size"]
        a, z = [g.slice(both, (0, 0, j * f), (1, capacity, f)) for j in range(2)]
        x = g.add(x, g.linear(g.mul(g.gelu(a), z), b + ".mlp.Wo", False))
        if debug:
            g.output(x, f"text_layer_{i}")
    x = norm(g, x, p + ".final_norm", c["norm_eps"])
    pooled = g.reshape(g.slice(x, (0, 0, 0), (1, 1, h)), (1, h))
    g.output(
        g.linear(
            g.norm(pooled, "text_audio_video_head.layer_norm", 1e-6),
            "text_audio_video_head.proj",
            False,
        ),
        "embedding",
    )

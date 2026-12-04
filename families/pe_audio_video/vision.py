# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Perception Encoder EVA vision transformer and latent attention pooling."""

import numpy as np
import tensorrt as trt
from .temporal import interleaved_rotary


def vision(g, c, frames=2, debug=False):
    args = c.get("model_args") or {}
    hidden, heads, depth = (
        args.get("embed_dim", 1024),
        args.get("num_heads", 16),
        args.get("depth", 24),
    )
    patch, size = args.get("patch_size", 14), args.get("img_size", 336)
    grid = size // patch
    dim = hidden // heads
    p = "video_model.video_encoder.embedder.vision_model.timm_model"
    x = g.n.add_input("pixel_values", trt.float32, (frames, 3, size, size))
    weight = g.weight(p + ".patch_embed.proj.weight")
    conv = g.n.add_convolution_nd(x, hidden, (patch, patch), weight, trt.Weights())
    conv.stride_nd = (patch, patch)
    x = g.transpose(g.reshape(conv.get_output(0), (frames, hidden, grid * grid)), (0, 2, 1))
    cls = np.broadcast_to(g.weight(p + ".cls_token"), (frames, 1, hidden))
    x = g.cat([g.constant(cls), x], 1)
    x = g.norm(g.add(x, g.constant(g.weight(p + ".pos_embed"))), p + ".norm_pre", 1e-5)
    if debug:
        g.output(x, "vision_embedding")
    ref = args.get("ref_feat_shape", (24, 24))
    coordinates = (np.arange(grid, dtype=np.float32) + 1) * np.float32(ref[0] / grid)
    xx, yy = np.meshgrid(coordinates, coordinates, indexing="xy")
    inv = np.float32(1) / np.float32(10000) ** (
        np.arange(dim // 4, dtype=np.float32) / np.float32(dim // 4)
    )
    angles = np.concatenate([xx[..., None] * inv, yy[..., None] * inv], -1).reshape(
        grid * grid, dim // 2
    )
    angles = np.concatenate([np.zeros((1, dim // 2), np.float32), angles], 0)[
        None, :, None, :, None
    ]
    length = grid * grid + 1
    for i in range(depth):
        b = p + f".blocks.{i}"
        y = g.norm(x, b + ".norm1", 1e-5)
        qkv = g.linear(y, b + ".attn.qkv")
        q, k, v = [g.slice(qkv, (0, 0, j * hidden), (frames, length, hidden)) for j in range(3)]
        q, k = (
            interleaved_rotary(g, q, heads, dim, angles),
            interleaved_rotary(g, k, heads, dim, angles),
        )
        x = g.add(x, g.linear(g.attention(q, k, v, heads, heads, dim), b + ".attn.proj"))
        y = g.norm(x, b + ".norm2", 1e-5)
        x = g.add(x, g.linear(g.gelu(g.linear(y, b + ".mlp.fc1")), b + ".mlp.fc2"))
        if debug:
            g.output(x, f"vision_layer_{i}")
    x = g.norm(x, p + ".norm", 1e-5)
    pool = p + ".attn_pool"
    q = g.linear(
        g.constant(np.broadcast_to(g.weight(pool + ".latent"), (frames, 1, hidden))), pool + ".q"
    )
    kv = g.linear(x, pool + ".kv")
    k, v = [g.slice(kv, (0, 0, j * hidden), (frames, length, hidden)) for j in range(2)]
    nh = args.get("attn_pool_num_heads", 8)
    x = g.linear(g.attention(q, k, v, nh, nh, hidden // nh), pool + ".proj")
    x = g.add(
        x,
        g.linear(
            g.gelu(g.linear(g.norm(x, pool + ".norm", 1e-5), pool + ".mlp.fc1")), pool + ".mlp.fc2"
        ),
    )
    if debug:
        g.output(x, "vision_pool")
    g.output(g.reshape(g.linear(x, p + ".head"), (frames, c["num_classes"])), "vision_logits")

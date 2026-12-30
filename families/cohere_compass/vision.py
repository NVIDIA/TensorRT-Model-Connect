# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dynamic-resolution vision tower and DeepStack projections."""

import tensorrt as trt

from .checkpoint import VISION
from .graph import Graph, attention, layer_norm, profile_rows, rotary, rotary_input


def _merger(g, x, cfg, name, *, post_shuffle_norm):
    packed = cfg.width * cfg.merge_size**2
    if post_shuffle_norm:
        x = g.reshape(x, (-1, packed))
    x = layer_norm(g, x, name + ".norm", 1e-6)
    if not post_shuffle_norm:
        x = g.reshape(x, (-1, packed))
    x = g.linear(x, name + ".linear_fc1")
    x = g.activate(x, trt.ActivationType.GELU_ERF)
    return g.linear(x, name + ".linear_fc2")


def _block(g, x, cfg, name, cos, sin):
    dim = cfg.width // cfg.heads
    normalized = layer_norm(g, x, name + ".norm1", 1e-6)
    qkv = g.linear(normalized, name + ".attn.qkv")
    q, k, v = (
        g.reshape(g.columns(qkv, i * cfg.width, (i + 1) * cfg.width), (0, cfg.heads, dim))
        for i in range(3)
    )
    q = rotary(g, q, cos, sin, dim, round_products=False)
    k = rotary(g, k, cos, sin, dim, round_products=False)
    attended = g.reshape(attention(g, q, k, v, dim), (0, cfg.width))
    x = g.bf16(g.add(g.fp32(x), g.fp32(g.linear(attended, name + ".attn.proj"))))
    normalized = layer_norm(g, x, name + ".norm2", 1e-6)
    feed_forward = g.linear(normalized, name + ".mlp.linear_fc1")
    feed_forward = g.activate(feed_forward, trt.ActivationType.GELU_TANH)
    feed_forward = g.linear(feed_forward, name + ".mlp.linear_fc2")
    return g.bf16(g.add(g.fp32(x), g.fp32(feed_forward)))


def define_vision(network, profile, cfg, weights, max_patches, quant=None):
    g = Graph(network, weights, quant)
    patch_width = 3 * cfg.temporal_patch_size * cfg.patch_size**2
    dim = cfg.width // cfg.heads
    patches = network.add_input("patches", trt.float32, (-1, patch_width))
    indices = network.add_input("position_indices", trt.int32, (-1, 4))
    factors = network.add_input("position_factors", trt.float32, (-1, 4))
    cos, sin = rotary_input(g, "vision", dim)
    embedding = g.constant(weights(VISION + ".pos_embed.weight"))
    corners = g.fp32(g.gather(embedding, 0, indices))
    position = g.reduce(
        g.multiply(corners, g.reshape(factors, (0, 4, 1))), trt.ReduceOperation.SUM, 1, False
    )
    projected = g.linear(g.bf16(patches), VISION + ".patch_embed.proj", flatten=True)
    x = g.bf16(g.add(g.fp32(projected), g.fp32(g.bf16(position))))
    for index in range(cfg.depth):
        x = _block(g, x, cfg, f"{VISION}.blocks.{index}", cos, sin)
        if index in cfg.deepstack_layers:
            ordinal = cfg.deepstack_layers.index(index)
            result = _merger(
                g, x, cfg, f"{VISION}.deepstack_merger_list.{ordinal}", post_shuffle_norm=True
            )
            g.output(f"deepstack_{ordinal}", g.fp32(result))
    primary = _merger(g, x, cfg, VISION + ".merger", post_shuffle_norm=False)
    g.output("features", g.fp32(primary))
    unit = cfg.merge_size**2
    profile_rows(
        profile,
        {
            "patches": patch_width,
            "position_indices": 4,
            "position_factors": 4,
            "vision_cos": dim,
            "vision_sin": dim,
        },
        (unit, min(max_patches, max(unit, 256 // unit * unit)), max_patches),
    )
    return g

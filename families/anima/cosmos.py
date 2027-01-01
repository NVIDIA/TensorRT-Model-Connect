# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Cosmos Predict2 image denoising with Anima's conditioning and rotary layout."""

import numpy as np
import tensorrt as trt
from .text import rotate_angles, head_norm


def layer_norm(g, x):
    shape = (1,) * (len(x.shape) - 1) + (x.shape[-1],)
    dtype, x = x.dtype, g.cast(x, trt.float32)
    layer = g.n.add_normalization(
        x,
        g.constant(np.ones(shape), np.float32),
        g.constant(np.zeros(shape), np.float32),
        1 << (len(x.shape) - 1),
    )
    layer.epsilon = 1e-6
    return g.cast(layer.get_output(0), dtype)


def modulation(g, x, embedded, temb, prefix, hidden, output=False):
    value = g.linear(
        g.linear(g.silu(embedded), prefix + ".linear_1", False), prefix + ".linear_2", False
    )
    if output:
        value = g.add(value, g.slice(temb, (0, 0), (1, 2 * hidden)))
    else:
        value = g.add(value, temb)
    value = g.reshape(value, (1, 1, (2 if output else 3) * hidden))
    shift = g.slice(value, (0, 0, 0), (1, 1, hidden))
    scale = g.slice(value, (0, 0, hidden), (1, 1, hidden))
    normed = g.add(g.mul(layer_norm(g, x), g.add(scale, 1)), shift)
    gate = None if output else g.slice(value, (0, 0, 2 * hidden), (1, 1, hidden))
    return normed, gate


def attention(g, x, source, c, prefix, angles=None):
    heads, dim = c["num_attention_heads"], c["attention_head_dim"]
    q = head_norm(g, g.linear(x, prefix + ".to_q", False), prefix + ".norm_q", heads, dim, 1e-5)
    k = head_norm(
        g, g.linear(source, prefix + ".to_k", False), prefix + ".norm_k", heads, dim, 1e-5
    )
    if angles is not None:
        q, k = rotate_angles(g, q, heads, dim, angles), rotate_angles(g, k, heads, dim, angles)
    v = g.linear(source, prefix + ".to_v", False)
    return g.linear(g.attention(q, k, v, heads, heads, dim), prefix + ".to_out.0", False)


def denoiser(g, c, latent_side=8, conditioning_length=512, debug=False):
    hidden = c["num_attention_heads"] * c["attention_head_dim"]
    channels, out_channels = c["in_channels"], c["out_channels"]
    pt, ph, pw = c["patch_size"]
    if pt != 1:
        raise ValueError("anima image profile requires temporal patch one")
    size = latent_side
    h, w = size // ph, size // pw
    x = g.input("latents", (1, channels, 1, size, size))
    timestep = g.n.add_input("timestep", trt.float32, (1,))
    conditioning = g.input("conditioning", (1, conditioning_length, c["text_embed_dim"]))
    if c["concat_padding_mask"]:
        x = g.cat([x, g.constant(np.zeros((1, 1, 1, size, size)))], 1)
        channels += 1
    x = g.reshape(x, (1, channels, 1, 1, h, ph, w, pw))
    x = g.transpose(x, (0, 2, 4, 6, 1, 3, 5, 7))
    x = g.linear(g.reshape(x, (1, h * w, channels * ph * pw)), "patch_embed.proj", False)
    if debug:
        g.output(x, "patch_embedding")
    half = hidden // 2
    frequencies = np.exp(
        -np.log(10000) * np.arange(half, dtype=np.float32) / np.float32(half)
    ).astype(np.float32)[None]
    # The sinusoidal timestep projection stays FP32, as in the reference.
    angle = g.mul(g.reshape(timestep, (1, 1)), g.constant(frequencies, np.float32))
    time = g.cat(
        [g.unary(angle, trt.UnaryOperation.COS), g.unary(angle, trt.UnaryOperation.SIN)], 1
    )
    time = g.cast(time, g.dtype)
    temb = g.linear(
        g.silu(g.linear(time, "time_embed.t_embedder.linear_1", False)),
        "time_embed.t_embedder.linear_2",
        False,
    )
    embedded = g.rms(time, "time_embed.norm", 1e-6)
    if debug:
        g.output(temb, "timestep_embedding")
    dim = c["attention_head_dim"]
    dh = dim // 6 * 2
    dt = dim - 2 * dh
    scale_t, scale_h, scale_w = c["rope_scale"]
    inv_h = 1 / np.float32(10000 * scale_h ** (dh / (dh - 2))) ** (
        np.arange(0, dh, 2, dtype=np.float32) / np.float32(dh)
    )
    inv_w = 1 / np.float32(10000 * scale_w ** (dh / (dh - 2))) ** (
        np.arange(0, dh, 2, dtype=np.float32) / np.float32(dh)
    )
    # A single image frame has temporal position zero; keep the trained channel layout.
    temporal = np.zeros((h, w, dt // 2), np.float32)
    height = np.broadcast_to(
        np.arange(h, dtype=np.float32)[:, None, None] * inv_h[None, None], (h, w, dh // 2)
    )
    width = np.broadcast_to(
        np.arange(w, dtype=np.float32)[None, :, None] * inv_w[None, None], (h, w, dh // 2)
    )
    angles = np.tile(np.concatenate([temporal, height, width], -1), (1, 1, 2)).reshape(
        1, h * w, 1, dim
    )
    for i in range(c["num_layers"]):
        b = f"transformer_blocks.{i}"
        y, gate = modulation(g, x, embedded, temb, b + ".norm1", hidden)
        x = g.add(x, g.mul(gate, attention(g, y, y, c, b + ".attn1", angles)))
        y, gate = modulation(g, x, embedded, temb, b + ".norm2", hidden)
        x = g.add(x, g.mul(gate, attention(g, y, conditioning, c, b + ".attn2")))
        y, gate = modulation(g, x, embedded, temb, b + ".norm3", hidden)
        y = g.linear(g.gelu(g.linear(y, b + ".ff.net.0.proj", False)), b + ".ff.net.2", False)
        x = g.add(x, g.mul(gate, y))
        if debug:
            g.output(x, f"denoiser_layer_{i}")
    x, _ = modulation(g, x, embedded, temb, "norm_out", hidden, output=True)
    x = g.linear(x, "proj_out", False)
    x = g.reshape(x, (1, 1, h, w, ph, pw, 1, out_channels))
    x = g.transpose(x, (0, 7, 1, 6, 2, 4, 3, 5))
    g.output(g.reshape(x, (1, out_channels, 1, size, size)), "noise")

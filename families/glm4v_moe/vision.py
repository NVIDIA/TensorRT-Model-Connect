# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Family-owned spatial positions and BF16 image encoder."""

import ml_dtypes
import numpy as np
import tensorrt as trt


def coordinates(side, merge):
    y, x = np.meshgrid(np.arange(side), np.arange(side), indexing="ij")
    return [
        a.reshape(side // merge, merge, side // merge, merge).transpose(0, 2, 1, 3).reshape(-1)
        for a in (y, x)
    ]


def interpolated_positions(weight, side, ys, xs):
    """Bicubic border sampling of fixed learned positions at half-pixel centers."""
    original = int(np.sqrt(weight.shape[0]))
    table = weight.reshape(original, original, -1)
    points = (np.arange(side, dtype=np.float32) + np.float32(0.5)) / np.float32(side)
    points = (points * np.float32(2) - np.float32(1) + np.float32(1)) * np.float32(
        original / 2
    ) - np.float32(0.5)
    start = np.floor(points).astype(np.int32)
    fraction = points - start

    def cubic1(t):
        return ((np.float32(1.25) * t - np.float32(2.25)) * t) * t + np.float32(1)

    def cubic2(t):
        return ((np.float32(-0.75) * t + np.float32(3.75)) * t - np.float32(6)) * t + np.float32(3)

    coeff = np.stack(
        [cubic2(fraction + 1), cubic1(fraction), cubic1(1 - fraction), cubic2(2 - fraction)], 1
    ).astype(np.float32)
    output = np.zeros((side, side, weight.shape[1]), np.float32)
    for row in range(side):
        for col in range(side):
            vertical = []
            for j in range(4):
                iy = np.clip(start[row] + j - 1, 0, original - 1)
                ix = np.clip(start[col] + np.arange(4) - 1, 0, original - 1)
                v = table[iy, ix]
                horizontal = (
                    (v[0] * coeff[col, 0] + v[1] * coeff[col, 1]) + v[2] * coeff[col, 2]
                ) + v[3] * coeff[col, 3]
                vertical.append(horizontal * coeff[row, j])
            output[row, col] = ((vertical[0] + vertical[1]) + vertical[2]) + vertical[3]
    return output[ys, xs][None]


def vision(g, config, size=224, debug=False):
    import torch

    c, p = config["vision_config"], "model.visual"
    hidden, heads = c["hidden_size"], c["num_heads"]
    patch, temporal, merge = c["patch_size"], c["temporal_patch_size"], c["spatial_merge_size"]
    side, dim = size // patch, hidden // heads
    count = side * side
    patch_width = 3 * temporal * patch * patch
    pixels = g.n.add_input("pixel_values", trt.float32, (count, patch_width))
    projection = p + ".patch_embed.proj"
    # Each input row spans one full convolution kernel in C,T,H,W order.
    patches = g.reshape(g.cast(pixels, trt.bfloat16), (1, count, patch_width))
    kernel = g.weight(projection + ".weight", ml_dtypes.bfloat16).reshape(1, hidden, patch_width)
    x = g.matmul(patches, g.constant(kernel), transpose=True)
    # The reference rounds the projection to BF16 before adding its bias.
    bias = g.weight(projection + ".bias", ml_dtypes.bfloat16).reshape(1, 1, hidden)
    x = g.add(x, g.constant(bias))
    x = g.rms(x, p + ".post_conv_layernorm", c["rms_norm_eps"])
    ys, xs = coordinates(side, merge)
    positions = interpolated_positions(
        g.weight(p + ".embeddings.position_embedding.weight", np.float32), side, ys, xs
    )
    x = g.add(x, g.constant(positions.astype(ml_dtypes.bfloat16)))
    if debug:
        g.output(x, "vision_embedding")
    inverse = (1 / (10000.0 ** (torch.arange(0, dim // 2, 2).float() / (dim // 2)))).numpy()
    angles = np.concatenate([ys[:, None] * inverse[None], xs[:, None] * inverse[None]], -1).astype(
        np.float32
    )
    angles = np.concatenate([angles, angles], -1)[None, :, None]
    cos, sin = g.constant(np.cos(angles)), g.constant(np.sin(angles))

    def rotate(value):
        value = g.cast(g.reshape(value, (1, count, heads, dim)), trt.float32)
        first = g.take(value, np.arange(dim // 2), 3)
        second = g.take(value, np.arange(dim // 2, dim), 3)
        turned = g.cat([g.mul(second, -1), first], 3)
        value = g.cast(g.add(g.mul(value, cos), g.mul(turned, sin)), trt.bfloat16)
        return g.reshape(value, (1, count, hidden))

    for i in range(c["depth"]):
        b = f"{p}.blocks.{i}"
        qkv = g.linear(
            g.rms(x, b + ".norm1", c["rms_norm_eps"]), b + ".attn.qkv", c["attention_bias"]
        )
        q, k, v = [g.take(qkv, np.arange(j * hidden, (j + 1) * hidden), 2) for j in range(3)]
        out = g.attention(rotate(q), rotate(k), v, heads, heads, dim, score_name=f"{b}.attn.scores")
        x = g.add(x, g.linear(out, b + ".attn.proj"))
        x = g.add(x, g.mlp(g.rms(x, b + ".norm2", c["rms_norm_eps"]), b + ".mlp"))
        if debug:
            g.output(x, f"vision_layer_{i}")
    x = g.rms(x, p + ".post_layernorm", c["rms_norm_eps"])
    x = g.transpose(g.reshape(x, (count // merge**2, merge, merge, hidden)), (0, 3, 1, 2))
    x = g.conv(x, p + ".downsample", (merge, merge))
    x = g.reshape(x, (1, count // merge**2, c["out_hidden_size"]))
    if debug:
        g.output(x, "downsampled")
    x = g.gelu(g.norm(g.linear(x, p + ".merger.proj"), p + ".merger.post_projection_norm", 1e-5))
    g.output(g.mlp(x, p + ".merger"), "image_features")

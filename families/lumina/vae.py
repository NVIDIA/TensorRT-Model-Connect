# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP32 AutoencoderKL decoder for the Lumina-Next image profile."""

import tensorrt as trt

from .checkpoint import LATENT_SIZE

GROUPS = 32
EPS = 1e-6


def _conv(g, w, x, name, width, kernel):
    return g.conv2d(
        x,
        w.get(name + ".weight", (width, x.shape[1], kernel, kernel)),
        w.get(name + ".bias", (width,)),
        kernel // 2,
    )


def _norm(g, w, x, name):
    shape = (x.shape[1],)
    return g.group_norm(
        x, GROUPS, w.get(name + ".weight", shape), w.get(name + ".bias", shape), EPS
    )


def _resnet(g, w, x, name, width):
    h = _conv(g, w, g.silu(_norm(g, w, x, name + ".norm1")), name + ".conv1", width, 3)
    h = _conv(g, w, g.silu(_norm(g, w, h, name + ".norm2")), name + ".conv2", width, 3)
    if x.shape[1] != width:
        x = _conv(g, w, x, name + ".conv_shortcut", width, 1)
    return g.add(x, h)


def _attention(g, w, x, name):
    _, channels, h, width = x.shape
    tokens = h * width
    state = _norm(g, w, x, name + ".group_norm")
    state = g.transpose(g.reshape(state, (1, channels, tokens)), (0, 2, 1))
    q, k, v = (
        g.project(state, w, name + ".to_" + suffix, channels, bias=True)
        for suffix in ("q", "k", "v")
    )
    context = g.attention(q, k, v)
    out = g.project(context, w, name + ".to_out.0", channels, bias=True)
    return g.add(g.reshape(g.transpose(out, (0, 2, 1)), (1, channels, h, width)), x)


def build_vae(g, weights):
    latents = g.network.add_input("latents", trt.float32, (1, 4, LATENT_SIZE, LATENT_SIZE))
    x = _conv(g, weights, latents, "post_quant_conv", 4, 1)
    x = _conv(g, weights, x, "decoder.conv_in", 512, 3)
    x = _resnet(g, weights, x, "decoder.mid_block.resnets.0", 512)
    x = _attention(g, weights, x, "decoder.mid_block.attentions.0")
    x = _resnet(g, weights, x, "decoder.mid_block.resnets.1", 512)
    for block, width in enumerate((512, 512, 256, 128)):
        base = f"decoder.up_blocks.{block}."
        for layer in range(3):
            x = _resnet(g, weights, x, base + f"resnets.{layer}", width)
        if block < 3:
            x = _conv(g, weights, g.upsample_nearest_2x(x), base + "upsamplers.0.conv", width, 3)
    x = g.silu(_norm(g, weights, x, "decoder.conv_norm_out"))
    g.output(_conv(g, weights, x, "decoder.conv_out", 3, 3), "image")

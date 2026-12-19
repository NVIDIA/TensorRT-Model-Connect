# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP32 AutoencoderKLFlux2 decoder for MOSS-Image."""

from __future__ import annotations

import numpy as np
import tensorrt as trt

from .checkpoint import (
    LATENT_CHANNELS,
    LATENT_SIZE,
    VAE_DECODER_CHANNELS,
    VAE_GROUPS,
    VAE_LATENT_CHANNELS,
    VAE_LATENT_SIZE,
    VAE_NORM_EPS,
    validate_vae_bn_stats,
)


def _conv(g, w, x, name: str, width: int, kernel: int):
    return g.conv2d(
        x,
        w.get(name + ".weight", (width, x.shape[1], kernel, kernel)),
        w.get(name + ".bias", (width,)),
        kernel // 2,
    )


def _norm(g, w, x, name: str):
    shape = (x.shape[1],)
    return g.group_norm(
        x, VAE_GROUPS, w.get(name + ".weight", shape), w.get(name + ".bias", shape), VAE_NORM_EPS
    )


def _resnet(g, w, x, name: str, width: int):
    h = _conv(g, w, g.silu(_norm(g, w, x, name + ".norm1")), name + ".conv1", width, 3)
    h = _conv(g, w, g.silu(_norm(g, w, h, name + ".norm2")), name + ".conv2", width, 3)
    if x.shape[1] != width:
        x = _conv(g, w, x, name + ".conv_shortcut", width, 1)
    return g.add(x, h)


def _attention(g, w, x, name: str):
    _, channels, height, width = x.shape
    tokens = height * width
    state = _norm(g, w, x, name + ".group_norm")
    state = g.transpose(g.reshape(state, (1, channels, tokens)), (0, 2, 1))
    q, k, v = (
        g.project(state, w, name + ".to_" + suffix, channels, bias=True)
        for suffix in ("q", "k", "v")
    )
    context = g.attention(q, k, v)
    out = g.project(context, w, name + ".to_out.0", channels, bias=True)
    return g.add(g.reshape(g.transpose(out, (0, 2, 1)), (1, channels, height, width)), x)


def build_vae(g, weights) -> None:
    latents = g.network.add_input(
        "latents", trt.float32, (1, LATENT_CHANNELS, LATENT_SIZE, LATENT_SIZE)
    )
    bn_mean = np.asarray(weights.get("bn.running_mean", (LATENT_CHANNELS,)), dtype=np.float32)
    bn_var = np.asarray(weights.get("bn.running_var", (LATENT_CHANNELS,)), dtype=np.float32)
    bn_std = validate_vae_bn_stats(bn_mean, bn_var)

    z = g.add(
        g.mul(latents, g.constant(bn_std.reshape(1, LATENT_CHANNELS, 1, 1), trt.float32)),
        g.constant(bn_mean.reshape(1, LATENT_CHANNELS, 1, 1), trt.float32),
    )
    # Unpatchify [1, 128, 64, 64] -> [1, 32, 2, 2, 64, 64] -> [1, 32, 64, 2, 64, 2] -> [1, 32, 128, 128].
    z = g.reshape(
        g.transpose(
            g.reshape(z, (1, VAE_LATENT_CHANNELS, 2, 2, LATENT_SIZE, LATENT_SIZE)),
            (0, 1, 4, 2, 5, 3),
        ),
        (1, VAE_LATENT_CHANNELS, VAE_LATENT_SIZE, VAE_LATENT_SIZE),
    )

    x = _conv(g, weights, z, "post_quant_conv", VAE_LATENT_CHANNELS, 1)
    x = _conv(g, weights, x, "decoder.conv_in", VAE_DECODER_CHANNELS[0], 3)
    x = _resnet(g, weights, x, "decoder.mid_block.resnets.0", VAE_DECODER_CHANNELS[0])
    x = _attention(g, weights, x, "decoder.mid_block.attentions.0")
    x = _resnet(g, weights, x, "decoder.mid_block.resnets.1", VAE_DECODER_CHANNELS[0])

    for block, width in enumerate(VAE_DECODER_CHANNELS):
        base = f"decoder.up_blocks.{block}."
        for layer in range(3):
            x = _resnet(g, weights, x, base + f"resnets.{layer}", width)
        if block < len(VAE_DECODER_CHANNELS) - 1:
            x = _conv(g, weights, g.upsample_nearest_2x(x), base + "upsamplers.0.conv", width, 3)

    x = g.silu(_norm(g, weights, x, "decoder.conv_norm_out"))
    g.output(_conv(g, weights, x, "decoder.conv_out", 3, 3), "image")

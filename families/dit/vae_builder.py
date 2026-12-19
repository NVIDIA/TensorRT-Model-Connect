# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``AutoencoderKL`` decoder graph for DiT latent-to-RGB decoding."""

from __future__ import annotations

import numpy as np
import tensorrt as trt

from .checkpoint import VaeConfig
from .graph_ops import Graph

VAE_NORM_EPS = 1e-6


def _resnet_block(
    g: Graph,
    weights: dict[str, np.ndarray],
    x: trt.ITensor,
    prefix: str,
    groups: int,
) -> trt.ITensor:
    h = g.silu(
        g.group_norm(
            x,
            groups,
            weights[f"{prefix}.norm1.weight"],
            weights[f"{prefix}.norm1.bias"],
            VAE_NORM_EPS,
        )
    )
    h = g.conv2d(h, weights[f"{prefix}.conv1.weight"], weights[f"{prefix}.conv1.bias"], padding=1)
    h = g.silu(
        g.group_norm(
            h,
            groups,
            weights[f"{prefix}.norm2.weight"],
            weights[f"{prefix}.norm2.bias"],
            VAE_NORM_EPS,
        )
    )
    h = g.conv2d(h, weights[f"{prefix}.conv2.weight"], weights[f"{prefix}.conv2.bias"], padding=1)
    if x.shape[1] != h.shape[1]:
        x = g.conv2d(
            x,
            weights[f"{prefix}.conv_shortcut.weight"],
            weights[f"{prefix}.conv_shortcut.bias"],
            padding=0,
        )
    return g.add(x, h)


def _decoder_attention(g: Graph, q: trt.ITensor, k: trt.ITensor, v: trt.ITensor) -> trt.ITensor:
    return g.explicit_attention(q, k, v)


def _mid_attention(
    g: Graph,
    weights: dict[str, np.ndarray],
    x: trt.ITensor,
    prefix: str,
    groups: int,
) -> trt.ITensor:
    _, channels, height, width = x.shape
    tokens = height * width
    h = g.group_norm(
        x,
        groups,
        weights[f"{prefix}.group_norm.weight"],
        weights[f"{prefix}.group_norm.bias"],
        VAE_NORM_EPS,
    )
    h = g.transpose(g.reshape(h, (1, channels, tokens)), (0, 2, 1))
    q = g.linear(h, weights[f"{prefix}.to_q.weight"], weights[f"{prefix}.to_q.bias"])
    k = g.linear(h, weights[f"{prefix}.to_k.weight"], weights[f"{prefix}.to_k.bias"])
    v = g.linear(h, weights[f"{prefix}.to_v.weight"], weights[f"{prefix}.to_v.bias"])
    context = _decoder_attention(g, q, k, v)
    out = g.linear(
        context, weights[f"{prefix}.to_out.0.weight"], weights[f"{prefix}.to_out.0.bias"]
    )
    out = g.reshape(g.transpose(out, (0, 2, 1)), (1, channels, height, width))
    return g.add(out, x)


def build_vae_decoder_network(
    g: Graph,
    weights: dict[str, np.ndarray],
    cfg: VaeConfig,
    latent_size: int,
) -> None:
    latents = g.network.add_input(
        "latents", trt.float32, (1, cfg.latent_channels, latent_size, latent_size)
    )
    x = g.cast(latents, g.dtype)
    if cfg.use_post_quant_conv:
        x = g.conv2d(
            x, weights["post_quant_conv.weight"], weights["post_quant_conv.bias"], padding=0
        )
    x = g.conv2d(x, weights["decoder.conv_in.weight"], weights["decoder.conv_in.bias"], padding=1)
    x = _resnet_block(g, weights, x, "decoder.mid_block.resnets.0", cfg.norm_num_groups)
    if cfg.mid_block_add_attention:
        x = _mid_attention(g, weights, x, "decoder.mid_block.attentions.0", cfg.norm_num_groups)
    x = _resnet_block(g, weights, x, "decoder.mid_block.resnets.1", cfg.norm_num_groups)

    num_blocks = len(cfg.block_out_channels)
    for block_idx in range(num_blocks):
        for layer_idx in range(cfg.layers_per_block + 1):
            x = _resnet_block(
                g,
                weights,
                x,
                f"decoder.up_blocks.{block_idx}.resnets.{layer_idx}",
                cfg.norm_num_groups,
            )
        if block_idx < num_blocks - 1:
            up = f"decoder.up_blocks.{block_idx}.upsamplers.0.conv"
            x = g.conv2d(
                g.upsample_nearest_2x(x), weights[f"{up}.weight"], weights[f"{up}.bias"], padding=1
            )

    x = g.silu(
        g.group_norm(
            x,
            cfg.norm_num_groups,
            weights["decoder.conv_norm_out.weight"],
            weights["decoder.conv_norm_out.bias"],
            VAE_NORM_EPS,
        )
    )
    x = g.conv2d(x, weights["decoder.conv_out.weight"], weights["decoder.conv_out.bias"], padding=1)
    image = g.cast(x, trt.float32)
    image.name = "image"
    g.network.mark_output(image)

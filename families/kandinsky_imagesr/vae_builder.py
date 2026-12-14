# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly typed TensorRT builders for the FLUX AutoencoderKL encoder and decoder."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .checkpoint import PipelineConfig
from .graph import Graph

if TYPE_CHECKING:
    import tensorrt as trt


def _resnet_block_2d(
    g: Graph,
    x: trt.ITensor,
    prefix: str,
    in_ch: int,
    out_ch: int,
    num_groups: int,
) -> trt.ITensor:
    bf16 = g.trt.bfloat16
    h = g.group_norm_2d(x, f"{prefix}.norm1", num_groups, eps=1e-6, out_dtype=bf16)
    h = g.silu(h, out_dtype=bf16)
    h = g.conv2d(h, f"{prefix}.conv1", stride=(1, 1), padding=(1, 1), compute_dtype=bf16)
    h = g.group_norm_2d(h, f"{prefix}.norm2", num_groups, eps=1e-6, out_dtype=bf16)
    h = g.silu(h, out_dtype=bf16)
    h = g.conv2d(h, f"{prefix}.conv2", stride=(1, 1), padding=(1, 1), compute_dtype=bf16)
    shortcut = (
        g.conv2d(x, f"{prefix}.conv_shortcut", stride=(1, 1), padding=(0, 0), compute_dtype=bf16)
        if in_ch != out_ch
        else x
    )
    return g.add(shortcut, h, out_dtype=bf16)


def _mid_block_attention(
    g: Graph,
    x: trt.ITensor,
    prefix: str,
    num_groups: int,
) -> trt.ITensor:
    bf16 = g.trt.bfloat16
    n_batch, channels, height, width = (int(d) for d in x.shape)
    seq_len = height * width
    h = g.group_norm_2d(x, f"{prefix}.group_norm", num_groups, eps=1e-6, out_dtype=bf16)
    h = g.reshape(h, (n_batch, channels, seq_len))
    h = g.transpose(h, (0, 2, 1))
    q = g.reshape(
        g.linear(h, f"{prefix}.to_q", compute_dtype=bf16), (n_batch, 1, seq_len, channels)
    )
    k = g.reshape(
        g.linear(h, f"{prefix}.to_k", compute_dtype=bf16), (n_batch, 1, seq_len, channels)
    )
    v = g.reshape(
        g.linear(h, f"{prefix}.to_v", compute_dtype=bf16), (n_batch, 1, seq_len, channels)
    )
    attn = g.sdpa_explicit_fp32(q, k, v, out_dtype=bf16)
    attn = g.reshape(attn, (n_batch, seq_len, channels))
    proj = g.linear(attn, f"{prefix}.to_out.0", compute_dtype=bf16)
    proj = g.transpose(proj, (0, 2, 1))
    proj = g.reshape(proj, (n_batch, channels, height, width))
    return g.add(x, proj, out_dtype=bf16)


def _mid_block_2d(
    g: Graph,
    x: trt.ITensor,
    prefix: str,
    channels: int,
    num_groups: int,
    add_attention: bool,
) -> trt.ITensor:
    h = _resnet_block_2d(g, x, f"{prefix}.resnets.0", channels, channels, num_groups)
    if add_attention:
        h = _mid_block_attention(g, h, f"{prefix}.attentions.0", num_groups)
    return _resnet_block_2d(g, h, f"{prefix}.resnets.1", channels, channels, num_groups)


def populate_vae_encoder(g: Graph, cfg: PipelineConfig) -> None:
    fp32 = g.trt.float32
    bf16 = g.trt.bfloat16
    vae = cfg.vae

    pixels = g.add_input("pixels", fp32, (1, vae.in_channels, cfg.tile_size, cfg.tile_size))
    x = g.sub(g.mul(pixels, 2.0, out_dtype=fp32), 1.0, out_dtype=bf16)
    x = g.conv2d(x, "encoder.conv_in", stride=(1, 1), padding=(1, 1), compute_dtype=bf16)

    channels = vae.block_out_channels
    in_ch = channels[0]
    for b_idx, out_ch in enumerate(channels):
        for r_idx in range(vae.layers_per_block):
            x = _resnet_block_2d(
                g,
                x,
                f"encoder.down_blocks.{b_idx}.resnets.{r_idx}",
                in_ch,
                out_ch,
                vae.norm_num_groups,
            )
            in_ch = out_ch
        if b_idx < len(channels) - 1:
            x = g.pad_zero_bottom_right(x, 1, 1)
            x = g.conv2d(
                x,
                f"encoder.down_blocks.{b_idx}.downsamplers.0.conv",
                stride=(2, 2),
                padding=(0, 0),
                compute_dtype=bf16,
            )

    x = _mid_block_2d(
        g,
        x,
        "encoder.mid_block",
        channels[-1],
        vae.norm_num_groups,
        vae.mid_block_add_attention,
    )
    x = g.group_norm_2d(x, "encoder.conv_norm_out", vae.norm_num_groups, eps=1e-6, out_dtype=bf16)
    x = g.silu(x, out_dtype=bf16)
    moments = g.conv2d(x, "encoder.conv_out", stride=(1, 1), padding=(1, 1), compute_dtype=bf16)
    mean = g.slice_channels(moments, 0, vae.latent_channels, axis=1)
    latent = g.mul(g.cast(mean, fp32), vae.scaling_factor, out_dtype=fp32)
    g.mark_output(latent, "latent", fp32)


def populate_vae_decoder(g: Graph, cfg: PipelineConfig) -> None:
    fp32 = g.trt.float32
    bf16 = g.trt.bfloat16
    vae = cfg.vae
    lat_size = cfg.transformer.baked_latent_size

    latent = g.add_input("latent", bf16, (1, vae.latent_channels, lat_size, lat_size))
    x = g.conv2d(latent, "decoder.conv_in", stride=(1, 1), padding=(1, 1), compute_dtype=bf16)

    rev_channels = tuple(reversed(vae.block_out_channels))
    x = _mid_block_2d(
        g,
        x,
        "decoder.mid_block",
        rev_channels[0],
        vae.norm_num_groups,
        vae.mid_block_add_attention,
    )

    in_ch = rev_channels[0]
    for b_idx, out_ch in enumerate(rev_channels):
        for r_idx in range(vae.layers_per_block + 1):
            x = _resnet_block_2d(
                g,
                x,
                f"decoder.up_blocks.{b_idx}.resnets.{r_idx}",
                in_ch,
                out_ch,
                vae.norm_num_groups,
            )
            in_ch = out_ch
        if b_idx < len(rev_channels) - 1:
            x = g.nearest_upsample_2x(x)
            x = g.conv2d(
                x,
                f"decoder.up_blocks.{b_idx}.upsamplers.0.conv",
                stride=(1, 1),
                padding=(1, 1),
                compute_dtype=bf16,
            )

    x = g.group_norm_2d(x, "decoder.conv_norm_out", vae.norm_num_groups, eps=1e-6, out_dtype=bf16)
    x = g.silu(x, out_dtype=bf16)
    raw = g.conv2d(x, "decoder.conv_out", stride=(1, 1), padding=(1, 1), compute_dtype=bf16)
    clamped = g.clamp(g.cast(raw, fp32), -1.0, 1.0)
    pixels = g.mul(g.add(clamped, 1.0, out_dtype=fp32), 0.5, out_dtype=fp32)
    g.mark_output(pixels, "pixels", fp32)

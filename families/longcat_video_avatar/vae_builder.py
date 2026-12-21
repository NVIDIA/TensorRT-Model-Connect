# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Wan2.1 AutoencoderKLWan causal 3D VAE encoder (first-frame) and decoder TensorRT builders."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from .checkpoint import SafetensorsStore, WanVaeConfig
from .graph import Graph

if TYPE_CHECKING:
    import tensorrt as trt


def compute_vae_decoder_cache_shapes(
    cfg: WanVaeConfig, height: int, width: int
) -> list[tuple[int, int, int, int, int]]:
    """Derive exact Wan2.1 3D VAE decoder causal-conv cache shapes from topology."""
    h_lat = height // cfg.scale_factor_spatial
    w_lat = width // cfg.scale_factor_spatial
    dec_channels = [cfg.base_dim * m for m in reversed(cfg.dim_mult)]
    temp_up = list(reversed(cfg.temperal_downsample))
    mid_ch = dec_channels[0]
    shapes: list[tuple[int, int, int, int, int]] = []
    cur_h, cur_w = h_lat, w_lat

    shapes.append((1, cfg.z_dim, 2, cur_h, cur_w))  # conv_in
    for _ in range(2):  # mid_block
        shapes.append((1, mid_ch, 2, cur_h, cur_w))
        shapes.append((1, mid_ch, 2, cur_h, cur_w))

    prev_ch = mid_ch
    num_levels = len(dec_channels)
    for level in range(num_levels):
        out_ch = dec_channels[level]
        has_spatial = level < num_levels - 1
        has_temporal = has_spatial and level < len(temp_up) and temp_up[level]
        for blk in range(cfg.num_res_blocks + 1):
            in_ch = prev_ch if blk == 0 else out_ch
            shapes.append((1, in_ch, 2, cur_h, cur_w))
            shapes.append((1, out_ch, 2, cur_h, cur_w))
        prev_ch = out_ch
        if has_temporal:
            shapes.append((1, prev_ch, 2, cur_h, cur_w))
        if has_spatial:
            if prev_ch % 2 != 0:
                raise ValueError(f"Wan VAE upsampler input channels ({prev_ch}) must be even")
            cur_h *= 2
            cur_w *= 2
            prev_ch //= 2

    shapes.append((1, prev_ch, 2, cur_h, cur_w))  # conv_out
    return shapes


def count_vae_decoder_caches(cfg: WanVaeConfig) -> int:
    """Count temporal causal-conv cache tensors required by the Wan2.1 3D VAE decoder."""
    return len(
        compute_vae_decoder_cache_shapes(cfg, cfg.scale_factor_spatial, cfg.scale_factor_spatial)
    )


def _wan_rms_norm_2d(
    g: Graph, x: trt.ITensor, gamma_name: str, channels: int, out_dtype: trt.DataType
) -> trt.ITensor:
    """WanRMS_norm over channel dim (dim=1) on 4D [B, C, H, W] in FP32."""
    xf = g.cast(x, g.trt.float32)
    sq = g.mul(xf, xf)
    sum_sq = g.net.add_reduce(sq, g.trt.ReduceOperation.SUM, 1 << 1, True).get_output(0)
    norm = g.net.add_unary(sum_sq, g.trt.UnaryOperation.SQRT).get_output(0)
    denom = g.net.add_elementwise(
        norm, g.scalar(1e-12, 4), g.trt.ElementWiseOperation.MAX
    ).get_output(0)
    gamma = g.store.read_f32(gamma_name).reshape(1, channels, 1, 1) * math.sqrt(float(channels))
    out = g.mul(g.div(xf, denom), g.const_f32(gamma))
    return g.cast(out, out_dtype)


def _wan_rms_norm_3d(
    g: Graph, x: trt.ITensor, gamma_name: str, channels: int, out_dtype: trt.DataType
) -> trt.ITensor:
    """WanRMS_norm over channel dim (dim=1) on 5D [B, C, T, H, W] in FP32."""
    xf = g.cast(x, g.trt.float32)
    sq = g.mul(xf, xf)
    sum_sq = g.net.add_reduce(sq, g.trt.ReduceOperation.SUM, 1 << 1, True).get_output(0)
    norm = g.net.add_unary(sum_sq, g.trt.UnaryOperation.SQRT).get_output(0)
    denom = g.net.add_elementwise(
        norm, g.scalar(1e-12, 5), g.trt.ElementWiseOperation.MAX
    ).get_output(0)
    gamma = g.store.read_f32(gamma_name).reshape(1, channels, 1, 1, 1) * math.sqrt(float(channels))
    out = g.mul(g.div(xf, denom), g.const_f32(gamma))
    return g.cast(out, out_dtype)


def _wan_attention_2d(
    g: Graph, x: trt.ITensor, prefix: str, channels: int, work_dt: trt.DataType
) -> trt.ITensor:
    """Single-head spatial self-attention on [BT, C, H, W] matching WanAttentionBlock."""
    bt, c, h, w = (int(d) for d in x.shape)
    identity = x
    xn = _wan_rms_norm_2d(g, x, f"{prefix}.norm.gamma", channels, work_dt)
    qkv = g.conv2d(
        xn,
        g.store.read_f32(f"{prefix}.to_qkv.weight"),
        g.store.read_f32(f"{prefix}.to_qkv.bias"),
        dtype=work_dt,
    )  # [BT, 3C, H, W]
    qkv = g.transpose(g.reshape(qkv, (bt, 1, 3 * c, h * w)), (0, 1, 3, 2))  # [BT, 1, HW, 3C]
    q, k, v = g.chunk(qkv, 3, axis=-1)
    attn = g.sdpa(q, k, v)  # [BT, 1, HW, C]
    attn = g.reshape(g.transpose(attn, (0, 1, 3, 2)), (bt, c, h, w))
    out = g.conv2d(
        attn,
        g.store.read_f32(f"{prefix}.proj.weight"),
        g.store.read_f32(f"{prefix}.proj.bias"),
        dtype=work_dt,
    )
    return g.cast(g.add(g.cast(identity, g.trt.float32), g.cast(out, g.trt.float32)), work_dt)


def _encoder_conv_t1(
    g: Graph,
    x: trt.ITensor,
    prefix: str,
    *,
    padding: tuple[int, int],
    work_dt: trt.DataType,
) -> trt.ITensor:
    """Exact T=1 zero-history CausalConv3d lowered to Conv2d using the last temporal tap."""
    w3d = g.store.read_f32(f"{prefix}.weight")
    b = g.store.read_f32(f"{prefix}.bias")
    w2d = w3d[:, :, -1, :, :]
    return g.conv2d(x, w2d, b, stride=(1, 1), padding=padding, dtype=work_dt)


def _encoder_resblock_t1(
    g: Graph,
    x: trt.ITensor,
    prefix: str,
    in_ch: int,
    out_ch: int,
    work_dt: trt.DataType,
) -> trt.ITensor:
    h = (
        _encoder_conv_t1(g, x, f"{prefix}.conv_shortcut", padding=(0, 0), work_dt=work_dt)
        if g.store.has(f"{prefix}.conv_shortcut.weight")
        else x
    )
    y = g.silu(_wan_rms_norm_2d(g, x, f"{prefix}.norm1.gamma", in_ch, work_dt))
    y = _encoder_conv_t1(g, y, f"{prefix}.conv1", padding=(1, 1), work_dt=work_dt)
    y = g.silu(_wan_rms_norm_2d(g, y, f"{prefix}.norm2.gamma", out_ch, work_dt))
    y = _encoder_conv_t1(g, y, f"{prefix}.conv2", padding=(1, 1), work_dt=work_dt)
    return g.cast(g.add(g.cast(h, g.trt.float32), g.cast(y, g.trt.float32)), work_dt)


def build_vae_encoder_first_frame(
    cfg: WanVaeConfig,
    store: SafetensorsStore,
    logger: trt.Logger,
    *,
    height: int,
    width: int,
    stream,
) -> int:
    """Build T=1 first-frame Wan2.1 VAE encoder outputting normalized latent [1, z_dim, 1, H/8, W/8] FP32."""
    g = Graph(store, logger, workspace_bytes=4 << 30, opt_level=2)
    trt = g.trt
    bf16 = trt.bfloat16
    f32 = trt.float32

    img = g.add_input("image", f32, (1, 3, 1, height, width))
    x = g.reshape(g.cast(img, bf16), (1, 3, height, width))
    x = _encoder_conv_t1(g, x, "encoder.conv_in", padding=(1, 1), work_dt=bf16)

    channels_list = [cfg.base_dim * m for m in cfg.dim_mult]
    prev_ch = channels_list[0]
    blk_idx = 0
    num_levels = len(channels_list)
    for level, out_ch in enumerate(channels_list):
        for _ in range(cfg.num_res_blocks):
            x = _encoder_resblock_t1(g, x, f"encoder.down_blocks.{blk_idx}", prev_ch, out_ch, bf16)
            prev_ch = out_ch
            blk_idx += 1
        if level < num_levels - 1:
            # WanResample downsample2d/3d on T=1: ZeroPad2d((0, 1, 0, 1)) + Conv2d(stride=2).
            # On T=1 (first chunk), downsample3d skips time_conv completely.
            pad_layer = g.net.add_padding_nd(x, (0, 0), (1, 1))
            x_pad = pad_layer.get_output(0)
            p = f"encoder.down_blocks.{blk_idx}.resample.1"
            x = g.conv2d(
                x_pad,
                store.read_f32(f"{p}.weight"),
                store.read_f32(f"{p}.bias"),
                stride=(2, 2),
                padding=(0, 0),
                dtype=bf16,
            )
            blk_idx += 1

    # mid_block: resnets.0 -> attentions.0 -> resnets.1
    x = _encoder_resblock_t1(g, x, "encoder.mid_block.resnets.0", prev_ch, prev_ch, bf16)
    x = _wan_attention_2d(g, x, "encoder.mid_block.attentions.0", prev_ch, bf16)
    x = _encoder_resblock_t1(g, x, "encoder.mid_block.resnets.1", prev_ch, prev_ch, bf16)

    # norm_out -> SiLU -> conv_out -> quant_conv -> mode() (first z_dim channels)
    x = g.silu(_wan_rms_norm_2d(g, x, "encoder.norm_out.gamma", prev_ch, bf16))
    x = _encoder_conv_t1(g, x, "encoder.conv_out", padding=(1, 1), work_dt=bf16)
    x = _encoder_conv_t1(g, x, "quant_conv", padding=(0, 0), work_dt=bf16)

    h_lat = height // cfg.scale_factor_spatial
    w_lat = width // cfg.scale_factor_spatial
    mu = g.slice(x, (0, 0, 0, 0), (1, cfg.z_dim, h_lat, w_lat))
    mu = g.reshape(g.cast(mu, f32), (1, cfg.z_dim, 1, h_lat, w_lat))

    mean_arr = np.array(cfg.latents_mean, dtype=np.float32).reshape(1, cfg.z_dim, 1, 1, 1)
    inv_std_arr = (1.0 / np.array(cfg.latents_std, dtype=np.float32)).reshape(1, cfg.z_dim, 1, 1, 1)
    normed = g.mul(g.sub(mu, g.const_f32(mean_arr)), g.const_f32(inv_std_arr))

    g.mark_output(normed, "cond_latent", f32)
    return g.build_to_stream(stream)


def _causal_conv3d_step(
    g: Graph,
    x: trt.ITensor,
    cache_in: trt.ITensor,
    prefix: str,
    *,
    padding_hw: tuple[int, int],
    work_dt: trt.DataType,
) -> tuple[trt.ITensor, trt.ITensor]:
    """CausalConv3d with 2-frame temporal cache: concat([cache, x], T) -> conv3d + updated 2-frame cache."""
    b, c, t, h, w = (int(d) for d in x.shape)
    cat = g.concat([cache_in, x], axis=2)  # [1, C, 2+T, H, W]
    cache_out = g.slice(cat, (0, 0, t, 0, 0), (b, c, 2, h, w))
    out = g.conv3d(
        cat,
        g.store.read_f32(f"{prefix}.weight"),
        g.store.read_f32(f"{prefix}.bias"),
        stride=(1, 1, 1),
        padding=(0, padding_hw[0], padding_hw[1]),
        dtype=work_dt,
    )
    return out, cache_out


def _decoder_resblock_3d(
    g: Graph,
    x: trt.ITensor,
    c1: trt.ITensor,
    c2: trt.ITensor,
    prefix: str,
    in_ch: int,
    out_ch: int,
    work_dt: trt.DataType,
) -> tuple[trt.ITensor, trt.ITensor, trt.ITensor]:
    if g.store.has(f"{prefix}.conv_shortcut.weight"):
        h = g.conv3d(
            x,
            g.store.read_f32(f"{prefix}.conv_shortcut.weight"),
            g.store.read_f32(f"{prefix}.conv_shortcut.bias"),
            stride=(1, 1, 1),
            padding=(0, 0, 0),
            dtype=work_dt,
        )
    else:
        h = x

    y = g.silu(_wan_rms_norm_3d(g, x, f"{prefix}.norm1.gamma", in_ch, work_dt))
    y, co1 = _causal_conv3d_step(g, y, c1, f"{prefix}.conv1", padding_hw=(1, 1), work_dt=work_dt)
    y = g.silu(_wan_rms_norm_3d(g, y, f"{prefix}.norm2.gamma", out_ch, work_dt))
    y, co2 = _causal_conv3d_step(g, y, c2, f"{prefix}.conv2", padding_hw=(1, 1), work_dt=work_dt)
    out = g.cast(g.add(g.cast(h, g.trt.float32), g.cast(y, g.trt.float32)), work_dt)
    return out, co1, co2


def _spatial_upsample_2x_3d(
    g: Graph, x: trt.ITensor, prefix: str, work_dt: trt.DataType
) -> trt.ITensor:
    """Nearest-exact 2x spatial upsample + Conv2d(3x3, pad=1) over every frame of [1, C, T, H, W]."""
    _, c, t, h, w = (int(d) for d in x.shape)
    x_2d = g.reshape(g.transpose(x, (0, 2, 1, 3, 4)), (t, c, h, w))
    resize = g.net.add_resize(x_2d)
    resize.resize_mode = g.trt.InterpolationMode.NEAREST
    resize.nearest_rounding = g.trt.ResizeRoundMode.FLOOR
    resize.coordinate_transformation = g.trt.ResizeCoordinateTransformation.ASYMMETRIC
    resize.shape = (t, c, h * 2, w * 2)
    up = resize.get_output(0)
    conv = g.conv2d(
        up,
        g.store.read_f32(f"{prefix}.weight"),
        g.store.read_f32(f"{prefix}.bias"),
        stride=(1, 1),
        padding=(1, 1),
        dtype=work_dt,
    )
    out_ch = int(conv.shape[1])
    return g.transpose(g.reshape(conv, (1, t, out_ch, h * 2, w * 2)), (0, 2, 1, 3, 4))


def build_vae_decoder_step(
    cfg: WanVaeConfig,
    store: SafetensorsStore,
    logger: trt.Logger,
    *,
    height: int,
    width: int,
    first_frame_only: bool,
    stream,
) -> int:
    """Build Wan2.1 causal 3D VAE decoder step engine (first_frame_only=True -> 1 frame, False -> 4 frames)."""
    g = Graph(store, logger, workspace_bytes=4 << 30, opt_level=2)
    trt = g.trt
    bf16 = trt.bfloat16
    f32 = trt.float32

    h_lat = height // cfg.scale_factor_spatial
    w_lat = width // cfg.scale_factor_spatial
    channels_list = [cfg.base_dim * m for m in cfg.dim_mult]
    dec_channels = list(reversed(channels_list))
    temp_up = list(reversed(cfg.temperal_downsample))
    mid_ch = dec_channels[0]

    latent = g.add_input("latent_frame", f32, (1, cfg.z_dim, 1, h_lat, w_lat))
    # Denormalize inside the VAE decoder so the runtime passes normalized latents directly.
    mean_arr = np.array(cfg.latents_mean, dtype=np.float32).reshape(1, cfg.z_dim, 1, 1, 1)
    std_arr = np.array(cfg.latents_std, dtype=np.float32).reshape(1, cfg.z_dim, 1, 1, 1)
    z = g.cast(g.add(g.mul(latent, g.const_f32(std_arr)), g.const_f32(mean_arr)), bf16)

    cache_idx = 0
    cache_outputs: list[trt.ITensor] = []

    def _add_cache(channels: int, h_c: int, w_c: int) -> trt.ITensor:
        nonlocal cache_idx
        t = g.add_input(f"cache_{cache_idx}", f32, (1, channels, 2, h_c, w_c))
        cache_idx += 1
        return g.cast(t, bf16)

    cur_h, cur_w, cur_t = h_lat, w_lat, 1

    # post_quant_conv
    x = g.conv3d(
        z,
        store.read_f32("post_quant_conv.weight"),
        store.read_f32("post_quant_conv.bias"),
        dtype=bf16,
    )

    # conv_in
    c_in = _add_cache(cfg.z_dim, cur_h, cur_w)
    x, co_in = _causal_conv3d_step(g, x, c_in, "decoder.conv_in", padding_hw=(1, 1), work_dt=bf16)
    cache_outputs.append(co_in)

    # mid_block
    for mi in range(2):
        c1 = _add_cache(mid_ch, cur_h, cur_w)
        c2 = _add_cache(mid_ch, cur_h, cur_w)
        x, co1, co2 = _decoder_resblock_3d(
            g, x, c1, c2, f"decoder.mid_block.resnets.{mi}", mid_ch, mid_ch, bf16
        )
        cache_outputs.extend([co1, co2])
        if mi == 0:
            x2d = g.reshape(g.transpose(x, (0, 2, 1, 3, 4)), (cur_t, mid_ch, cur_h, cur_w))
            x2d = _wan_attention_2d(g, x2d, "decoder.mid_block.attentions.0", mid_ch, bf16)
            x = g.transpose(g.reshape(x2d, (1, cur_t, mid_ch, cur_h, cur_w)), (0, 2, 1, 3, 4))

    # up_blocks
    prev_ch = mid_ch
    num_levels = len(dec_channels)
    for level in range(num_levels):
        out_ch = dec_channels[level]
        has_spatial = level < num_levels - 1
        has_temporal = has_spatial and level < len(temp_up) and temp_up[level]

        for blk in range(cfg.num_res_blocks + 1):
            in_ch = prev_ch if blk == 0 else out_ch
            c1 = _add_cache(in_ch, cur_h, cur_w)
            c2 = _add_cache(out_ch, cur_h, cur_w)
            x, co1, co2 = _decoder_resblock_3d(
                g, x, c1, c2, f"decoder.up_blocks.{level}.resnets.{blk}", in_ch, out_ch, bf16
            )
            cache_outputs.extend([co1, co2])
        prev_ch = out_ch

        if has_temporal:
            tc_prefix = f"decoder.up_blocks.{level}.upsamplers.0.time_conv"
            tc_cache = _add_cache(prev_ch, cur_h, cur_w)
            if first_frame_only:
                cache_outputs.append(tc_cache)
            else:
                x, tc_co = _causal_conv3d_step(
                    g, x, tc_cache, tc_prefix, padding_hw=(0, 0), work_dt=bf16
                )
                cache_outputs.append(tc_co)
                # Upstream WanResample pixel shuffle:
                # x.reshape(b, 2, c, t, h, w) -> stack((x[:,0], x[:,1]), dim=3) -> [b, c, t*2, h, w]
                x = g.reshape(x, (1, 2, prev_ch, cur_t, cur_h, cur_w))
                x = g.transpose(x, (0, 2, 3, 1, 4, 5))
                cur_t *= 2
                x = g.reshape(x, (1, prev_ch, cur_t, cur_h, cur_w))

        if has_spatial:
            sp_prefix = f"decoder.up_blocks.{level}.upsamplers.0.resample.1"
            x = _spatial_upsample_2x_3d(g, x, sp_prefix, bf16)
            cur_h *= 2
            cur_w *= 2
            prev_ch = int(x.shape[1])

    # norm_out -> SiLU -> conv_out (unclipped FP32 so runtime checks finiteness before clamping)
    x = g.silu(_wan_rms_norm_3d(g, x, "decoder.norm_out.gamma", prev_ch, bf16))
    c_out = _add_cache(prev_ch, cur_h, cur_w)
    x, co_out = _causal_conv3d_step(
        g, x, c_out, "decoder.conv_out", padding_hw=(1, 1), work_dt=bf16
    )
    cache_outputs.append(co_out)

    xf = g.cast(x, f32)
    g.mark_output(xf, "video_frame", f32)

    for idx, co in enumerate(cache_outputs):
        g.mark_output(co, f"cache_out_{idx}", f32)

    return g.build_to_stream(stream)

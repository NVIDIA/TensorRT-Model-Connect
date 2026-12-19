# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""AutoencoderKLHunyuanVideo FP32 encoder and temporal-tile decoder TensorRT builders."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from .checkpoint import VideoVaeConfig

if TYPE_CHECKING:
    import tensorrt as trt

    from .graph import Graph

TILE_SAMPLE_MIN_NUM_FRAMES = 16
TILE_SAMPLE_STRIDE_NUM_FRAMES = 12


def required_decoder_tile_lengths(
    num_latent_frames: int, temporal_compression_ratio: int = 4
) -> list[int]:
    """Distinct positive-contribution latent tile lengths visited by `_temporal_tiled_decode`."""
    tile_min = TILE_SAMPLE_MIN_NUM_FRAMES // temporal_compression_ratio  # 4
    tile_stride = TILE_SAMPLE_STRIDE_NUM_FRAMES // temporal_compression_ratio  # 3
    if num_latent_frames <= tile_min:
        return [num_latent_frames]
    lengths: list[int] = []
    for start in range(0, num_latent_frames, tile_stride):
        length = min(tile_min + 1, num_latent_frames - start)
        # For start > 0, _temporal_tiled_decode drops frame 0 (`decoded[:, :, 1:]`),
        # so a 1-frame trailing tile contributes 0 frames and needs no engine call.
        if start > 0 and length == 1:
            continue
        if length not in lengths:
            lengths.append(length)
    return lengths


def _causal_conv3d(
    g: Graph,
    x: trt.ITensor,
    prefix: str,
    kernel_size: tuple[int, int, int] = (3, 3, 3),
    stride: tuple[int, int, int] = (1, 1, 1),
) -> trt.ITensor:
    assert g.store is not None
    kt, kh, kw = kernel_size
    pad_t_front = kt - 1
    pad_h = kh // 2
    pad_w = kw // 2
    if pad_t_front > 0:
        x = g.pad_replicate_axis(x, 2, pad_t_front, 0)
    if pad_h > 0:
        x = g.pad_replicate_axis(x, 3, pad_h, pad_h)
    if pad_w > 0:
        x = g.pad_replicate_axis(x, 4, pad_w, pad_w)
    weight = g.store.read_f32(f"{prefix}.conv.weight")
    bias = g.store.read_f32(f"{prefix}.conv.bias")
    layer = g.net.add_convolution_nd(x, int(weight.shape[0]), kernel_size, weight, bias)
    layer.stride_nd = stride
    layer.padding_nd = (0, 0, 0)
    return layer.get_output(0)


def _conv3d_1x1(g: Graph, x: trt.ITensor, prefix: str) -> trt.ITensor:
    assert g.store is not None
    weight = g.store.read_f32(f"{prefix}.weight")
    bias = g.store.read_f32(f"{prefix}.bias")
    layer = g.net.add_convolution_nd(x, int(weight.shape[0]), (1, 1, 1), weight, bias)
    layer.stride_nd = (1, 1, 1)
    layer.padding_nd = (0, 0, 0)
    return layer.get_output(0)


def _resnet_causal_3d(g: Graph, x: trt.ITensor, prefix: str, groups: int) -> trt.ITensor:
    trt = g.trt
    assert g.store is not None
    h = g.group_norm_nd(x, f"{prefix}.norm1", groups, 1e-6, out_dtype=trt.float32)
    h = g.silu(h, out_dtype=trt.float32)
    h = _causal_conv3d(g, h, f"{prefix}.conv1", (3, 3, 3), (1, 1, 1))
    h = g.group_norm_nd(h, f"{prefix}.norm2", groups, 1e-6, out_dtype=trt.float32)
    h = g.silu(h, out_dtype=trt.float32)
    h = _causal_conv3d(g, h, f"{prefix}.conv2", (3, 3, 3), (1, 1, 1))
    in_c = int(x.shape[1])
    out_c = int(h.shape[1])
    res = x
    if in_c != out_c:
        res = _causal_conv3d(g, res, f"{prefix}.conv_shortcut", (1, 1, 1), (1, 1, 1))
    return g.add(h, res, out_dtype=trt.float32)


def _mid_block_3d(g: Graph, x: trt.ITensor, prefix: str, cfg: VideoVaeConfig) -> trt.ITensor:
    trt = g.trt
    x = _resnet_causal_3d(g, x, f"{prefix}.resnets.0", cfg.norm_num_groups)
    if cfg.mid_block_add_attention:
        n, c, t, h, w = (int(d) for d in x.shape)
        hw = h * w
        seq = t * hw
        ap = f"{prefix}.attentions.0"
        # Attention(in_channels=C, heads=1, dim_head=C, norm_num_groups=groups, residual_connection=True, upcast_softmax=True)
        # Input to Attention is [N, seq, C]; Attention.group_norm transposes to [N, C, seq] for GroupNorm.
        x_flat_nsc = g.shuffle(x, first=(0, 2, 3, 4, 1), reshape=(n, seq, c))
        x_ncs = g.transpose(x_flat_nsc, (0, 2, 1))
        norm_ncs = g.group_norm_nd(
            x_ncs, f"{ap}.group_norm", cfg.norm_num_groups, 1e-6, out_dtype=trt.float32
        )
        norm_nsc = g.transpose(norm_ncs, (0, 2, 1))

        q = g.reshape(g.linear(norm_nsc, f"{ap}.to_q", compute_dtype=trt.float32), (n, 1, seq, c))
        k = g.reshape(g.linear(norm_nsc, f"{ap}.to_k", compute_dtype=trt.float32), (n, 1, seq, c))
        v = g.reshape(g.linear(norm_nsc, f"{ap}.to_v", compute_dtype=trt.float32), (n, 1, seq, c))

        if hw > 8192 or seq > 40960:
            raise ValueError(
                f"VAE mid-block attention sequence length {seq} (t={t}, hw={hw}) exceeds bounded limit"
            )
        if t == 1:
            ctx = g.sdpa_explicit_fp32(q, k, v, mask=None, out_dtype=trt.float32)
        else:
            # Broadcast a compact [1, 1, t, 1, t, 1] causal frame mask over [n, 1, t, hw, t, hw]
            # instead of allocating a dense [seq, seq] constant tensor.
            qf = g.mul(q, float(c**-0.5), out_dtype=trt.float32)
            scores_6d = g.reshape(g.matmul(qf, k, transpose_b=True), (n, 1, t, hw, t, hw))
            t_idx = np.arange(t, dtype=np.int32)
            t_mask_np = np.where(t_idx[None, :] <= t_idx[:, None], 0.0, -1.0e9).astype(np.float32)
            t_mask = g.const(t_mask_np.reshape(1, 1, t, 1, t, 1), trt.float32)
            masked_scores = g.reshape(g.mask_attention_scores(scores_6d, t_mask), (n, 1, seq, seq))
            sm = g.net.add_softmax(masked_scores)
            sm.axes = 1 << 3
            probs = sm.get_output(0)
            # Sanitize future non-finite values so `0.0 * (±Inf/NaN)` never contaminates earlier frames,
            # while propagating NaN strictly to frames whose causal window includes a non-finite value!
            v_5d = g.reshape(v, (n, 1, t, hw, c))
            fmax_c = g.const(
                np.full((1, 1, 1, 1, 1), float(np.finfo(np.float32).max), dtype=np.float32),
                trt.float32,
            )
            abs_v = g.net.add_unary(v_5d, trt.UnaryOperation.ABS).get_output(0)
            not_gt = g.net.add_unary(
                g.net.add_elementwise(abs_v, fmax_c, trt.ElementWiseOperation.GREATER).get_output(
                    0
                ),
                trt.UnaryOperation.NOT,
            ).get_output(0)
            is_num = g.net.add_elementwise(v_5d, v_5d, trt.ElementWiseOperation.EQUAL).get_output(0)
            v_fin = g.net.add_elementwise(is_num, not_gt, trt.ElementWiseOperation.AND).get_output(
                0
            )
            z5 = g.const(np.zeros((1, 1, 1, 1, 1), dtype=np.float32), trt.float32)
            o5 = g.const(np.ones((1, 1, 1, 1, 1), dtype=np.float32), trt.float32)
            v_safe = g.reshape(g.net.add_select(v_fin, v_5d, z5).get_output(0), (n, 1, seq, c))
            bad_frame = g.net.add_reduce(
                g.reshape(g.net.add_select(v_fin, z5, o5).get_output(0), (n, 1, t, hw * c)),
                trt.ReduceOperation.MAX,
                1 << 3,
                True,
            ).get_output(0)  # [n, 1, t, 1]
            causal_f = g.const(
                np.where(t_idx[None, :] <= t_idx[:, None], 1.0, 0.0)
                .astype(np.float32)
                .reshape(1, 1, t, t),
                trt.float32,
            )
            bad_qt = g.reshape(g.matmul(causal_f, bad_frame, transpose_b=False), (n, 1, t, 1, 1))
            ctx_safe = g.reshape(g.matmul(probs, v_safe, transpose_b=False), (n, 1, t, hw, c))
            has_bad = g.net.add_elementwise(
                bad_qt, z5, trt.ElementWiseOperation.GREATER
            ).get_output(0)
            nan5 = g.net.add_elementwise(z5, z5, trt.ElementWiseOperation.DIV).get_output(0)
            ctx = g.reshape(g.net.add_select(has_bad, nan5, ctx_safe).get_output(0), (n, 1, seq, c))
        proj = g.linear(g.reshape(ctx, (n, seq, c)), f"{ap}.to_out.0", compute_dtype=trt.float32)
        out_nsc = g.add(x_flat_nsc, proj, out_dtype=trt.float32)
        x = g.shuffle(out_nsc, reshape=(n, t, h, w, c), second=(0, 4, 1, 2, 3))

    return _resnet_causal_3d(g, x, f"{prefix}.resnets.1", cfg.norm_num_groups)


def _resize_nearest_3d(
    g: Graph, x: trt.ITensor, out_shape: tuple[int, int, int, int, int]
) -> trt.ITensor:
    layer = g.net.add_resize(x)
    layer.resize_mode = g.trt.InterpolationMode.NEAREST
    layer.shape = out_shape
    return layer.get_output(0)


def _upsample_causal_3d(
    g: Graph,
    x: trt.ITensor,
    prefix: str,
    scale: tuple[int, int, int],
) -> trt.ITensor:
    n, c, t, h, w = (int(d) for d in x.shape)
    st, sh, sw = scale
    first = g.slice_static(x, (0, 0, 0, 0, 0), (n, c, 1, h, w))
    first_up = _resize_nearest_3d(g, first, (n, c, 1, h * sh, w * sw))
    if t > 1:
        rest = g.slice_static(x, (0, 0, 1, 0, 0), (n, c, t - 1, h, w))
        rest_up = _resize_nearest_3d(g, rest, (n, c, (t - 1) * st, h * sh, w * sw))
        up = g.concat([first_up, rest_up], axis=2)
    else:
        up = first_up
    return _causal_conv3d(g, up, f"{prefix}.conv", (3, 3, 3), (1, 1, 1))


def populate_vae_image_encoder(g: Graph, cfg: VideoVaeConfig, height: int, width: int) -> None:
    """Encode a single normalized RGB frame `[1, 3, 1, H, W]` -> posterior parameters `[1, 32, 1, H/8, W/8]`."""
    trt = g.trt
    x = g.add_input("image", trt.float32, (1, cfg.in_channels, 1, height, width))
    h = _causal_conv3d(g, x, "encoder.conv_in", (3, 3, 3), (1, 1, 1))

    num_sp = int(math.log2(cfg.spatial_compression_ratio))
    num_tm = int(math.log2(cfg.temporal_compression_ratio))
    n_blocks = len(cfg.block_out_channels)
    for idx in range(n_blocks):
        for r in range(cfg.layers_per_block):
            h = _resnet_causal_3d(
                g, h, f"encoder.down_blocks.{idx}.resnets.{r}", cfg.norm_num_groups
            )
        add_sp = idx < num_sp
        add_tm = idx >= (n_blocks - 1 - num_tm) and idx != n_blocks - 1
        if add_sp or add_tm:
            stride = (2 if add_tm else 1, 2 if add_sp else 1, 2 if add_sp else 1)
            h = _causal_conv3d(
                g, h, f"encoder.down_blocks.{idx}.downsamplers.0.conv", (3, 3, 3), stride
            )

    h = _mid_block_3d(g, h, "encoder.mid_block", cfg)
    h = g.group_norm_nd(
        h, "encoder.conv_norm_out", cfg.norm_num_groups, 1e-6, out_dtype=trt.float32
    )
    h = g.silu(h, out_dtype=trt.float32)
    h = _causal_conv3d(g, h, "encoder.conv_out", (3, 3, 3), (1, 1, 1))
    moments = _conv3d_1x1(g, h, "quant_conv")
    g.mark_output(moments, "moments", trt.float32)


def populate_vae_decoder_tile(
    g: Graph,
    cfg: VideoVaeConfig,
    tile_latent_frames: int,
    latent_height: int,
    latent_width: int,
) -> None:
    """Decode one latent temporal tile `[1, 16, T_tile, H_lat, W_lat]` -> `[1, 3, (T_tile-1)*4+1, H, W]`."""
    trt = g.trt
    z = g.add_input(
        "latents",
        trt.float32,
        (1, cfg.latent_channels, tile_latent_frames, latent_height, latent_width),
    )
    h = _conv3d_1x1(g, z, "post_quant_conv")
    h = _causal_conv3d(g, h, "decoder.conv_in", (3, 3, 3), (1, 1, 1))
    h = _mid_block_3d(g, h, "decoder.mid_block", cfg)

    num_sp = int(math.log2(cfg.spatial_compression_ratio))
    num_tm = int(math.log2(cfg.temporal_compression_ratio))
    n_blocks = len(cfg.block_out_channels)
    for idx in range(n_blocks):
        for r in range(cfg.layers_per_block + 1):
            h = _resnet_causal_3d(g, h, f"decoder.up_blocks.{idx}.resnets.{r}", cfg.norm_num_groups)
        add_sp = idx < num_sp
        add_tm = idx >= (n_blocks - 1 - num_tm) and idx != n_blocks - 1
        if add_sp or add_tm:
            scale = (2 if add_tm else 1, 2 if add_sp else 1, 2 if add_sp else 1)
            h = _upsample_causal_3d(g, h, f"decoder.up_blocks.{idx}.upsamplers.0", scale)

    h = g.group_norm_nd(
        h, "decoder.conv_norm_out", cfg.norm_num_groups, 1e-6, out_dtype=trt.float32
    )
    h = g.silu(h, out_dtype=trt.float32)
    sample = _causal_conv3d(g, h, "decoder.conv_out", (3, 3, 3), (1, 1, 1))
    g.mark_output(sample, "sample", trt.float32)

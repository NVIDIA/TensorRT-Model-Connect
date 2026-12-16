# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MMAudioVAE mel decoder and MMAudioVocoder BigVGAN TensorRT builders (FP32)."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from .checkpoint import AudioVaeConfig, VocoderConfig

if TYPE_CHECKING:
    import tensorrt as trt

    from .graph import Graph

_ACTIVATION_CLIP = 256.0
_MP_SILU_DIV = 0.596


def _conv1d_as_2d(
    g: Graph,
    x_nc1l: trt.ITensor,
    prefix: str,
    *,
    stride: int = 1,
    dilation: int = 1,
    padding: int | None = None,
    gain: float = 1.0,
    bias: bool = True,
) -> trt.ITensor:
    assert g.store is not None
    w = g.store.read_f32(f"{prefix}.weight")
    if gain != 1.0:
        w_f64 = w.astype(np.float64) * float(gain)
        f32_max = float(np.finfo(np.float32).max)
        if not np.isfinite(w_f64).all() or (w_f64.size and float(np.max(np.abs(w_f64))) > f32_max):
            raise ValueError(f"Scaled convolution weight overflows float32 in {prefix}")
        w = np.ascontiguousarray(w_f64, dtype=np.float32)
    w4 = np.ascontiguousarray(w.reshape(w.shape[0], w.shape[1], 1, w.shape[2]), dtype=np.float32)
    b = (
        g.store.read_f32(f"{prefix}.bias")
        if bias and f"{prefix}.bias" in g.store.headers
        else g.trt.Weights(g.trt.float32)
    )
    pad = (w.shape[2] * dilation - dilation) // 2 if padding is None else padding
    layer = g.net.add_convolution_nd(x_nc1l, int(w.shape[0]), (1, int(w.shape[2])), w4, b)
    layer.stride_nd = (1, stride)
    layer.dilation_nd = (1, dilation)
    layer.padding_nd = (0, pad)
    return layer.get_output(0)


def _deconv1d_as_2d(
    g: Graph,
    x_nc1l: trt.ITensor,
    prefix: str,
    *,
    stride: int,
    padding: int,
) -> trt.ITensor:
    assert g.store is not None
    w = g.store.read_f32(f"{prefix}.weight")  # [in_ch, out_ch, k]
    w4 = np.ascontiguousarray(w.reshape(w.shape[0], w.shape[1], 1, w.shape[2]), dtype=np.float32)
    b = (
        g.store.read_f32(f"{prefix}.bias")
        if f"{prefix}.bias" in g.store.headers
        else g.trt.Weights(g.trt.float32)
    )
    layer = g.net.add_deconvolution_nd(x_nc1l, int(w.shape[1]), (1, int(w.shape[2])), w4, b)
    layer.stride_nd = (1, stride)
    layer.padding_nd = (0, padding)
    return layer.get_output(0)


def _mp_normalize(g: Graph, x: trt.ITensor, axis: int, eps: float = 1e-4) -> trt.ITensor:
    """`MMAudio` magnitude-preserving L2 normalization along `axis` in scale-guarded FP32."""
    trt = g.trt
    dim_size = int(x.shape[axis])
    abs_x = g.net.add_unary(x, trt.UnaryOperation.ABS).get_output(0)
    max_x = g.net.add_reduce(abs_x, trt.ReduceOperation.MAX, 1 << axis, True).get_output(0)
    one_c = g.const(np.ones((1,) * len(x.shape), dtype=np.float32), trt.float32)
    scale = g.net.add_elementwise(max_x, one_c, trt.ElementWiseOperation.MAX).get_output(0)
    inv_scale = g.net.add_unary(scale, trt.UnaryOperation.RECIP).get_output(0)
    u = g.net.add_elementwise(x, inv_scale, trt.ElementWiseOperation.PROD).get_output(0)
    sq = g.mul(u, u, out_dtype=trt.float32)
    sum_sq = g.net.add_reduce(sq, trt.ReduceOperation.SUM, 1 << axis, True).get_output(0)
    l2 = g.net.add_unary(sum_sq, trt.UnaryOperation.SQRT).get_output(0)
    denom = g.add(
        g.mul(l2, float(1.0 / math.sqrt(dim_size)), out_dtype=trt.float32),
        g.mul(inv_scale, float(eps), out_dtype=trt.float32),
        out_dtype=trt.float32,
    )
    return g.div(u, denom, out_dtype=trt.float32)


def _mp_silu(g: Graph, x: trt.ITensor) -> trt.ITensor:
    return g.div(g.silu(x, out_dtype=g.trt.float32), _MP_SILU_DIV, out_dtype=g.trt.float32)


def _mp_sum(g: Graph, a: trt.ITensor, b: trt.ITensor, t: float = 0.3) -> trt.ITensor:
    scale = float(1.0 / math.sqrt((1.0 - t) ** 2 + t**2))
    lerp = g.add(
        g.mul(a, 1.0 - t, out_dtype=g.trt.float32),
        g.mul(b, t, out_dtype=g.trt.float32),
        out_dtype=g.trt.float32,
    )
    return g.mul(lerp, scale, out_dtype=g.trt.float32)


def _mmaudio_resnet_1d(g: Graph, x: trt.ITensor, prefix: str) -> trt.ITensor:
    assert g.store is not None
    x_norm = _mp_normalize(g, x, axis=1)
    h = _conv1d_as_2d(g, _mp_silu(g, x_norm), f"{prefix}.conv1", bias=False)
    h = _conv1d_as_2d(g, _mp_silu(g, h), f"{prefix}.conv2", bias=False)
    in_ch = int(x_norm.shape[1])
    out_ch = int(h.shape[1])
    shortcut = (
        _conv1d_as_2d(g, x_norm, f"{prefix}.nin_shortcut", bias=False)
        if in_ch != out_ch
        else x_norm
    )
    return _mp_sum(g, shortcut, h, t=0.3)


def _mmaudio_attn_1d(g: Graph, x: trt.ITensor, prefix: str) -> trt.ITensor:
    trt = g.trt
    n, c, _, length = (int(d) for d in x.shape)
    qkv = _conv1d_as_2d(g, x, f"{prefix}.qkv", bias=False)  # [1, 3*C, 1, L]
    qkv5 = g.reshape(qkv, (n, 1, c, 3, length))
    qkv_norm = _mp_normalize(g, qkv5, axis=2)  # normalize over head_dim C
    # Split along axis=3 -> each [1, 1, C, 1, L] -> transpose to [1, 1, L, C] for explicit FP32 SDPA
    q = g.shuffle(
        g.slice_static(qkv_norm, (0, 0, 0, 0, 0), (n, 1, c, 1, length)),
        reshape=(n, 1, c, length),
        second=(0, 1, 3, 2),
    )
    k = g.shuffle(
        g.slice_static(qkv_norm, (0, 0, 0, 1, 0), (n, 1, c, 1, length)),
        reshape=(n, 1, c, length),
        second=(0, 1, 3, 2),
    )
    v = g.shuffle(
        g.slice_static(qkv_norm, (0, 0, 0, 2, 0), (n, 1, c, 1, length)),
        reshape=(n, 1, c, length),
        second=(0, 1, 3, 2),
    )
    ctx = g.sdpa_explicit_fp32(q, k, v, out_dtype=trt.float32)  # [1, 1, L, C]
    ctx_nc1l = g.shuffle(ctx, first=(0, 1, 3, 2), reshape=(n, c, 1, length))
    out = _conv1d_as_2d(g, ctx_nc1l, f"{prefix}.proj_out", bias=False)
    return _mp_sum(g, x, out, t=0.3)


def populate_audio_vae_decoder(g: Graph, cfg: AudioVaeConfig, audio_latent_len: int) -> None:
    """Decode scaled-back audio latents `[1, 40, L_aud]` -> mel spectrogram `[1, 128, 2 * L_aud]`."""
    trt = g.trt
    assert g.store is not None
    z_in = g.add_input("audio_latents", trt.float32, (1, cfg.latent_channels, audio_latent_len))
    z = g.div(z_in, cfg.scaling_factor, out_dtype=trt.float32)
    h = g.reshape(z, (1, cfg.latent_channels, 1, audio_latent_len))

    h = _conv1d_as_2d(g, h, "vae.decoder.conv_in", bias=False)
    h = _mmaudio_resnet_1d(g, h, "vae.decoder.mid.block_1")
    h = _mmaudio_attn_1d(g, h, "vae.decoder.mid.attn_1")
    h = g.clamp(
        _mmaudio_resnet_1d(g, h, "vae.decoder.mid.block_2"), -_ACTIVATION_CLIP, _ACTIVATION_CLIP
    )

    for level in reversed(range(len(cfg.channel_multipliers))):
        for r in range(cfg.layers_per_block + 1):
            h = g.clamp(
                _mmaudio_resnet_1d(g, h, f"vae.decoder.up.{level}.block.{r}"),
                -_ACTIVATION_CLIP,
                _ACTIVATION_CLIP,
            )
        if level == 1:
            cur_c = int(h.shape[1])
            cur_l = int(h.shape[3])
            up_layer = g.net.add_resize(h)
            up_layer.resize_mode = trt.InterpolationMode.NEAREST
            up_layer.shape = (1, cur_c, 1, cur_l * 2)
            h = _conv1d_as_2d(
                g, up_layer.get_output(0), "vae.decoder.up.1.upsample.conv", bias=False
            )

    gain = float(g.store.read_f32("vae.decoder.learnable_gain").reshape(()) + 1.0)
    mel_std = _conv1d_as_2d(g, _mp_silu(g, h), "vae.decoder.conv_out", gain=gain, bias=False)
    mel_len = int(mel_std.shape[3])
    mel_3d = g.reshape(mel_std, (1, cfg.mel_bins, mel_len))
    data_std = g.const(g.store.read_f32("vae.data_std"), trt.float32)
    data_mean = g.const(g.store.read_f32("vae.data_mean"), trt.float32)
    mel = g.add(g.mul(mel_3d, data_std, out_dtype=trt.float32), data_mean, out_dtype=trt.float32)
    g.mark_output(mel, "mel", trt.float32)


def _pad_replicate_1d(g: Graph, x_nc1l: trt.ITensor, pad_left: int, pad_right: int) -> trt.ITensor:
    return g.pad_replicate_axis(x_nc1l, 3, pad_left, pad_right)


def _depthwise_sinc_filter(
    g: Graph,
    x_nc1l: trt.ITensor,
    filter_name: str,
    *,
    transpose: bool,
    stride: int = 2,
) -> trt.ITensor:
    assert g.store is not None
    channels = int(x_nc1l.shape[1])
    filt = g.store.read_f32(filter_name).reshape(1, 1, 1, -1)
    weights = np.ascontiguousarray(np.repeat(filt, channels, axis=0), dtype=np.float32)
    op = g.net.add_deconvolution_nd if transpose else g.net.add_convolution_nd
    layer = op(x_nc1l, channels, (1, int(weights.shape[-1])), weights, g.trt.Weights(g.trt.float32))
    layer.num_groups = channels
    layer.stride_nd = (1, stride)
    layer.padding_nd = (0, 0)
    return layer.get_output(0)


def _vocoder_snake_activation(g: Graph, x_nc1l: trt.ITensor, prefix: str) -> trt.ITensor:
    """`MMAudioActivation1d`: 2x Kaiser-sinc upsample -> SnakeBeta -> 2x Kaiser-sinc downsample."""
    assert g.store is not None
    trt = g.trt
    # ratio=2, kernel_size=12 -> pad=5, pad_left=15, pad_right=15
    up_padded = _pad_replicate_1d(g, x_nc1l, 5, 5)
    up_raw = g.mul(
        _depthwise_sinc_filter(g, up_padded, f"{prefix}.upsample.filter", transpose=True, stride=2),
        2.0,
        out_dtype=trt.float32,
    )
    n, c, _, up_len = (int(d) for d in up_raw.shape)
    up = g.slice_static(up_raw, (0, 0, 0, 15), (n, c, 1, up_len - 30))

    alpha_raw = g.store.read_f32(f"{prefix}.act.alpha").astype(np.float64)
    beta_raw = g.store.read_f32(f"{prefix}.act.beta").astype(np.float64)
    # log(float32_max) ~= 88.7228; check in log-space before exp/cast so -W error sees zero warnings.
    if (
        not (np.isfinite(alpha_raw).all() and np.isfinite(beta_raw).all())
        or float(np.max(np.abs(alpha_raw))) > 20.0
        or float(np.max(np.abs(beta_raw))) > 80.0
    ):
        raise ValueError(f"SnakeBeta parameter in {prefix} overflows or underflows float32")
    alpha_f64 = np.exp(alpha_raw)
    beta_f64 = np.exp(beta_raw)
    alpha_np = alpha_f64.astype(np.float32).reshape(1, c, 1, 1)
    inv_beta_np = (1.0 / (beta_f64 + 1e-9)).astype(np.float32).reshape(1, c, 1, 1)

    alpha = g.const(alpha_np, trt.float32)
    inv_beta = g.const(inv_beta_np, trt.float32)
    sin_val = g.net.add_unary(
        g.mul(up, alpha, out_dtype=trt.float32), trt.UnaryOperation.SIN
    ).get_output(0)
    sin_sq = g.mul(sin_val, sin_val, out_dtype=trt.float32)
    act = g.add(up, g.mul(inv_beta, sin_sq, out_dtype=trt.float32), out_dtype=trt.float32)

    # LowPassFilter1d(kernel_size=12, even=True, stride=2): pad_left=5, pad_right=6
    down_padded = _pad_replicate_1d(g, act, 5, 6)
    return _depthwise_sinc_filter(
        g, down_padded, f"{prefix}.downsample.lowpass.filter", transpose=False, stride=2
    )


def populate_vocoder_pre_and_stage(
    g: Graph,
    cfg: VocoderConfig,
    stage: int,
    in_frames: int,
    *,
    include_pre: bool = False,
    include_post: bool = False,
) -> None:
    """Build one or more BigVGAN upsampling stages in FP32."""
    trt = g.trt
    in_ch = cfg.num_mels if include_pre else (cfg.upsample_initial_channel // (1 << stage))
    inp = g.add_input(
        "input", trt.float32, (1, in_ch, in_frames) if include_pre else (1, in_ch, 1, in_frames)
    )
    h = (
        _conv1d_as_2d(g, g.reshape(inp, (1, in_ch, 1, in_frames)), "conv_pre", padding=3)
        if include_pre
        else inp
    )

    rate = cfg.upsample_rates[stage]
    ksz = cfg.upsample_kernel_sizes[stage]
    h = _deconv1d_as_2d(g, h, f"ups.{stage}.0", stride=rate, padding=(ksz - rate) // 2)

    num_k = len(cfg.resblock_kernel_sizes)
    acc = None
    for b_idx, dilations in enumerate(cfg.resblock_dilation_sizes):
        rp = f"resblocks.{stage * num_k + b_idx}"
        res = h
        for d_idx, dil in enumerate(dilations):
            v = _vocoder_snake_activation(g, res, f"{rp}.activations.{2 * d_idx}")
            v = _conv1d_as_2d(g, v, f"{rp}.convs1.{d_idx}", dilation=dil)
            v = _vocoder_snake_activation(g, v, f"{rp}.activations.{2 * d_idx + 1}")
            v = _conv1d_as_2d(g, v, f"{rp}.convs2.{d_idx}", dilation=1)
            res = g.add(res, v, out_dtype=trt.float32)
        acc = res if acc is None else g.add(acc, res, out_dtype=trt.float32)
    assert acc is not None
    h = g.div(acc, float(num_k), out_dtype=trt.float32)

    if include_post:
        h = _vocoder_snake_activation(g, h, "activation_post")
        h = _conv1d_as_2d(g, h, "conv_post", padding=3, bias=False)
        out_samples = int(h.shape[3])
        # Emit unclamped FP32 waveform so native runtime verifies finiteness before clamping to [-1, 1].
        g.mark_output(g.reshape(h, (1, out_samples)), "waveform", trt.float32)
    else:
        g.mark_output(h, "hidden_out", trt.float32)

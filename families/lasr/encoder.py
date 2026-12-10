# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""LASR Conformer CTC TensorRT network: front end, subsampler, encoder blocks and CTC argmax.

Front end (``LasrFeatureExtractor``): strided windowed real-DFT via Conv1d (no center padding,
symmetric Hann window of ``win_length``, zero-padded to ``n_fft``), power spectrum, Kaldi-mel
filterbank, clamp at ``1e-5``, natural log, all in FP32.

Encoder (``LasrEncoder`` + ``LasrEncoderCTCHead``): 2-layer Conv1d subsampler with ReLU,
RoPE multi-head bidirectional self-attention, Conformer blocks with bias-free LayerNorm,
asymmetric ``padding='same'`` depthwise Conv1d + folded BatchNorm1d (``eps=1e-5``), configurable
FFN/conv residual weights, final bias-free LayerNorm, FP32 1x1 Conv1d CTC head and first-maximum
argmax with non-finite logit sentinel detection.
"""

from __future__ import annotations

import math

import numpy as np
import tensorrt as trt

from .checkpoint import Checkpoint
from .config import BATCH_NORM_EPS, FrontEnd, LasrConfig
from .constants import dft_matrix, hann_window, mel_filterbank, rope_tables
from .graph import Graph

LOG_FLOOR = 1.0e-5
_LOG_FLOOR_VAL = math.log(LOG_FLOOR)
_FP32_TINY = float(np.finfo(np.float32).tiny)


def add_front_end(g: Graph, waveform: trt.ITensor, fe: FrontEnd, max_mel_frames: int) -> trt.ITensor:
    """``waveform [L]`` FP32 -> log-mel spectrogram ``[T_mel, n_mels]`` FP32.

    Unfolds ``[T_mel, win_length]`` frames, applies the symmetric Hann window first (so a huge
    finite outlier sitting on a zero Hann endpoint vanishes before peak estimation), normalizes
    each windowed frame independently by ``max(max_n |windowed[t, n]|, 1.0)`` before the DFT and
    power spectrum, then restores ``2 * log(peak[t])`` in log space while preserving the ``1e-5``
    power floor.
    """
    bins = fe.bins
    samples = g.dim(waveform, 0)  # [1] int64
    num_frames = g.add(
        g.binary(g.sub(samples, g.i64([fe.win_length])), g.i64([fe.hop_length]), trt.ElementWiseOperation.FLOOR_DIV),
        g.i64([1]),
    )  # [1] int64
    all_t = g.constant(np.arange(max_mel_frames, dtype=np.int32), trt.int32)
    t_idx = g.reshape(g.slice(all_t, (0,), num_frames), (-1, 1))
    hop = g.constant(np.array([[fe.hop_length]], dtype=np.int32), trt.int32)
    offsets = g.constant(np.arange(fe.win_length, dtype=np.int32), trt.int32, (1, fe.win_length))
    indices = g.add(g.mul(t_idx, hop), offsets)  # [T_mel, win_length] int32
    frames_mat = g.network.add_gather(waveform, indices, 0).get_output(0)  # [T_mel, win_length] FP32
    windowed = g.mul(frames_mat, g.constant(hann_window(fe), trt.float32, (1, fe.win_length)))

    abs_frames = g.unary(windowed, trt.UnaryOperation.ABS)
    win_max = g.reduce(abs_frames, trt.ReduceOperation.MAX, 1, True)  # [T_mel, 1]
    peak = g.maximum(win_max, g.scalar(1.0, trt.float32, 2))  # [T_mel, 1] >= 1.0
    scaled_frames = g.binary(windowed, peak, trt.ElementWiseOperation.DIV)  # [T_mel, win_length] in [-1, 1]

    # Real-DFT via matrix multiply against unwindowed [2 * bins, win_length]^T -> [T_mel, 2 * bins].
    spectrum = g.matmul(scaled_frames, g.constant(dft_matrix(fe), trt.float32), transpose_right=True)
    half_size = g.concat([num_frames, g.i64([bins])], 0)
    real = g.slice(spectrum, (0, 0), half_size)
    imag = g.slice(spectrum, (0, bins), half_size)
    power = g.add(g.mul(real, real), g.mul(imag, imag))  # [T_mel, bins]
    mel = g.matmul(power, g.constant(mel_filterbank(fe), trt.float32))  # [T_mel, n_mels]

    positive = g.binary(mel, g.scalar(0.0, trt.float32, 2), trt.ElementWiseOperation.GREATER)
    safe_mel = g.maximum(mel, g.scalar(_FP32_TINY, trt.float32, 2))
    two_log_peak = g.scale(g.unary(peak, trt.UnaryOperation.LOG), 2.0)  # [T_mel, 1]
    log_mel = g.add(g.unary(safe_mel, trt.UnaryOperation.LOG), two_log_peak)
    log_floor = g.scalar(_LOG_FLOOR_VAL, trt.float32, 2)
    return g.select(positive, g.maximum(log_mel, log_floor), log_floor)


def add_subsampler(g: Graph, ckpt: Checkpoint, cfg: LasrConfig, features: trt.ITensor) -> trt.ITensor:
    """``LasrEncoderSubsampling``: ``[T_mel, num_mel_bins]`` FP32 -> ``[T_out, hidden]`` FP32."""
    e = cfg.encoder
    h = g.relu32(g.linear(features, ckpt.tensor("encoder.subsampler.dense_0.weight"),
                          ckpt.tensor("encoder.subsampler.dense_0.bias")))
    planes = g.reshape(g.transpose(h, (1, 0)), (1, e.hidden_size, 1, -1))

    k = e.subsampling_conv_kernel_size
    s = e.subsampling_conv_stride
    w0 = ckpt.tensor("encoder.subsampler.conv_0.weight").reshape(e.hidden_size, e.hidden_size, 1, k)
    b0 = ckpt.tensor("encoder.subsampler.conv_0.bias")
    c0 = g.network.add_convolution_nd(planes, e.hidden_size, (1, k), g.weights(w0, trt.float32),
                                      g.weights(b0, trt.float32))
    c0.stride_nd = (1, s)
    h0 = g.relu32(c0.get_output(0))

    w1 = ckpt.tensor("encoder.subsampler.conv_1.weight").reshape(e.subsampling_conv_channels, e.hidden_size, 1, k)
    b1 = ckpt.tensor("encoder.subsampler.conv_1.bias")
    c1 = g.network.add_convolution_nd(h0, e.subsampling_conv_channels, (1, k), g.weights(w1, trt.float32),
                                      g.weights(b1, trt.float32))
    c1.stride_nd = (1, s)
    h1 = g.relu32(c1.get_output(0))

    rows = g.transpose(g.reshape(h1, (e.subsampling_conv_channels, -1)), (1, 0))
    return g.linear(rows, ckpt.tensor("encoder.subsampler.dense_1.weight"),
                    ckpt.tensor("encoder.subsampler.dense_1.bias"))


def _bias(ckpt: Checkpoint, name: str, present: bool):
    return ckpt.tensor(name) if present else None


def _norm(g: Graph, ckpt: Checkpoint, cfg: LasrConfig, x: trt.ITensor, name: str,
          out: trt.DataType) -> trt.ITensor:
    return g.layer_norm_no_bias(x, ckpt.tensor(name + ".weight"), cfg.encoder.layer_norm_eps, out)


def _feed_forward(g: Graph, ckpt: Checkpoint, cfg: LasrConfig, normed: trt.ITensor, base: str) -> trt.ITensor:
    bias = cfg.encoder.attention_bias
    inner = g.linear(normed, ckpt.tensor(base + ".linear1.weight"), _bias(ckpt, base + ".linear1.bias", bias))
    activated = g.cast(g.silu32(inner), g.work)
    return g.linear(activated, ckpt.tensor(base + ".linear2.weight"), _bias(ckpt, base + ".linear2.bias", bias))


def _rotate_half(g: Graph, x: trt.ITensor, frames: trt.ITensor, heads: int, head_dim: int) -> trt.ITensor:
    """``rotate_half`` on ``[1, heads, frames, head_dim]`` FP32."""
    half = head_dim // 2
    size = g.concat([g.i64([1, heads]), frames, g.i64([half])], 0)
    x1 = g.slice(x, (0, 0, 0, 0), size)
    x2 = g.slice(x, (0, 0, 0, half), size)
    neg_x2 = g.unary(x2, trt.UnaryOperation.NEG)
    return g.concat([neg_x2, x1], 3)


def _apply_rope(g: Graph, tensor: trt.ITensor, cos: trt.ITensor, sin: trt.ITensor,
                frames: trt.ITensor, heads: int, head_dim: int) -> trt.ITensor:
    """Apply FP32 RoPE ``(x * cos) + (rotate_half(x) * sin)`` on ``[1, heads, frames, head_dim]``."""
    return g.add(g.mul(tensor, cos), g.mul(_rotate_half(g, tensor, frames, heads, head_dim), sin))


def _repeat_kv(g: Graph, tensor: trt.ITensor, kv_heads: int, n_rep: int, head_dim: int) -> trt.ITensor:
    if n_rep == 1:
        return tensor
    expanded = g.reshape(tensor, (1, kv_heads, 1, -1, head_dim))
    repeated = g.concat([expanded] * n_rep, 2)
    return g.reshape(repeated, (1, kv_heads * n_rep, -1, head_dim))


def _attention(g: Graph, ckpt: Checkpoint, cfg: LasrConfig, normed: trt.ITensor, base: str,
               cos: trt.ITensor, sin: trt.ITensor, frames: trt.ITensor) -> trt.ITensor:
    """Bidirectional RoPE multi-head self-attention with FP32 Q/K/V, scores, softmax and value sum."""
    e = cfg.encoder
    heads, kv_heads, head_dim = e.num_heads, e.num_kv_heads, e.head_dim
    n_rep = heads // kv_heads
    bias = e.attention_bias

    def project(name: str, count: int, scale: float = 1.0) -> trt.ITensor:
        w = ckpt.tensor(f"{base}.{name}.weight")
        b = _bias(ckpt, f"{base}.{name}.bias", bias)
        if scale != 1.0:
            w = (w.astype(np.float64) * scale).astype(np.float32)
            if b is not None:
                b = (b.astype(np.float64) * scale).astype(np.float32)
        proj = g.wide(g.linear(normed, w, b))
        return g.transpose(g.reshape(proj, (1, -1, count, head_dim)), (0, 2, 1, 3))

    # Fold head_dim**-0.5 into q_proj weights (RoPE is linear) so TensorRT cannot commute
    # a post-projection scale into the attention matmul epilogue and overflow unscaled Q@K^T.
    query = _apply_rope(g, project("q_proj", heads, head_dim ** -0.5), cos, sin, frames, heads, head_dim)
    key = _apply_rope(g, project("k_proj", kv_heads), cos, sin, frames, kv_heads, head_dim)
    value = project("v_proj", kv_heads)

    key = _repeat_kv(g, key, kv_heads, n_rep, head_dim)
    value = _repeat_kv(g, value, kv_heads, n_rep, head_dim)

    scores = g.matmul(query, key, transpose_right=True)
    probs = g.softmax32(scores, 3)
    attended = g.matmul(probs, value)
    rows = g.reshape(g.transpose(attended, (0, 2, 1, 3)), (-1, e.attention_width))
    return g.linear(g.cast(rows, g.work), ckpt.tensor(base + ".o_proj.weight"),
                    _bias(ckpt, base + ".o_proj.bias", bias))


def _convolution(g: Graph, ckpt: Checkpoint, cfg: LasrConfig, normed: trt.ITensor, base: str,
                 frames: trt.ITensor) -> trt.ITensor:
    """Conformer conv module: PW1, FP32 GLU, asymmetric 'same' DWConv1d, folded BN(1e-5), SiLU, PW2."""
    e = cfg.encoder
    channels, k = e.hidden_size, e.conv_kernel_size
    bias = e.convolution_bias

    w1 = ckpt.tensor(base + ".pointwise_conv1.weight").reshape(2 * channels, channels)
    b1 = _bias(ckpt, base + ".pointwise_conv1.bias", bias)
    up = g.wide(g.linear(normed, w1, b1))  # [T, 2 * C] FP32
    half = g.concat([frames, g.i64([channels])], 0)
    gated = g.mul(g.slice(up, (0, 0), half), g.sigmoid32(g.slice(up, (0, channels), half)))

    planes = g.reshape(g.transpose(gated, (1, 0)), (1, channels, 1, -1))
    dw_w = ckpt.tensor(base + ".depthwise_conv.weight").reshape(channels, 1, 1, k)
    dw_b = _bias(ckpt, base + ".depthwise_conv.bias", bias)
    depth = g.network.add_convolution_nd(
        planes,
        channels,
        (1, k),
        g.weights(dw_w, trt.float32),
        g.weights(dw_b, trt.float32) if dw_b is not None else trt.Weights(trt.float32),
    )
    depth.num_groups = channels
    # PyTorch Conv1d padding='same': total_pad = k - 1, left = (k - 1) // 2, right = (k - 1) - left.
    pre_pad = (k - 1) // 2
    post_pad = (k - 1) - pre_pad
    depth.pre_padding = (0, pre_pad)
    depth.post_padding = (0, post_pad)

    # Fold BatchNorm1d (PyTorch default eps=1e-5) in float64 -> float32.
    mean = ckpt.tensor(base + ".norm.running_mean").astype(np.float64)
    var = ckpt.tensor(base + ".norm.running_var").astype(np.float64)
    if np.any(var + BATCH_NORM_EPS <= 0.0):
        raise ValueError(f"lasr {base}.norm.running_var is <= -eps")
    scale = ckpt.tensor(base + ".norm.weight").astype(np.float64) / np.sqrt(var + BATCH_NORM_EPS)
    shift = ckpt.tensor(base + ".norm.bias").astype(np.float64) - mean * scale
    for label, values in (("scale", scale), ("shift", shift)):
        if not np.all(np.isfinite(values.astype(np.float32))):
            raise ValueError(f"lasr {base}.norm folds to a non-finite float32 {label}")
    normed_planes = g.add(
        g.mul(depth.get_output(0), g.constant(scale, trt.float32, (1, channels, 1, 1))),
        g.constant(shift, trt.float32, (1, channels, 1, 1)),
    )
    rows = g.transpose(g.reshape(g.silu32(normed_planes), (channels, -1)), (1, 0))
    w2 = ckpt.tensor(base + ".pointwise_conv2.weight").reshape(channels, channels)
    b2 = _bias(ckpt, base + ".pointwise_conv2.bias", bias)
    return g.linear(g.cast(rows, g.work), w2, b2)


def _block(g: Graph, ckpt: Checkpoint, cfg: LasrConfig, x: trt.ITensor, base: str,
           cos: trt.ITensor, sin: trt.ITensor, frames: trt.ITensor) -> trt.ITensor:
    """One ``LasrEncoderBlock`` on the FP32 residual stream ``x [T, hidden]``."""
    work = g.work
    ff_r0, ff_r1 = cfg.encoder.feed_forward_residual_weights
    cv_r0, cv_r1 = cfg.encoder.conv_residual_weights

    ff1 = g.wide(_feed_forward(g, ckpt, cfg, _norm(g, ckpt, cfg, x, base + "norm_feed_forward1", work),
                               base + "feed_forward1"))
    x = g.add(g.scale(x, ff_r0), g.scale(ff1, ff_r1))

    attn = g.wide(_attention(g, ckpt, cfg, _norm(g, ckpt, cfg, x, base + "norm_self_att", work),
                             base + "self_attn", cos, sin, frames))
    x = g.add(x, attn)

    conv = g.wide(_convolution(g, ckpt, cfg, _norm(g, ckpt, cfg, x, base + "norm_conv", work),
                               base + "conv", frames))
    x = g.add(g.scale(x, cv_r0), g.scale(conv, cv_r1))

    ff2 = g.wide(_feed_forward(g, ckpt, cfg, _norm(g, ckpt, cfg, x, base + "norm_feed_forward2", work),
                               base + "feed_forward2"))
    x = g.add(g.scale(x, ff_r0), g.scale(ff2, ff_r1))

    return _norm(g, ckpt, cfg, x, base + "norm_out", trt.float32)


def first_argmax(g: Graph, logits: trt.ITensor) -> trt.ITensor:
    """``[T, V]`` FP32 -> ``[T]`` int32 lowest argmax index; non-finite rows emit sentinel ``V``."""
    vocab = int(logits.shape[1])
    peak = g.reduce(logits, trt.ReduceOperation.MAX, 1, True)
    hit = g.binary(logits, peak, trt.ElementWiseOperation.EQUAL)
    index = g.constant(np.arange(vocab, dtype=np.int32), trt.int32, (1, vocab))
    sentinel = g.constant(np.array([[vocab]], dtype=np.int32), trt.int32)
    first = g.reduce(g.select(hit, index, sentinel), trt.ReduceOperation.MIN, 1, True)
    finite = g.binary(g.unary(logits, trt.UnaryOperation.ABS), g.scalar_any(np.inf, trt.float32, 2),
                      trt.ElementWiseOperation.LESS)
    zero = g.constant(np.zeros((1, 1), dtype=np.int32), trt.int32)
    one = g.constant(np.ones((1, 1), dtype=np.int32), trt.int32)
    overflowed = g.reduce(g.select(finite, zero, one), trt.ReduceOperation.MAX, 1, True)
    ids = g.select(g.binary(overflowed, zero, trt.ElementWiseOperation.EQUAL), first, sentinel)
    return g.reshape(ids, (-1,))


def build_network(g: Graph, ckpt: Checkpoint, cfg: LasrConfig, max_samples: int,
                  max_output_frames: int) -> None:
    """Mark ``waveform [L]`` FP32 in and ``frame_ids [T_out]`` int32 out."""
    e = cfg.encoder
    waveform = g.network.add_input("waveform", trt.float32, (-1,))
    max_mel_frames = cfg.front_end.mel_frames(max_samples)
    features = add_front_end(g, waveform, cfg.front_end, max_mel_frames)
    x = add_subsampler(g, ckpt, cfg, features)
    frames = g.dim(x, 0)

    cos_table, sin_table = rope_tables(max_output_frames, e.head_dim, e.rope_theta)
    cos = g.reshape(g.rows(g.constant(cos_table, trt.float32), frames), (1, 1, -1, e.head_dim))
    sin = g.reshape(g.rows(g.constant(sin_table, trt.float32), frames), (1, 1, -1, e.head_dim))

    for index in range(e.num_layers):
        x = _block(g, ckpt, cfg, x, f"encoder.layers.{index}.", cos, sin, frames)

    x = _norm(g, ckpt, cfg, x, "encoder.out_norm", trt.float32)
    ctc_w = ckpt.tensor("ctc_head.weight").reshape(cfg.vocab_size, e.hidden_size)
    ctc_b = ckpt.tensor("ctc_head.bias")
    logits = g.linear(x, ctc_w, ctc_b)
    ids = first_argmax(g, logits)
    ids.name = "frame_ids"
    g.network.mark_output(ids)

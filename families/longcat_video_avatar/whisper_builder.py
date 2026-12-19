# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Whisper-large-v3 32-layer audio encoder TensorRT builder for LongCat-Video-Avatar 1.6."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .checkpoint import SafetensorsStore, WhisperConfig
from .graph import Graph

if TYPE_CHECKING:
    import tensorrt as trt


def build_whisper_encoder(
    cfg: WhisperConfig,
    store: SafetensorsStore,
    logger: trt.Logger,
    *,
    stream,
) -> int:
    """Build Whisper encoder outputting 5-group multi-layer features [1, max_src, 5, d_model] FP32.

    Matches upstream LongCatVideoAvatarPipeline.get_audio_embedding_whisper:
      hs = encoder(mel, output_hidden_states=True).hidden_states  # length 33 (hs[0]..hs[32])
      group 0 = mean(hs[0:8]), group 1 = mean(hs[8:16]), group 2 = mean(hs[16:24]),
      group 3 = mean(hs[24:32]), group 4 = hs[32] (post final layer_norm).
    """
    g = Graph(store, logger, workspace_bytes=4 << 30, opt_level=2)
    trt = g.trt
    f16 = trt.float16
    f32 = trt.float32

    mel_frames = cfg.max_source_positions * 2
    if cfg.encoder_layers < 4 or cfg.encoder_layers % 4 != 0:
        raise ValueError(
            f"Whisper encoder_layers ({cfg.encoder_layers}) must be a positive multiple of 4"
        )
    if (cfg.chunk_length_s * cfg.sampling_rate) != mel_frames * cfg.hop_length:
        raise ValueError(
            f"Whisper mel geometry mismatch: chunk_length_s*sampling_rate "
            f"({cfg.chunk_length_s * cfg.sampling_rate}) != 2*max_source_positions*hop_length "
            f"({mel_frames * cfg.hop_length})"
        )
    head_dim = cfg.d_model // cfg.encoder_attention_heads
    if cfg.d_model % cfg.encoder_attention_heads != 0:
        raise ValueError("Whisper d_model must be divisible by encoder_attention_heads")

    mel = g.add_input("mel_features", f16, (1, cfg.num_mel_bins, mel_frames))
    h = g.gelu_erf(g.conv1d(mel, "model.encoder.conv1", stride=1, padding=1, dtype=f16))
    h = g.gelu_erf(g.conv1d(h, "model.encoder.conv2", stride=2, padding=1, dtype=f16))
    h = g.transpose(h, (0, 2, 1))  # [1, max_source_positions, d_model]

    pos_emb = g.weight("model.encoder.embed_positions.weight", f16)
    pos_emb = g.reshape(pos_emb, (1, cfg.max_source_positions, cfg.d_model))
    h = g.add(h, pos_emb)

    hidden_states: list[trt.ITensor] = [g.cast(h, f32)]
    seq_len = cfg.max_source_positions

    for i in range(cfg.encoder_layers):
        p = f"model.encoder.layers.{i}"
        residual = h
        hn = g.layer_norm_fp32(
            h,
            f"{p}.self_attn_layer_norm.weight",
            f"{p}.self_attn_layer_norm.bias",
            1e-5,
            out_dtype=f16,
        )
        q = g.linear(hn, f"{p}.self_attn.q_proj", bias=True, dtype=f16)
        k = g.linear(hn, f"{p}.self_attn.k_proj", bias=False, dtype=f16)
        v = g.linear(hn, f"{p}.self_attn.v_proj", bias=True, dtype=f16)

        q = g.transpose(
            g.reshape(q, (1, seq_len, cfg.encoder_attention_heads, head_dim)), (0, 2, 1, 3)
        )
        k = g.transpose(
            g.reshape(k, (1, seq_len, cfg.encoder_attention_heads, head_dim)), (0, 2, 1, 3)
        )
        v = g.transpose(
            g.reshape(v, (1, seq_len, cfg.encoder_attention_heads, head_dim)), (0, 2, 1, 3)
        )
        attn = g.sdpa(q, k, v)
        attn = g.reshape(g.transpose(attn, (0, 2, 1, 3)), (1, seq_len, cfg.d_model))
        attn = g.linear(attn, f"{p}.self_attn.out_proj", bias=True, dtype=f16)
        h = g.cast(g.add(g.cast(residual, f32), g.cast(attn, f32)), f16)

        residual = h
        hn2 = g.layer_norm_fp32(
            h, f"{p}.final_layer_norm.weight", f"{p}.final_layer_norm.bias", 1e-5, out_dtype=f16
        )
        ff = g.gelu_erf(g.linear(hn2, f"{p}.fc1", bias=True, dtype=f16))
        ff = g.linear(ff, f"{p}.fc2", bias=True, dtype=f16)
        h = g.cast(g.add(g.cast(residual, f32), g.cast(ff, f32)), f16)

        if i < cfg.encoder_layers - 1:
            hidden_states.append(g.cast(h, f32))

    # HuggingFace WhisperEncoder applies final layer_norm BEFORE appending hidden_states[-1].
    h_final = g.layer_norm_fp32(
        h, "model.encoder.layer_norm.weight", "model.encoder.layer_norm.bias", 1e-5, out_dtype=f32
    )
    hidden_states.append(h_final)

    # Group hidden_states into 5 bands matching upstream (for 32 layers -> 33 states: 0..7, 8..15, 16..23, 24..31, 32).
    n_pre = cfg.encoder_layers
    group_size = max(1, n_pre // 4)
    groups: list[trt.ITensor] = []
    for gi in range(4):
        start = gi * group_size
        end = min(n_pre, (gi + 1) * group_size) if gi < 3 else n_pre
        acc = hidden_states[start]
        for idx in range(start + 1, end):
            acc = g.add(acc, hidden_states[idx])
        cnt = max(1, end - start)
        if cnt > 1:
            acc = g.mul(acc, g.scalar(1.0 / float(cnt), 3))
        groups.append(g.reshape(acc, (1, seq_len, 1, cfg.d_model)))
    groups.append(g.reshape(hidden_states[-1], (1, seq_len, 1, cfg.d_model)))

    stacked = g.concat(groups, axis=2)  # [1, max_source_positions, 5, d_model]
    g.mark_output(stacked, "audio_features", f32)
    return g.build_to_stream(stream)

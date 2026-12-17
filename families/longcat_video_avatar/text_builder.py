# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""UMT5-XXL text encoder TensorRT chunk builders + raw BF16 token embedding table."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from .checkpoint import SafetensorsStore, UMT5Config
from .graph import Graph

if TYPE_CHECKING:
    import tensorrt as trt


def compute_umt5_relative_position_buckets(
    seq_len: int,
    num_buckets: int = 32,
    max_distance: int = 128,
) -> np.ndarray:
    """Bidirectional T5/UMT5 relative position bucket matrix [seq_len, seq_len]."""
    q_pos = np.arange(seq_len, dtype=np.int64)[:, None]
    k_pos = np.arange(seq_len, dtype=np.int64)[None, :]
    relative_position = k_pos - q_pos

    half_buckets = num_buckets // 2
    buckets = (relative_position > 0).astype(np.int64) * half_buckets
    rel_abs = np.abs(relative_position)

    max_exact = half_buckets // 2
    is_small = rel_abs < max_exact
    safe_rel = np.maximum(rel_abs.astype(np.float64), 1.0)
    large_val = max_exact + (
        np.log(safe_rel / float(max_exact))
        / math.log(float(max_distance) / float(max_exact))
        * float(half_buckets - max_exact)
    ).astype(np.int64)
    large_val = np.minimum(large_val, half_buckets - 1)
    buckets = buckets + np.where(is_small, rel_abs, large_val)
    return buckets


def write_umt5_embedding_table(store: SafetensorsStore, stream) -> int:
    """Stream raw BF16 token embedding rows [vocab_size, d_model] directly from mmap to bundle."""
    total_bytes = 0
    for chunk in store.iter_bf16_u16_rows("shared.weight", row_block=4096):
        raw = chunk.tobytes()
        stream.write(raw)
        total_bytes += len(raw)
    return total_bytes


def build_umt5_chunk(
    cfg: UMT5Config,
    store: SafetensorsStore,
    logger: trt.Logger,
    *,
    layer_start: int,
    layer_end: int,
    max_seq_len: int,
    include_final_norm: bool,
    stream,
) -> int:
    """Build one chunk of UMT5-XXL encoder layers (BF16 compute, FP32 RMSNorm & attention softmax)."""
    g = Graph(store, logger, workspace_bytes=4 << 30, opt_level=2)
    trt = g.trt
    bf16 = trt.bfloat16
    f32 = trt.float32

    x = g.add_input("hidden_states", bf16, (1, max_seq_len, cfg.d_model))
    attn_mask = g.add_input("attention_mask", f32, (1, 1, 1, max_seq_len))

    buckets = compute_umt5_relative_position_buckets(
        max_seq_len,
        num_buckets=cfg.relative_attention_num_buckets,
        max_distance=cfg.relative_attention_max_distance,
    )
    inner_dim = cfg.num_heads * cfg.d_kv

    for layer_idx in range(layer_start, layer_end):
        p0 = f"encoder.block.{layer_idx}.layer.0"
        p1 = f"encoder.block.{layer_idx}.layer.1"

        # Pre-norm self-attention (UMT5 uses per-layer relative_attention_bias, NO 1/sqrt(d_kv) scaling!).
        normed = g.rms_norm_fp32(
            x, f"{p0}.layer_norm.weight", cfg.layer_norm_epsilon, out_dtype=bf16
        )
        q = g.linear(normed, f"{p0}.SelfAttention.q", bias=False, dtype=bf16)
        k = g.linear(normed, f"{p0}.SelfAttention.k", bias=False, dtype=bf16)
        v = g.linear(normed, f"{p0}.SelfAttention.v", bias=False, dtype=bf16)

        q = g.transpose(g.reshape(q, (1, max_seq_len, cfg.num_heads, cfg.d_kv)), (0, 2, 1, 3))
        k = g.transpose(g.reshape(k, (1, max_seq_len, cfg.num_heads, cfg.d_kv)), (0, 2, 1, 3))
        v = g.transpose(g.reshape(v, (1, max_seq_len, cfg.num_heads, cfg.d_kv)), (0, 2, 1, 3))

        # Per-layer UMT5 relative attention bias: [num_buckets, num_heads] -> [1, num_heads, S, S]
        rel_w = store.read_f32(f"{p0}.SelfAttention.relative_attention_bias.weight")
        rel_bias = rel_w[buckets].transpose(2, 0, 1)[None, :, :, :]
        bias_t = g.add(g.const_f32(rel_bias), attn_mask)

        attn_out = g.sdpa(q, k, v, scale=1.0, attn_bias=bias_t)
        attn_out = g.reshape(g.transpose(attn_out, (0, 2, 1, 3)), (1, max_seq_len, inner_dim))
        attn_out = g.linear(attn_out, f"{p0}.SelfAttention.o", bias=False, dtype=bf16)
        x = g.cast(g.add(g.cast(x, f32), g.cast(attn_out, f32)), bf16)

        # Pre-norm gated GELU FFN (T5DenseGatedActDense with gelu_new)
        normed_ff = g.rms_norm_fp32(
            x, f"{p1}.layer_norm.weight", cfg.layer_norm_epsilon, out_dtype=bf16
        )
        h_gate = g.gelu_tanh(
            g.linear(normed_ff, f"{p1}.DenseReluDense.wi_0", bias=False, dtype=bf16)
        )
        h_lin = g.linear(normed_ff, f"{p1}.DenseReluDense.wi_1", bias=False, dtype=bf16)
        h_ff = g.linear(g.mul(h_gate, h_lin), f"{p1}.DenseReluDense.wo", bias=False, dtype=bf16)
        x = g.cast(g.add(g.cast(x, f32), g.cast(h_ff, f32)), bf16)

    if include_final_norm:
        x = g.rms_norm_fp32(
            x, "encoder.final_layer_norm.weight", cfg.layer_norm_epsilon, out_dtype=bf16
        )

    g.mark_output(x, "hidden_states_out", bf16)
    return g.build_to_stream(stream)

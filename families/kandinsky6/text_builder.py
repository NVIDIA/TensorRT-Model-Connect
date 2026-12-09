# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Qwen2.5-VL LM and CLIPTextModel TensorRT builders for Kandinsky 6."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .checkpoint import (
    QWEN_TEMPLATE_PREFIX_TOKENS,
    ClipTextConfig,
    QwenTextConfig,
    SafetensorsStore,
)

if TYPE_CHECKING:
    from .graph import Graph


def qwen_chunk_ranges(num_layers: int, max_layers_per_chunk: int = 7) -> list[tuple[int, int]]:
    return [
        (start, min(start + max_layers_per_chunk, num_layers))
        for start in range(0, num_layers, max_layers_per_chunk)
    ]


def _qwen_1d_rope_tables(
    seq_len: int, head_dim: int, rope_theta: float
) -> tuple[np.ndarray, np.ndarray]:
    # Pure text sequences in Qwen2.5-VL collapse all 3 mRoPE sections to 0..seq_len-1.
    inv_freq = 1.0 / (rope_theta ** (np.arange(0, head_dim, 2, dtype=np.float64) / float(head_dim)))
    if not np.isfinite(inv_freq).all():
        raise ValueError(f"Non-finite Qwen RoPE inverse frequencies for rope_theta={rope_theta}")
    positions = np.arange(seq_len, dtype=np.float64)[:, None]
    angles_f64 = positions * inv_freq[None, :]
    f32_max = float(np.finfo(np.float32).max)
    if not np.isfinite(angles_f64).all() or float(np.max(np.abs(angles_f64))) > f32_max:
        raise ValueError(
            f"Qwen RoPE angles overflow float32 at seq_len={seq_len} for rope_theta={rope_theta}"
        )
    angles = angles_f64.astype(np.float32)
    full = np.concatenate([angles, angles], axis=-1).reshape(1, seq_len, 1, head_dim)
    cos_t = np.cos(full).astype(np.float32)
    sin_t = np.sin(full).astype(np.float32)
    if not (np.isfinite(cos_t).all() and np.isfinite(sin_t).all()):
        raise ValueError("Non-finite Qwen RoPE cosine/sine tables")
    return cos_t, sin_t


def populate_qwen_embed(g: Graph, cfg: QwenTextConfig, full_seq_len: int) -> None:
    trt = g.trt
    assert g.store is not None
    ids = g.add_input("input_ids", trt.int32, (1, full_seq_len))
    table = g.const(g.store.read_f32("model.embed_tokens.weight"), trt.bfloat16)
    hidden = g.gather(table, ids, axis=0)
    g.mark_output(hidden, "hidden", trt.bfloat16)


def populate_qwen_chunk(
    g: Graph,
    cfg: QwenTextConfig,
    full_seq_len: int,
    layer_start: int,
    layer_end: int,
    *,
    apply_final_norm: bool,
) -> None:
    trt = g.trt
    hidden = g.add_input("hidden", trt.bfloat16, (1, full_seq_len, cfg.hidden_size))
    attn_mask = g.add_input("attn_mask", trt.float32, (1, 1, full_seq_len, full_seq_len))

    cos_np, sin_np = _qwen_1d_rope_tables(full_seq_len, cfg.head_dim, cfg.rope_theta)
    cos = g.const(cos_np, trt.float32)
    sin = g.const(sin_np, trt.float32)
    kv_groups = cfg.num_attention_heads // cfg.num_key_value_heads

    for layer_idx in range(layer_start, layer_end):
        p = f"model.layers.{layer_idx}"
        norm1 = g.rms_norm(
            hidden,
            f"{p}.input_layernorm.weight",
            cfg.rms_norm_eps,
            round_before_weight=True,
            out_dtype=trt.bfloat16,
        )
        q = g.reshape(
            g.linear(norm1, f"{p}.self_attn.q_proj", compute_dtype=trt.bfloat16),
            (1, full_seq_len, cfg.num_attention_heads, cfg.head_dim),
        )
        k = g.reshape(
            g.linear(norm1, f"{p}.self_attn.k_proj", compute_dtype=trt.bfloat16),
            (1, full_seq_len, cfg.num_key_value_heads, cfg.head_dim),
        )
        v = g.reshape(
            g.linear(norm1, f"{p}.self_attn.v_proj", compute_dtype=trt.bfloat16),
            (1, full_seq_len, cfg.num_key_value_heads, cfg.head_dim),
        )
        q = g.rope_rotate_half(q, cos, sin)
        k = g.rope_rotate_half(k, cos, sin)
        if kv_groups > 1:
            k5 = g.reshape(k, (1, full_seq_len, cfg.num_key_value_heads, 1, cfg.head_dim))
            v5 = g.reshape(v, (1, full_seq_len, cfg.num_key_value_heads, 1, cfg.head_dim))
            k = g.reshape(
                g.concat([k5] * kv_groups, axis=3),
                (1, full_seq_len, cfg.num_attention_heads, cfg.head_dim),
            )
            v = g.reshape(
                g.concat([v5] * kv_groups, axis=3),
                (1, full_seq_len, cfg.num_attention_heads, cfg.head_dim),
            )
        ctx_bhsd = g.sdpa_explicit_fp32(
            g.transpose(q, (0, 2, 1, 3)),
            g.transpose(k, (0, 2, 1, 3)),
            g.transpose(v, (0, 2, 1, 3)),
            mask=attn_mask,
            out_dtype=trt.bfloat16,
        )
        attn_flat = g.reshape(
            g.transpose(ctx_bhsd, (0, 2, 1, 3)), (1, full_seq_len, cfg.hidden_size)
        )
        attn_out = g.linear(
            attn_flat, f"{p}.self_attn.o_proj", compute_dtype=trt.bfloat16, bias=False
        )
        hidden = g.add(hidden, attn_out, out_dtype=trt.bfloat16)

        norm2 = g.rms_norm(
            hidden,
            f"{p}.post_attention_layernorm.weight",
            cfg.rms_norm_eps,
            round_before_weight=True,
            out_dtype=trt.bfloat16,
        )
        gate = g.linear(norm2, f"{p}.mlp.gate_proj", compute_dtype=trt.bfloat16, bias=False)
        up = g.linear(norm2, f"{p}.mlp.up_proj", compute_dtype=trt.bfloat16, bias=False)
        # Preserve Qwen2MLP's BF16 rounding between F.silu(gate) and `* up`.
        gated = g.mul(g.silu(gate, out_dtype=trt.bfloat16), up, out_dtype=trt.bfloat16)
        down = g.linear(gated, f"{p}.mlp.down_proj", compute_dtype=trt.bfloat16, bias=False)
        hidden = g.add(hidden, down, out_dtype=trt.bfloat16)

    if apply_final_norm:
        hidden = g.rms_norm(
            hidden,
            "model.norm.weight",
            cfg.rms_norm_eps,
            round_before_weight=True,
            out_dtype=trt.bfloat16,
        )
        prompt_len = full_seq_len - QWEN_TEMPLATE_PREFIX_TOKENS
        cropped = g.slice_static(
            hidden,
            (0, QWEN_TEMPLATE_PREFIX_TOKENS, 0),
            (1, prompt_len, cfg.hidden_size),
        )
        g.mark_output(cropped, "prompt_embeds", trt.bfloat16)
    else:
        g.mark_output(hidden, "hidden_out", trt.bfloat16)


def populate_clip_encoder(g: Graph, cfg: ClipTextConfig, store: SafetensorsStore) -> None:
    """Build `clip.plan` as an explicit FP32 precision component (see `families/kandinsky6/README.md`)
    emitting BF16 `pooled_embeds` to match the DiT text-conditioning input contract."""
    trt = g.trt
    seq_len = cfg.max_position_embeddings
    pfx = "text_model." if "text_model.embeddings.token_embedding.weight" in store.headers else ""

    input_ids = g.add_input("input_ids", trt.int32, (1, seq_len))
    eos_index = g.add_input("eos_index", trt.int32, (1,))
    attn_mask = g.add_input("attn_mask", trt.float32, (1, 1, seq_len, seq_len))

    tok_table = g.const(store.read_f32(f"{pfx}embeddings.token_embedding.weight"), trt.float32)
    tok_emb = g.gather(tok_table, input_ids, axis=0)
    pos_emb = g.const(
        store.read_f32(f"{pfx}embeddings.position_embedding.weight").reshape(
            1, seq_len, cfg.hidden_size
        ),
        trt.float32,
    )
    hidden = g.add(tok_emb, pos_emb, out_dtype=trt.float32)

    for idx in range(cfg.num_hidden_layers):
        lp = f"{pfx}encoder.layers.{idx}"
        norm1 = g.layer_norm(hidden, f"{lp}.layer_norm1", cfg.layer_norm_eps, out_dtype=trt.float32)
        q = g.reshape(
            g.linear(norm1, f"{lp}.self_attn.q_proj", compute_dtype=trt.float32),
            (1, seq_len, cfg.num_attention_heads, cfg.head_dim),
        )
        k = g.reshape(
            g.linear(norm1, f"{lp}.self_attn.k_proj", compute_dtype=trt.float32),
            (1, seq_len, cfg.num_attention_heads, cfg.head_dim),
        )
        v = g.reshape(
            g.linear(norm1, f"{lp}.self_attn.v_proj", compute_dtype=trt.float32),
            (1, seq_len, cfg.num_attention_heads, cfg.head_dim),
        )
        ctx_bhsd = g.sdpa_explicit_fp32(
            g.transpose(q, (0, 2, 1, 3)),
            g.transpose(k, (0, 2, 1, 3)),
            g.transpose(v, (0, 2, 1, 3)),
            mask=attn_mask,
            out_dtype=trt.float32,
        )
        attn_out = g.linear(
            g.reshape(g.transpose(ctx_bhsd, (0, 2, 1, 3)), (1, seq_len, cfg.hidden_size)),
            f"{lp}.self_attn.out_proj",
            compute_dtype=trt.float32,
        )
        hidden = g.add(hidden, attn_out, out_dtype=trt.float32)

        norm2 = g.layer_norm(hidden, f"{lp}.layer_norm2", cfg.layer_norm_eps, out_dtype=trt.float32)
        fc1 = g.linear(norm2, f"{lp}.mlp.fc1", compute_dtype=trt.float32)
        fc2 = g.linear(
            g.quick_gelu(fc1, out_dtype=trt.float32), f"{lp}.mlp.fc2", compute_dtype=trt.float32
        )
        hidden = g.add(hidden, fc2, out_dtype=trt.float32)

    final_h = g.layer_norm(
        hidden, f"{pfx}final_layer_norm", cfg.layer_norm_eps, out_dtype=trt.float32
    )
    flat_h = g.reshape(final_h, (seq_len, cfg.hidden_size))
    pooled = g.gather(flat_h, eos_index, axis=0)  # [1, hidden_size]
    g.mark_output(pooled, "pooled_embeds", trt.bfloat16)

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Qwen4-MoE Qwen Sparse Attention (QSA) with compressed block indexer in TensorRT."""

from __future__ import annotations

import math

import numpy as np
import tensorrt as trt

from .checkpoint import SafetensorsCheckpoint
from .config import Qwen4MoeTextConfig
from .residual import gated_sublayer
from .trt_ops import TrtGraph


def sparse_attention(
    g: TrtGraph,
    hidden: trt.ITensor,
    positions: trt.ITensor,
    rotary: trt.ITensor,
    past: tuple[trt.ITensor, trt.ITensor, trt.ITensor],
    checkpoint: SafetensorsCheckpoint,
    prefix: str,
    config: Qwen4MoeTextConfig,
) -> tuple[trt.ITensor, tuple[trt.ITensor, trt.ITensor, trt.ITensor]]:
    """Append tokens to K/V/index caches, run QSA block indexer, and compute FP32-accum attention."""
    old_key, old_value, old_index = past
    capacity = int(old_key.shape[0])
    group_size = config.indexer_compress_ratio
    if capacity <= 0 or capacity % group_size != 0:
        raise ValueError(
            f"QSA KV capacity ({capacity}) must be positive and divisible by compress_ratio ({group_size})"
        )
    groups = capacity // group_size
    block_budget = min(groups, config.indexer_budget // group_size)

    h_size = config.hidden_size
    n_heads = config.num_attention_heads
    kv_heads = config.num_key_value_heads
    gqa_group = n_heads // kv_heads
    head_dim = config.head_dim
    rotary_dim = config.rotary_dim
    half_rot = rotary_dim // 2
    idx_heads = config.indexer_n_heads
    idx_dim = config.indexer_head_dim
    eps = config.rms_norm_eps

    def _rotate_fp32(x: trt.ITensor, table: trt.ITensor, width: int) -> trt.ITensor:
        """Apply partial NeoX RoPE in FP32 and cast back to BF16."""
        fp = g.cast(x, trt.float32)
        cos = g.reshape(g.columns(table, 0, half_rot), (0, 1, half_rot))
        sin = g.reshape(g.columns(table, half_rot, rotary_dim), (0, 1, half_rot))
        a = g.columns(fp, 0, half_rot)
        b = g.columns(fp, half_rot, rotary_dim)
        left = g.sub(g.mul(a, cos), g.mul(b, sin))
        right = g.add(g.mul(b, cos), g.mul(a, sin))
        parts = [left, right]
        if width > rotary_dim:
            parts.append(g.columns(fp, rotary_dim, width))
        return g.cast(g.concat(parts, axis=2), trt.bfloat16)

    physical = g.reshape(positions, (-1, 1))
    current_rope = g.gather(rotary, positions, 0)

    def _scatter_update(old: trt.ITensor, current: trt.ITensor) -> trt.ITensor:
        return g.n.add_scatter(old, physical, current, trt.ScatterMode.ND).get_output(0)

    q_w = checkpoint.bf16(f"{prefix}.q_proj.weight", (n_heads * head_dim * 2, h_size))
    k_w = checkpoint.bf16(f"{prefix}.k_proj.weight", (kv_heads * head_dim, h_size))
    v_w = checkpoint.bf16(f"{prefix}.v_proj.weight", (kv_heads * head_dim, h_size))
    o_w = checkpoint.bf16(f"{prefix}.o_proj.weight", (h_size, n_heads * head_dim))
    q_norm_w = checkpoint.bf16(f"{prefix}.q_norm.weight", (head_dim,), fp32=True).reshape(
        1, 1, head_dim
    )
    k_norm_w = checkpoint.bf16(f"{prefix}.k_norm.weight", (head_dim,), fp32=True).reshape(
        1, 1, head_dim
    )

    q_proj = g.reshape(
        g.linear(hidden, q_w, out_dtype=trt.bfloat16, fp32_accum=True), (0, n_heads, head_dim * 2)
    )
    q_raw = g.columns(q_proj, 0, head_dim)
    gate = g.reshape(g.columns(q_proj, head_dim, head_dim * 2), (0, n_heads * head_dim))
    q = _rotate_fp32(
        g.rms_norm_zero_centered(q_raw, q_norm_w, eps, axis=2, out_dtype=trt.bfloat16),
        current_rope,
        head_dim,
    )

    k_raw = g.reshape(
        g.linear(hidden, k_w, out_dtype=trt.bfloat16, fp32_accum=True), (0, kv_heads, head_dim)
    )
    k_rot = _rotate_fp32(
        g.rms_norm_zero_centered(k_raw, k_norm_w, eps, axis=2, out_dtype=trt.bfloat16),
        current_rope,
        head_dim,
    )
    k_cache = _scatter_update(old_key, k_rot)

    v_raw = g.reshape(
        g.linear(hidden, v_w, out_dtype=trt.bfloat16, fp32_accum=True), (0, kv_heads, head_dim)
    )
    v_cache = _scatter_update(old_value, v_raw)

    # QSA compressed block indexer.
    idx_w = checkpoint.bf16(
        f"{prefix}.indexer.index_qk_proj.weight", ((idx_heads + 1) * idx_dim, h_size)
    )
    idx_q_norm_w = checkpoint.bf16(
        f"{prefix}.indexer.q_layernorm.weight", (idx_dim,), fp32=True
    ).reshape(1, 1, idx_dim)
    idx_k_norm_w = checkpoint.bf16(
        f"{prefix}.indexer.k_layernorm.weight", (idx_dim,), fp32=True
    ).reshape(1, 1, idx_dim)

    idx_proj = g.linear(hidden, idx_w, out_dtype=trt.bfloat16, fp32_accum=True)
    iq_raw = g.reshape(g.columns(idx_proj, 0, idx_heads * idx_dim), (0, idx_heads, idx_dim))
    iq = _rotate_fp32(
        g.rms_norm_zero_centered(iq_raw, idx_q_norm_w, eps, axis=2, out_dtype=trt.bfloat16),
        current_rope,
        idx_dim,
    )
    ik_new = g.columns(idx_proj, idx_heads * idx_dim, (idx_heads + 1) * idx_dim)
    ik_cache = _scatter_update(old_index, ik_new)

    blocks = g.reshape(g.cast(ik_cache, trt.float32), (groups, group_size, idx_dim))
    pooled = g.cast(
        g.n.add_reduce(blocks, trt.ReduceOperation.AVG, 1 << 1, keep_dims=True).get_output(0),
        trt.bfloat16,
    )
    block_rope = g.gather(rotary, g.const(np.arange(0, capacity, group_size, dtype=np.int32)), 0)
    bk = _rotate_fp32(
        g.rms_norm_zero_centered(pooled, idx_k_norm_w, eps, axis=2, out_dtype=trt.bfloat16),
        block_rope,
        idx_dim,
    )

    qidx = g.reshape(g.cast(iq, trt.float32), (-1, idx_dim))
    kidx = g.reshape(g.cast(bk, trt.float32), (groups, idx_dim))
    dots = g.n.add_matrix_multiply(
        qidx, trt.MatrixOperation.NONE, kidx, trt.MatrixOperation.TRANSPOSE
    ).get_output(0)
    dots = g.n.add_activation(
        g.reshape(dots, (-1, idx_heads, groups)), trt.ActivationType.RELU
    ).get_output(0)
    scores = g.n.add_reduce(dots, trt.ReduceOperation.SUM, 1 << 1, keep_dims=False).get_output(0)
    scores = g.div(scores, g.scalar(math.sqrt(idx_dim), 2, np.float32))

    visible_groups = g.elt(
        g.add(physical, g.const(np.array([[1]], dtype=np.int32))),
        g.const(np.array([[group_size]], dtype=np.int32)),
        trt.ElementWiseOperation.FLOOR_DIV,
    )
    group_ids = g.const(np.arange(groups, dtype=np.int32)[None, :])
    complete = g.elt(group_ids, visible_groups, trt.ElementWiseOperation.LESS)

    if groups > block_budget:
        # Sparse path: gather only the selected block_budget*group_size + (group_size-1) KV slots
        # before QK^T and P@V so main attention stays O(budget) instead of O(capacity).
        ranked = g.n.add_select(
            complete, scores, g.const(np.array([[-np.inf]], dtype=np.float32))
        ).get_output(0)
        topk_layer = g.n.add_topk(ranked, trt.TopKOperation.MAX, block_budget, 1 << 1)
        top_scores = topk_layer.get_output(0)
        selected_blocks = topk_layer.get_output(1)  # [T, block_budget]
        block_valid = g.elt(
            top_scores, g.const(np.array([[-np.inf]], dtype=np.float32)), trt.ElementWiseOperation.GREATER
        )  # [T, block_budget]

        offsets = g.const(np.arange(group_size, dtype=np.int32).reshape(1, 1, group_size))
        blk_toks = g.add(
            g.mul(
                g.reshape(selected_blocks, (-1, block_budget, 1)),
                g.const(np.array([[[group_size]]], dtype=np.int32)),
            ),
            offsets,
        )
        blk_toks = g.reshape(blk_toks, (-1, block_budget * group_size))
        blk_mask = g.reshape(
            g.concat([g.reshape(block_valid, (-1, block_budget, 1))] * group_size, axis=2),
            (-1, block_budget * group_size),
        )

        if group_size > 1:
            tail_offsets = g.const(np.arange(group_size - 1, dtype=np.int32).reshape(1, group_size - 1))
            tail_toks = g.add(
                g.mul(visible_groups, g.const(np.array([[group_size]], dtype=np.int32))),
                tail_offsets,
            )
            tail_mask = g.unary(
                g.elt(tail_toks, physical, trt.ElementWiseOperation.GREATER),
                trt.UnaryOperation.NOT,
            )
            cap_max = g.const(np.array([[capacity - 1]], dtype=np.int32))
            tail_toks_safe = g.elt(tail_toks, cap_max, trt.ElementWiseOperation.MIN)
            gathered_ids = g.concat([blk_toks, tail_toks_safe], axis=1)
            gathered_mask = g.concat([blk_mask, tail_mask], axis=1)
        else:
            gathered_ids = blk_toks
            gathered_mask = blk_mask

        sel_len = block_budget * group_size + (group_size - 1)
        # Gather K/V rows: [T, sel_len, kv_heads, head_dim] -> [kv_heads, T, sel_len, head_dim]
        k_sel = g.permute(g.cast(g.gather(k_cache, gathered_ids, 0), trt.float32), (2, 0, 1, 3))
        v_sel = g.permute(g.cast(g.gather(v_cache, gathered_ids, 0), trt.float32), (2, 0, 1, 3))
        q_4d = g.permute(
            g.reshape(g.cast(q, trt.float32), (0, kv_heads, gqa_group, head_dim)), (1, 0, 2, 3)
        )
        logits = g.n.add_matrix_multiply(
            q_4d, trt.MatrixOperation.NONE, k_sel, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        logits = g.mul(logits, g.scalar(head_dim**-0.5, 4, np.float32))
        masked = g.n.add_select(
            g.reshape(gathered_mask, (1, -1, 1, sel_len)),
            logits,
            g.scalar(-np.inf, 4, np.float32),
        ).get_output(0)
        softmax = g.n.add_softmax(masked)
        softmax.axes = 1 << 3
        context_4d = g.n.add_matrix_multiply(
            softmax.get_output(0), trt.MatrixOperation.NONE, v_sel, trt.MatrixOperation.NONE
        ).get_output(0)
        context = g.reshape(g.permute(context_4d, (1, 0, 2, 3)), (-1, n_heads * head_dim))
    else:
        token_ids = np.arange(capacity, dtype=np.int32)
        by_token = g.gather(complete, g.const(token_ids // group_size), 1)
        partial = g.elt(
            g.const((token_ids // group_size)[None, :]), visible_groups, trt.ElementWiseOperation.EQUAL
        )
        after = g.elt(g.const(token_ids[None, :]), physical, trt.ElementWiseOperation.GREATER)
        not_after = g.unary(after, trt.UnaryOperation.NOT)
        mask = g.elt(
            by_token,
            g.elt(partial, not_after, trt.ElementWiseOperation.AND),
            trt.ElementWiseOperation.OR,
        )

        # Explicit FP32 QK^T -> scale -> mask -> softmax -> P@V to preserve full precision at head_dim=256.
        query = g.reshape(
            g.permute(g.reshape(g.cast(q, trt.float32), (0, kv_heads, gqa_group, head_dim)), (1, 0, 2, 3)),
            (kv_heads, -1, head_dim),
        )
        k_t = g.permute(g.cast(k_cache, trt.float32), (1, 0, 2))
        logits = g.n.add_matrix_multiply(
            query, trt.MatrixOperation.NONE, k_t, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        logits = g.mul(
            g.reshape(logits, (kv_heads, -1, gqa_group, capacity)),
            g.scalar(head_dim**-0.5, 4, np.float32),
        )
        masked = g.n.add_select(
            g.reshape(mask, (1, -1, 1, capacity)),
            logits,
            g.scalar(-np.inf, 4, np.float32),
        ).get_output(0)
        softmax = g.n.add_softmax(masked)
        softmax.axes = 1 << 3
        prob = g.reshape(softmax.get_output(0), (kv_heads, -1, capacity))
        v_t = g.permute(g.cast(v_cache, trt.float32), (1, 0, 2))
        context = g.n.add_matrix_multiply(
            prob, trt.MatrixOperation.NONE, v_t, trt.MatrixOperation.NONE
        ).get_output(0)
        context = g.reshape(
            g.permute(g.reshape(context, (kv_heads, -1, gqa_group, head_dim)), (1, 0, 2, 3)),
            (-1, n_heads * head_dim),
        )
    gated = g.cast(g.mul(context, g.sigmoid(g.cast(gate, trt.float32))), trt.bfloat16)
    output = g.linear(gated, o_w, out_dtype=trt.bfloat16, fp32_accum=True)
    # Return only the newly computed [T, ...] cache rows instead of full capacity snapshots.
    return output, (k_rot, v_raw, ik_new)


def sparse_attention_sublayer(
    g: TrtGraph,
    hyper: trt.ITensor,
    positions: trt.ITensor,
    rotary: trt.ITensor,
    past: tuple[trt.ITensor, trt.ITensor, trt.ITensor],
    checkpoint: SafetensorsCheckpoint,
    layer_idx: int,
    config: Qwen4MoeTextConfig,
):
    prefix = f"model.language_model.layers.{layer_idx}"

    def _block(hidden: trt.ITensor):
        return sparse_attention(
            g, hidden, positions, rotary, past, checkpoint, prefix + ".self_attn", config
        )

    return gated_sublayer(
        g, hyper, checkpoint, prefix + ".attn_hyper_connection", config, _block
    )

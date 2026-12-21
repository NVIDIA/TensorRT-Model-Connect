# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Inkling 2 Loop language decoder TensorRT engine builders and serialization."""

from __future__ import annotations

import gc
import math

import numpy as np
import tensorrt as trt

from .checkpoint import SafetensorsCheckpoint
from .config import Inkling2LoopTextConfig
from .moe import (
    build_mxfp8_expert_engine,
    build_nvfp4_expert_engine,
    mxfp8_expert_record_bytes,
    nvfp4_expert_record_bytes,
    route_experts,
    write_layer_experts,
)
from .trt_ops import TrtGraph, build_engine


def _repeat_kv(
    g: TrtGraph, x: trt.ITensor, kv_heads: int, n_rep: int, head_dim: int
) -> trt.ITensor:
    """Expand `(kv_heads, S, hd)` -> `(kv_heads * n_rep, S, hd)`."""
    if n_rep == 1:
        return x
    expanded = g.reshape(x, (kv_heads, 1, -1, head_dim))
    tiled = g.concat([expanded] * n_rep, axis=1)
    return g.reshape(tiled, (kv_heads * n_rep, -1, head_dim))


def _apply_optional_message_gate(
    g: TrtGraph,
    h_fp32: trt.ITensor,
    msg_fp32: trt.ITensor,
    has_message: trt.ITensor,
    down_w: np.ndarray,
    forget_w: np.ndarray,
    gain_w: np.ndarray,
    eps: float,
) -> trt.ITensor:
    """Apply message gate when `has_message > 0.5`, else pass `h_fp32` unchanged via IEEE select."""
    gated = g.message_gate(h_fp32, msg_fp32, down_w, forget_w, gain_w, eps)
    flag_bool = g.elt(
        g.reshape(has_message, (1, 1)),
        g.scalar(0.5, trt.float32, 2),
        trt.ElementWiseOperation.GREATER,
    )
    return g.n.add_select(flag_bool, gated, h_fp32).get_output(0)


def _slice_message(g: TrtGraph, messages: trt.ITensor, slot: int, hidden: int) -> trt.ITensor:
    """Extract `messages[:, slot, :]` of shape `(T, H)` from `(T, 4, H)`."""
    t_dim = g.dim0_i64(messages)
    size = g.concat([t_dim, g.const(np.array([1, hidden], dtype=np.int64))], axis=0)
    sl = g.n.add_slice(messages, (0, slot, 0), (1, 1, hidden), (1, 1, 1))
    sl.set_input(2, size)
    return g.reshape(sl.get_output(0), (-1, hidden))


def _slice_query(g: TrtGraph, q_out: trt.ITensor, slot: int, hidden: int) -> trt.ITensor:
    """Extract `q_out[:, slot, :]` of shape `(T, H)` from `(T, Q, H)`."""
    t_dim = g.dim0_i64(q_out)
    size = g.concat([t_dim, g.const(np.array([1, hidden], dtype=np.int64))], axis=0)
    sl = g.n.add_slice(q_out, (0, slot, 0), (1, 1, hidden), (1, 1, 1))
    sl.set_input(2, size)
    return g.reshape(sl.get_output(0), (-1, hidden))


def build_embed_engine(
    checkpoint: SafetensorsCheckpoint,
    cfg: Inkling2LoopTextConfig,
    max_chunk: int,
    *,
    verbose: bool = False,
    timing_cache: bytearray | None = None,
) -> bytes:
    """Build `embed.plan`: token gather -> embed_norm -> substitute image vectors."""
    h = cfg.hidden_size
    embed_w = checkpoint.bf16("model.llm.embed.weight", (cfg.vocab_size, h))
    embed_norm_w = checkpoint.bf16("model.llm.embed_norm.weight", (h,))

    def _define(g: TrtGraph) -> None:
        token_ids = g.input("token_ids", trt.int32, (-1,))
        media_mask = g.input("media_mask", trt.int32, (-1, 1))
        media_vectors = g.input("media_vectors", trt.bfloat16, (-1, h))

        raw = g.gather(g.const(embed_w), token_ids, axis=0)
        embedded = g.rms_norm(raw, embed_norm_w, cfg.rms_norm_eps, out_dtype=trt.bfloat16)
        zero = g.const(np.zeros((1, 1), dtype=np.int32))
        mask = g.elt(media_mask, zero, trt.ElementWiseOperation.GREATER)
        selected = g.n.add_select(mask, media_vectors, embedded).get_output(0)
        g.output(selected, "hidden_states")

    opt = min(max_chunk, max(1, max_chunk // 2))
    prefill = {
        "token_ids": ((1,), (opt,), (max_chunk,)),
        "media_mask": ((1, 1), (opt, 1), (max_chunk, 1)),
        "media_vectors": ((1, h), (opt, h), (max_chunk, h)),
    }
    decode = {
        "token_ids": ((1,), (1,), (1,)),
        "media_mask": ((1, 1), (1, 1), (1, 1)),
        "media_vectors": ((1, h), (1, h), (1, h)),
    }
    return build_engine(_define, [prefill, decode], verbose=verbose, timing_cache=timing_cache)


def build_message_pass_engine(
    checkpoint: SafetensorsCheckpoint,
    cfg: Inkling2LoopTextConfig,
    max_chunk: int,
    *,
    verbose: bool = False,
    timing_cache: bytearray | None = None,
) -> bytes:
    """Build `message_pass.plan`: computes `(T, num_loop_layers, 4, H)` FP32 cross-pass messages."""
    h = cfg.hidden_size
    n_loop = cfg.num_loop_layers
    n_prev_blocks = n_loop // cfg.n_layers_per_attn_res_block - 1

    # Merge [query, mlp] and [key, value] queries -> (n_loop, 4, H) = [q, k, v, mlp].
    q_raw = checkpoint.fp32("model.llm.middle_cycle_cross_pass_queries", (2 * n_loop, h)).reshape(
        n_loop, 2, h
    )
    kv_raw = checkpoint.fp32(
        "model.llm.middle_cycle_cross_pass_kv_queries", (2 * n_loop, h)
    ).reshape(n_loop, 2, h)
    merged_q = np.ascontiguousarray(np.concatenate([q_raw[:, :1], kv_raw, q_raw[:, 1:]], axis=1))
    flat_q = merged_q.reshape(n_loop * 4, h)

    def _define(g: TrtGraph) -> None:
        prev_blocks = g.input("prev_block_states", trt.bfloat16, (-1, n_prev_blocks, h))
        prev_hidden = g.input("prev_hidden_states", trt.bfloat16, (-1, h))
        out = g.block_attn_res(prev_blocks, prev_hidden, flat_q, eps=1.0e-6)  # (T, n_loop * 4, H)
        g.output(g.reshape(out, (-1, n_loop, 4, h)), "messages")

    opt = min(max_chunk, max(1, max_chunk // 2))
    prefill = {
        "prev_block_states": (
            (1, n_prev_blocks, h),
            (opt, n_prev_blocks, h),
            (max_chunk, n_prev_blocks, h),
        ),
        "prev_hidden_states": ((1, h), (opt, h), (max_chunk, h)),
    }
    decode = {
        "prev_block_states": ((1, n_prev_blocks, h), (1, n_prev_blocks, h), (1, n_prev_blocks, h)),
        "prev_hidden_states": ((1, h), (1, h), (1, h)),
    }
    return build_engine(_define, [prefill, decode], verbose=verbose, timing_cache=timing_cache)


def build_layer_attn_engine(
    checkpoint: SafetensorsCheckpoint,
    cfg: Inkling2LoopTextConfig,
    layer_idx: int,
    max_chunk: int,
    capacity: int,
    *,
    verbose: bool = False,
    timing_cache: bytearray | None = None,
) -> bytes:
    """Build `layer.{layer_idx}.attn.plan`: attention residual -> self-attn -> post-attn conv -> MoE router."""
    h = cfg.hidden_size
    is_sliding = cfg.is_sliding_layer(layer_idx)
    is_loop = cfg.is_loop_layer(layer_idx)
    is_boundary = cfg.is_block_boundary(layer_idx)
    b_in = cfg.num_blocks_before_layer(layer_idx)
    heads = cfg.layer_num_heads(layer_idx)
    kv_heads = cfg.layer_num_kv_heads(layer_idx)
    hd = cfg.layer_head_dim(layer_idx)
    n_rep = heads // kv_heads
    kv_dim = kv_heads * hd
    rel_ext = cfg.layer_rel_extent(layer_idx)
    d_rel = cfg.d_rel
    k_sconv = cfg.sconv_kernel_size
    k_conv = cfg.conv_kernel_size
    p = f"model.llm.layers.{layer_idx}"

    # Attention residual queries: attn_queries.{layer_idx - 1} maps to layer_idx (offset=1).
    attn_query = None
    if layer_idx > 0:
        q_shape = (h,) if is_sliding else (3, h)
        attn_query = checkpoint.fp32(f"model.llm.attn_res.attn_queries.{layer_idx - 1}", q_shape)
    mlp_query = checkpoint.fp32(f"model.llm.attn_res.mlp_queries.{layer_idx}", (h,))

    if is_sliding:
        in_norm = checkpoint.bf16(f"{p}.attn_norm.weight", (h,))
        k_sconv_w = checkpoint.fp32(f"{p}.attn.k_sconv.weight", (kv_dim, 1, k_sconv)).reshape(
            kv_dim, k_sconv
        )
        v_sconv_w = checkpoint.fp32(f"{p}.attn.v_sconv.weight", (kv_dim, 1, k_sconv)).reshape(
            kv_dim, k_sconv
        )
    else:
        q_norm = checkpoint.bf16(f"{p}.q_input_norm.weight", (h,))
        k_norm = checkpoint.bf16(f"{p}.k_input_norm.weight", (h,))
        v_norm = checkpoint.bf16(f"{p}.v_input_norm.weight", (h,))
        k_dyn_static = checkpoint.bf16(f"{p}.attn.k_sconv.static_w", (k_sconv, kv_dim))
        k_dyn_proj = checkpoint.bf16(f"{p}.attn.k_sconv.weight_proj", (kv_heads * k_sconv, h))
        v_dyn_static = checkpoint.bf16(f"{p}.attn.v_sconv.static_w", (k_sconv, kv_dim))
        v_dyn_proj = checkpoint.bf16(f"{p}.attn.v_sconv.weight_proj", (kv_heads * k_sconv, h))

    wq = checkpoint.bf16(f"{p}.attn.wq_du.weight", (heads * hd, h))
    wk = checkpoint.bf16(f"{p}.attn.wk_dv.weight", (kv_dim, h))
    wv = checkpoint.bf16(f"{p}.attn.wv_dv.weight", (kv_dim, h))
    wo = checkpoint.bf16(f"{p}.attn.wo_ud.weight", (h, heads * hd))
    gate_attn = checkpoint.bf16(f"{p}.attn.gate_attn.weight", (heads * hd, h))
    sink_w = checkpoint.bf16(f"{p}.attn.attn_sink_proj.weight", (heads, h))
    q_clip_scale = checkpoint.bf16(f"{p}.attn.q_l2_clip.scale", (heads, hd))
    wr = checkpoint.bf16(f"{p}.attn.wr_du.weight", (heads * d_rel, h))
    rel_clip_scale = checkpoint.bf16(f"{p}.attn.rel_l2_clip.scale", (heads, d_rel))
    rel_proj = checkpoint.bf16(f"{p}.attn.rel_logits_proj.proj", (d_rel, rel_ext))

    post_attn_sconv_w = checkpoint.fp32(f"{p}.attn_sconv.weight", (h, 1, k_conv)).reshape(h, k_conv)
    mlp_norm = checkpoint.bf16(f"{p}.mlp_norm.weight", (h,))
    router_w = checkpoint.fp32(f"{p}.mlp.gate.weight", (cfg.n_routed_experts, h))
    router_bias = checkpoint.fp32(f"{p}.mlp.gate.bias", (cfg.n_routed_experts,))

    ctrl: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    if is_loop:
        rank = cfg.loop_gate_rank
        for name in ("attn", "k", "v", "mlp"):
            ctrl[name] = (
                checkpoint.bf16(f"{p}.controllers.{name}.down_weight", (rank, 2 * h)),
                checkpoint.fp32(f"{p}.controllers.{name}.forget_weight", (h, rank)),
                checkpoint.fp32(f"{p}.controllers.{name}.gain_weight", (h, rank)),
            )

    def _define(g: TrtGraph) -> None:
        hidden_in = g.input("hidden_states", trt.bfloat16, (-1, h))
        block_states = g.input("block_states", trt.bfloat16, (-1, b_in, h)) if b_in > 0 else None
        position_ids = g.input("position_ids", trt.int32, (-1,))
        past_key = g.input("past_key", trt.bfloat16, (kv_heads, -1, hd))
        past_value = g.input("past_value", trt.bfloat16, (kv_heads, -1, hd))
        attention_mask = g.input("attention_mask", trt.float32, (-1, -1))
        relative_distance = g.input("relative_distance", trt.int32, (-1, -1))
        k_conv_state = g.input("k_conv_state", trt.float32, (k_sconv - 1, kv_dim))
        v_conv_state = g.input("v_conv_state", trt.float32, (k_sconv - 1, kv_dim))
        post_attn_conv_state = g.input("post_attn_conv_state", trt.float32, (k_conv - 1, h))

        messages = None
        has_message = None
        if is_loop:
            messages = g.input("messages", trt.float32, (-1, 4, h))
            has_message = g.input("has_message", trt.float32, (1,))

        # 1. Attention-residual input
        if attn_query is None:
            q_h = k_h = v_h = g.cast(hidden_in, trt.float32)
        elif is_sliding:
            q_h = k_h = v_h = _slice_query(
                g, g.block_attn_res(block_states, hidden_in, attn_query, eps=1.0e-6), 0, h
            )
        else:
            qkv_res = g.block_attn_res(block_states, hidden_in, attn_query, eps=1.0e-6)
            q_h = _slice_query(g, qkv_res, 0, h)
            k_h = _slice_query(g, qkv_res, 1, h)
            v_h = _slice_query(g, qkv_res, 2, h)

        # 2. Cross-pass message gates for loop layers
        if is_loop:
            assert messages is not None and has_message is not None
            q_h = _apply_optional_message_gate(
                g,
                q_h,
                _slice_message(g, messages, 0, h),
                has_message,
                *ctrl["attn"],
                cfg.rms_norm_eps,
            )
            k_h = _apply_optional_message_gate(
                g, k_h, _slice_message(g, messages, 1, h), has_message, *ctrl["k"], cfg.rms_norm_eps
            )
            v_h = _apply_optional_message_gate(
                g, v_h, _slice_message(g, messages, 2, h), has_message, *ctrl["v"], cfg.rms_norm_eps
            )

        # 3. Pre-attention RMSNorm
        if is_sliding:
            q_in = g.rms_norm(q_h, in_norm, cfg.rms_norm_eps, out_dtype=trt.bfloat16)
            if is_loop:
                k_in = g.rms_norm(k_h, in_norm, cfg.rms_norm_eps, out_dtype=trt.bfloat16)
                v_in = g.rms_norm(v_h, in_norm, cfg.rms_norm_eps, out_dtype=trt.bfloat16)
            else:
                k_in = v_in = q_in
        else:
            q_in = g.rms_norm(q_h, q_norm, cfg.rms_norm_eps, out_dtype=trt.bfloat16)
            k_in = g.rms_norm(k_h, k_norm, cfg.rms_norm_eps, out_dtype=trt.bfloat16)
            v_in = g.rms_norm(v_h, v_norm, cfg.rms_norm_eps, out_dtype=trt.bfloat16)

        # 4. Q, K, V projections + short convolutions + norms
        q_raw = g.reshape(
            g.linear(q_in, wq, out_dtype=trt.bfloat16, fp32_accum=False), (-1, heads, hd)
        )
        if is_sliding:
            q_normed = g.scaled_l2_clip(
                q_raw, q_clip_scale, cfg.qk_l2_clip_threshold, out_dtype=trt.bfloat16
            )
        else:
            q_normed = g.log_scaled_l2_clip(
                q_raw,
                q_clip_scale,
                cfg.qk_l2_clip_threshold,
                position_ids,
                cfg.log_scaling_alpha,
                cfg.log_scaling_n_floor,
                out_dtype=trt.bfloat16,
            )
        q_states = g.permute(q_normed, (1, 0, 2))  # (heads, T, hd)

        k_lin = g.linear(k_in, wk, out_dtype=trt.bfloat16, fp32_accum=False)
        v_lin = g.linear(v_in, wv, out_dtype=trt.bfloat16, fp32_accum=False)
        if is_sliding:
            k_conved, new_k_state = g.static_sconv(
                k_lin, k_conv_state, k_sconv_w, k_sconv, out_dtype=trt.bfloat16
            )
            v_conved, new_v_state = g.static_sconv(
                v_lin, v_conv_state, v_sconv_w, k_sconv, out_dtype=trt.bfloat16
            )
        else:
            k_conved, new_k_state = g.dynamic_sconv(
                k_lin,
                k_in,
                k_conv_state,
                k_dyn_static,
                k_dyn_proj,
                kv_heads,
                k_sconv,
                out_dtype=trt.bfloat16,
            )
            v_conved, new_v_state = g.dynamic_sconv(
                v_lin,
                v_in,
                v_conv_state,
                v_dyn_static,
                v_dyn_proj,
                kv_heads,
                k_sconv,
                out_dtype=trt.bfloat16,
            )
        new_key = g.permute(
            g.l2_clip(
                g.reshape(k_conved, (-1, kv_heads, hd)),
                cfg.qk_l2_clip_threshold,
                out_dtype=trt.bfloat16,
            ),
            (1, 0, 2),
        )  # (kv_heads, T, hd)
        new_value = g.permute(
            g.rms_norm_unweighted(
                g.reshape(v_conved, (-1, kv_heads, hd)), cfg.rms_norm_eps, out_dtype=trt.bfloat16
            ),
            (1, 0, 2),
        )  # (kv_heads, T, hd)

        full_key = g.concat([past_key, new_key], axis=1)  # (kv_heads, P+T, hd)
        full_val = g.concat([past_value, new_value], axis=1)
        k_rep = _repeat_kv(g, full_key, kv_heads, n_rep, hd)  # (heads, K, hd)
        v_rep = _repeat_kv(g, full_val, kv_heads, n_rep, hd)

        # 5. Relative position bias: (heads, T, K) FP32
        rel_raw = g.reshape(
            g.linear(q_in, wr, out_dtype=trt.bfloat16, fp32_accum=False), (-1, heads, d_rel)
        )
        if is_sliding:
            rel_states = g.scaled_l2_clip(
                rel_raw, rel_clip_scale, cfg.rel_l2_clip_threshold, out_dtype=trt.bfloat16
            )
        else:
            rel_states = g.log_scaled_l2_clip(
                rel_raw,
                rel_clip_scale,
                cfg.rel_l2_clip_threshold,
                position_ids,
                cfg.log_scaling_alpha,
                cfg.log_scaling_n_floor,
                out_dtype=trt.bfloat16,
            )
        # rel_states @ proj -> (T, heads, rel_ext) -> (heads, T, rel_ext)
        rel_logits = g.permute(
            g.matmul(
                g.cast(rel_states, trt.float32),
                g.const(rel_proj.astype(np.float32).reshape(1, d_rel, rel_ext)),
            ),
            (1, 0, 2),
        )
        zero_i32 = g.scalar(0, trt.int32, 2)
        max_i32 = g.scalar(rel_ext - 1, trt.int32, 2)
        clamped_dist = g.minimum(g.maximum(relative_distance, zero_i32), max_i32)  # (T, K)
        # Broadcast index to (heads, T, K) for GatherMode.ELEMENT on axis 2.
        idx_3d = g.add(
            g.unsqueeze0(clamped_dist),
            g.const(np.zeros((heads, 1, 1), dtype=np.int32)),
        )
        pos_bias = g.gather_elements(rel_logits, idx_3d, axis=2)  # (heads, T, K)
        ge_zero = g.elt(
            relative_distance,
            g.scalar(-1, trt.int32, 2),
            trt.ElementWiseOperation.GREATER,
        )
        lt_ext = g.elt(
            relative_distance,
            g.scalar(rel_ext, trt.int32, 2),
            trt.ElementWiseOperation.LESS,
        )
        valid_rel = g.elt(ge_zero, lt_ext, trt.ElementWiseOperation.AND)
        pos_bias = g.n.add_select(
            g.unsqueeze0(valid_rel),
            pos_bias,
            g.scalar(0.0, trt.float32, 3),
        ).get_output(0)

        # 6. Attention logits + bias + causal/window mask + per-token sink softmax (FP32)
        attn_scores = g.mul(
            g.matmul(
                g.cast(q_states, trt.float32),
                g.cast(k_rep, trt.float32),
                op_b=trt.MatrixOperation.TRANSPOSE,
            ),
            g.scalar(1.0 / math.sqrt(float(hd)), trt.float32, 3),
        )
        attn_scores = g.add(attn_scores, pos_bias)
        attn_scores = g.add(attn_scores, g.unsqueeze0(attention_mask))

        sinks = g.cast(
            g.linear(q_in, sink_w, out_dtype=trt.bfloat16, fp32_accum=False), trt.float32
        )  # (T, heads)
        sinks_3d = g.reshape(g.permute(sinks, (1, 0)), (heads, -1, 1))
        combined = g.concat([attn_scores, sinks_3d], axis=2)  # (heads, T, K + 1)
        probs_all = g.softmax(combined, axis=2)

        # Drop trailing sink column -> (heads, T, K)
        k_shape = g.n.add_shape(attn_scores).get_output(0)  # [heads, T, K] int64
        sl_p = g.n.add_slice(probs_all, (0, 0, 0), (heads, 1, 1), (1, 1, 1))
        sl_p.set_input(2, k_shape)
        probs_bf16 = g.cast(sl_p.get_output(0), trt.bfloat16)

        attn_out = g.matmul(
            g.cast(probs_bf16, trt.float32),
            g.cast(v_rep, trt.float32),
        )  # (heads, T, hd) FP32
        attn_flat = g.reshape(g.permute(attn_out, (1, 0, 2)), (-1, heads * hd))
        # Gated output projection: sigmoid(gate_proj(q_in).float()) * attn_out -> bf16 -> o_proj
        gate = g.sigmoid(
            g.cast(g.linear(q_in, gate_attn, out_dtype=trt.bfloat16, fp32_accum=False), trt.float32)
        )
        gated_out = g.cast(g.mul(attn_flat, gate), trt.bfloat16)
        o_out = g.linear(gated_out, wo, out_dtype=trt.bfloat16, fp32_accum=False)

        # 7. Post-attention convolution + residual & block boundary update
        post_attn_bf16, new_post_attn_state = g.static_sconv(
            o_out, post_attn_conv_state, post_attn_sconv_w, k_conv, out_dtype=trt.bfloat16
        )
        post_attn_fp32 = g.cast(post_attn_bf16, trt.float32)
        if is_boundary:
            residual = post_attn_fp32
            h_in_3d = g.reshape(hidden_in, (-1, 1, h))
            mlp_blocks = (
                h_in_3d if block_states is None else g.concat([block_states, h_in_3d], axis=1)
            )
        else:
            residual = g.add(g.cast(hidden_in, trt.float32), post_attn_fp32)
            mlp_blocks = block_states

        # 8. MLP attention-residual + optional loop message gate + RMSNorm + FP32 router
        mlp_h = _slice_query(g, g.block_attn_res(mlp_blocks, residual, mlp_query, eps=1.0e-6), 0, h)
        if is_loop:
            assert messages is not None and has_message is not None
            mlp_h = _apply_optional_message_gate(
                g,
                mlp_h,
                _slice_message(g, messages, 3, h),
                has_message,
                *ctrl["mlp"],
                cfg.rms_norm_eps,
            )
        mlp_tokens = g.rms_norm(mlp_h, mlp_norm, cfg.rms_norm_eps, out_dtype=trt.bfloat16)
        topk_indices, topk_weights = route_experts(g, mlp_tokens, router_w, router_bias, cfg)

        g.output(mlp_tokens, "mlp_tokens")
        g.output(topk_indices, "topk_indices")
        g.output(topk_weights, "topk_weights")
        g.output(residual, "residual")
        g.output(new_key, "new_key")
        g.output(new_value, "new_value")
        g.output(new_k_state, "new_k_conv_state")
        g.output(new_v_state, "new_v_conv_state")
        g.output(new_post_attn_state, "new_post_attn_conv_state")

    max_past = min(capacity - 1, cfg.sliding_window_size - 1) if is_sliding else (capacity - 1)
    max_past = max(1, max_past)
    max_kv = max_past + max_chunk
    opt_t = min(max_chunk, max(1, max_chunk // 2))
    opt_past = min(max_past, max(1, 128))

    def _profile(t_min: int, t_opt: int, t_max: int, p_max: int, kv_max: int) -> dict[str, tuple]:
        p_opt = min(p_max, opt_past)
        spec: dict[str, tuple] = {
            "hidden_states": ((t_min, h), (t_opt, h), (t_max, h)),
            "position_ids": ((t_min,), (t_opt,), (t_max,)),
            "past_key": ((kv_heads, 1, hd), (kv_heads, p_opt, hd), (kv_heads, p_max, hd)),
            "past_value": ((kv_heads, 1, hd), (kv_heads, p_opt, hd), (kv_heads, p_max, hd)),
            "attention_mask": ((t_min, 1 + t_min), (t_opt, p_opt + t_opt), (t_max, kv_max)),
            "relative_distance": ((t_min, 1 + t_min), (t_opt, p_opt + t_opt), (t_max, kv_max)),
            "k_conv_state": ((k_sconv - 1, kv_dim), (k_sconv - 1, kv_dim), (k_sconv - 1, kv_dim)),
            "v_conv_state": ((k_sconv - 1, kv_dim), (k_sconv - 1, kv_dim), (k_sconv - 1, kv_dim)),
            "post_attn_conv_state": ((k_conv - 1, h), (k_conv - 1, h), (k_conv - 1, h)),
        }
        if b_in > 0:
            spec["block_states"] = ((t_min, b_in, h), (t_opt, b_in, h), (t_max, b_in, h))
        if is_loop:
            spec["messages"] = ((t_min, 4, h), (t_opt, 4, h), (t_max, 4, h))
            spec["has_message"] = ((1,), (1,), (1,))
        return spec

    prefill = _profile(1, opt_t, max_chunk, max_past, max_kv)
    decode = _profile(1, 1, 1, max_past, max_past + 1)
    return build_engine(_define, [prefill, decode], verbose=verbose, timing_cache=timing_cache)


def build_layer_post_engine(
    checkpoint: SafetensorsCheckpoint,
    cfg: Inkling2LoopTextConfig,
    layer_idx: int,
    max_chunk: int,
    *,
    verbose: bool = False,
    timing_cache: bytearray | None = None,
) -> bytes:
    """Build `layer.{layer_idx}.post.plan`: weighted MoE combine -> post-MLP sconv -> residual add."""
    h = cfg.hidden_size
    top_k = cfg.num_experts_per_tok
    k_conv = cfg.conv_kernel_size
    post_mlp_sconv_w = checkpoint.fp32(
        f"model.llm.layers.{layer_idx}.mlp_sconv.weight", (h, 1, k_conv)
    ).reshape(h, k_conv)

    def _define(g: TrtGraph) -> None:
        expert_outputs = g.input("expert_outputs", trt.bfloat16, (-1, top_k, h))
        topk_weights = g.input("topk_weights", trt.float32, (-1, top_k))
        residual = g.input("residual", trt.float32, (-1, h))
        post_mlp_conv_state = g.input("post_mlp_conv_state", trt.float32, (k_conv - 1, h))

        weighted = g.mul(
            g.cast(expert_outputs, trt.float32), g.reshape(topk_weights, (-1, top_k, 1))
        )
        moe_bf16 = g.cast(
            g.reduce(weighted, trt.ReduceOperation.SUM, axis=1, keep_dims=False), trt.bfloat16
        )
        post_mlp_bf16, new_state = g.static_sconv(
            moe_bf16, post_mlp_conv_state, post_mlp_sconv_w, k_conv, out_dtype=trt.bfloat16
        )
        out = g.cast(g.add(residual, g.cast(post_mlp_bf16, trt.float32)), trt.bfloat16)
        g.output(out, "hidden_states")
        g.output(new_state, "new_post_mlp_conv_state")

    opt = min(max_chunk, max(1, max_chunk // 2))
    prefill = {
        "expert_outputs": ((1, top_k, h), (opt, top_k, h), (max_chunk, top_k, h)),
        "topk_weights": ((1, top_k), (opt, top_k), (max_chunk, top_k)),
        "residual": ((1, h), (opt, h), (max_chunk, h)),
        "post_mlp_conv_state": ((k_conv - 1, h), (k_conv - 1, h), (k_conv - 1, h)),
    }
    decode = {
        "expert_outputs": ((1, top_k, h), (1, top_k, h), (1, top_k, h)),
        "topk_weights": ((1, top_k), (1, top_k), (1, top_k)),
        "residual": ((1, h), (1, h), (1, h)),
        "post_mlp_conv_state": ((k_conv - 1, h), (k_conv - 1, h), (k_conv - 1, h)),
    }
    return build_engine(_define, [prefill, decode], verbose=verbose, timing_cache=timing_cache)


def build_head_engine(
    checkpoint: SafetensorsCheckpoint,
    cfg: Inkling2LoopTextConfig,
    *,
    verbose: bool = False,
    timing_cache: bytearray | None = None,
) -> bytes:
    """Build `head.plan` for single-token final attention residual -> RMSNorm -> unpadded LM head -> softcap."""
    h = cfg.hidden_size
    b_final = (
        cfg.num_hidden_layers + cfg.n_layers_per_attn_res_block - 1
    ) // cfg.n_layers_per_attn_res_block
    output_query = checkpoint.fp32("model.llm.attn_res.output_query", (h,))
    final_norm = checkpoint.bf16("model.llm.norm.weight", (h,))
    unembed_full = checkpoint.bf16("model.llm.unembed.weight", (cfg.vocab_size, h))
    unembed = np.ascontiguousarray(unembed_full[: cfg.unpadded_vocab_size])

    def _define(g: TrtGraph) -> None:
        block_states = g.input("block_states", trt.bfloat16, (1, b_final, h))
        hidden_states = g.input("hidden_states", trt.bfloat16, (1, h))
        merged = g.reshape(
            g.block_attn_res(block_states, hidden_states, output_query, eps=1.0e-6), (1, h)
        )
        normed = g.rms_norm(merged, final_norm, cfg.rms_norm_eps, out_dtype=trt.bfloat16)
        raw_logits = g.linear(normed, unembed, out_dtype=trt.float32, fp32_accum=True)
        logits = g.softcap(raw_logits, cfg.final_logit_softcapping)
        g.output(logits, "logits")

    profile = {
        "block_states": ((1, b_final, h), (1, b_final, h), (1, b_final, h)),
        "hidden_states": ((1, h), (1, h), (1, h)),
    }
    return build_engine(_define, [profile], verbose=verbose, timing_cache=timing_cache)


def write_language_decoder(
    checkpoint: SafetensorsCheckpoint,
    writer,
    cfg: Inkling2LoopTextConfig,
    *,
    chunk: int,
    capacity: int,
    verbose: bool = False,
) -> dict:
    """Build and write all decoder engines and quantized expert tables into the bundle."""
    from .moe import detect_expert_format

    max_expert_record_bytes = 512 << 20
    detected_formats = [detect_expert_format(checkpoint, i) for i in range(cfg.num_hidden_layers)]
    nvfp4_bytes = nvfp4_expert_record_bytes(cfg)
    mxfp8_bytes = mxfp8_expert_record_bytes(cfg)
    if "nvfp4" in detected_formats and nvfp4_bytes > max_expert_record_bytes:
        raise ValueError(
            f"NVFP4 expert record size {nvfp4_bytes} exceeds runtime cap {max_expert_record_bytes}"
        )
    if "mxfp8" in detected_formats and mxfp8_bytes > max_expert_record_bytes:
        raise ValueError(
            f"MXFP8 expert record size {mxfp8_bytes} exceeds runtime cap {max_expert_record_bytes}"
        )

    timing_cache = bytearray()
    embed_plan = build_embed_engine(
        checkpoint, cfg, chunk, verbose=verbose, timing_cache=timing_cache
    )
    with writer.open_section("embed.plan") as sink:
        sink.write(embed_plan)
    del embed_plan
    gc.collect()

    msg_plan = build_message_pass_engine(
        checkpoint, cfg, chunk, verbose=verbose, timing_cache=timing_cache
    )
    with writer.open_section("message_pass.plan") as sink:
        sink.write(msg_plan)
    del msg_plan
    gc.collect()

    expert_formats: list[str] = []
    has_nvfp4 = False
    has_mxfp8 = False
    for layer_idx in range(cfg.num_hidden_layers):
        attn_plan = build_layer_attn_engine(
            checkpoint,
            cfg,
            layer_idx,
            chunk,
            capacity,
            verbose=verbose,
            timing_cache=timing_cache,
        )
        with writer.open_section(f"layer.{layer_idx}.attn.plan") as sink:
            sink.write(attn_plan)
        del attn_plan

        post_plan = build_layer_post_engine(
            checkpoint, cfg, layer_idx, chunk, verbose=verbose, timing_cache=timing_cache
        )
        with writer.open_section(f"layer.{layer_idx}.post.plan") as sink:
            sink.write(post_plan)
        del post_plan

        fmt = write_layer_experts(checkpoint, writer, cfg, layer_idx)
        expert_formats.append(fmt)
        has_nvfp4 = has_nvfp4 or (fmt == "nvfp4")
        has_mxfp8 = has_mxfp8 or (fmt == "mxfp8")
        gc.collect()

    if has_nvfp4:
        nvfp4_plan = build_nvfp4_expert_engine(
            cfg, chunk, verbose=verbose, timing_cache=timing_cache
        )
        with writer.open_section("expert_nvfp4.plan") as sink:
            sink.write(nvfp4_plan)
        del nvfp4_plan
        gc.collect()

    if has_mxfp8:
        mxfp8_plan = build_mxfp8_expert_engine(
            cfg, chunk, verbose=verbose, timing_cache=timing_cache
        )
        with writer.open_section("expert_mxfp8.plan") as sink:
            sink.write(mxfp8_plan)
        del mxfp8_plan
        gc.collect()

    head_plan = build_head_engine(checkpoint, cfg, verbose=verbose, timing_cache=timing_cache)
    with writer.open_section("head.plan") as sink:
        sink.write(head_plan)
    del head_plan
    gc.collect()

    return {
        "chunk": chunk,
        "capacity": capacity,
        "hidden_size": cfg.hidden_size,
        "vocab_size": cfg.vocab_size,
        "unpadded_vocab_size": cfg.unpadded_vocab_size,
        "num_layers": cfg.num_hidden_layers,
        "num_kv_heads": cfg.num_key_value_heads,
        "head_dim": cfg.head_dim,
        "swa_num_kv_heads": cfg.swa_num_key_value_heads,
        "swa_head_dim": cfg.swa_head_dim,
        "sliding_window_size": cfg.sliding_window_size,
        "conv_kernel_size": cfg.conv_kernel_size,
        "sconv_kernel_size": cfg.sconv_kernel_size,
        "n_layers_per_attn_res_block": cfg.n_layers_per_attn_res_block,
        "layer_types": list(cfg.layer_types),
        "num_experts": cfg.n_routed_experts,
        "num_experts_per_tok": cfg.num_experts_per_tok,
        "moe_intermediate_size": cfg.moe_intermediate_size,
        "expert_formats": expert_formats,
        "nvfp4_record_bytes": nvfp4_expert_record_bytes(cfg),
        "mxfp8_record_bytes": mxfp8_expert_record_bytes(cfg),
        "loop_layer_index_start": cfg.loop_layer_index_start,
        "loop_layer_index_end": cfg.loop_layer_index_end,
        "loop_num_passes": cfg.loop_num_passes,
    }

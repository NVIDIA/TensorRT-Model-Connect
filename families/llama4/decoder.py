# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Multi-stage Llama 4 hybrid iRoPE / NoPE top-1 MoE language decoder graph."""

from __future__ import annotations

import math

import numpy as np
import tensorrt as trt

from .config import PREFILL_CHUNK, TextConfig
from .graph import EW, MATRIX, Graph
from .rope import nope_scale_table, text_rope_tables


_MASKED_SCORE = float("-inf")


def _active_rows(g: Graph, cache: trt.ITensor, key_positions: trt.ITensor) -> trt.ITensor:
    """Slice ``[1, Hkv, len(key_positions), D]`` from ``[1, Hkv, C, D]``."""
    shape = g.net.add_shape(cache).get_output(0)
    leading = g.net.add_slice(shape, (0,), (2,), (1,)).get_output(0)
    trailing = g.net.add_slice(shape, (3,), (1,), (1,)).get_output(0)
    rows = g.net.add_shape(key_positions).get_output(0)
    size = g.concat([leading, rows, trailing], axis=0)
    layer = g.net.add_slice(cache, (0, 0, 0, 0), (1, 1, 1, 1), (1, 1, 1, 1))
    layer.set_input(2, size)
    return layer.get_output(0)


def _attention_masks(
    g: Graph,
    position_id: trt.ITensor,
    key_value_lengths: trt.ITensor,
    key_positions: trt.ITensor,
    chunk_size: int,
) -> tuple[trt.ITensor, trt.ITensor, trt.ITensor]:
    """Return ``(full_mask, chunked_mask, active_row_mask)`` as BOOL tensors."""
    q_pos = g.reshape(position_id, (1, 1, 1, -1, 1))
    k_pos = g.reshape(key_positions, (1, 1, 1, 1, -1))
    valid = g.reshape(key_value_lengths, (1, 1, 1, 1, 1))
    causal = g.binary(k_pos, g.add(q_pos, g.scalar(1, 5, trt.int32)), EW.LESS)
    active = g.binary(k_pos, valid, EW.LESS)
    full_mask = g.binary(causal, active, EW.AND)

    chunk_div = g.scalar(chunk_size, 5, trt.int32)
    q_chunk = g.binary(q_pos, chunk_div, EW.FLOOR_DIV)
    k_chunk = g.binary(k_pos, chunk_div, EW.FLOOR_DIV)
    same_chunk = g.binary(q_chunk, k_chunk, EW.EQUAL)
    chunk_mask = g.binary(full_mask, same_chunk, EW.AND)

    active_rows = g.binary(g.reshape(key_positions, (1, 1, 1, -1, 1)), valid, EW.LESS)
    return full_mask, chunk_mask, active_rows


def _gqa_attention(
    g: Graph,
    tcfg: TextConfig,
    query: trt.ITensor,
    keys: trt.ITensor,
    values: trt.ITensor,
    mask: trt.ITensor,
    active_rows: trt.ITensor,
) -> trt.ITensor:
    kv_heads = tcfg.num_key_value_heads
    head_dim = tcfg.head_dim
    groups = tcfg.num_attention_heads // kv_heads
    zero = g.scalar(0.0, 5, query.dtype)
    keys = g.net.add_select(
        active_rows, g.reshape(keys, (1, kv_heads, 1, -1, head_dim)), zero
    ).get_output(0)
    values = g.net.add_select(
        active_rows, g.reshape(values, (1, kv_heads, 1, -1, head_dim)), zero
    ).get_output(0)
    grouped = g.reshape(query, (1, kv_heads, groups, -1, head_dim))
    divisor = math.sqrt(head_dim)
    # Bound both score operands so QK^T reduction over head_dim cannot overflow FP32.
    operand_bound = math.sqrt(float(np.finfo(np.float32).max) / (4.0 * float(head_dim)))
    scaled_q = g.mul(g.cast(grouped, trt.float32), g.scalar(1.0 / divisor, 5, trt.float32))
    scaled_q = g.binary(scaled_q, g.scalar(operand_bound, 5, trt.float32), EW.MIN)
    scaled_q = g.binary(scaled_q, g.scalar(-operand_bound, 5, trt.float32), EW.MAX)
    keys32 = g.cast(keys, trt.float32)
    keys32 = g.binary(keys32, g.scalar(operand_bound, 5, trt.float32), EW.MIN)
    keys32 = g.binary(keys32, g.scalar(-operand_bound, 5, trt.float32), EW.MAX)
    scores = g.matrix(scaled_q, keys32, MATRIX.TRANSPOSE)
    scores = g.net.add_select(mask, scores, g.scalar(_MASKED_SCORE, 5, trt.float32)).get_output(0)
    softmax = g.net.add_softmax(scores)
    softmax.axes = 1 << 4
    vals32 = g.cast(values, trt.float32)
    v_bound = float(np.finfo(np.float32).max) / 4.0
    vals32 = g.binary(vals32, g.scalar(v_bound, 5, trt.float32), EW.MIN)
    vals32 = g.binary(vals32, g.scalar(-v_bound, 5, trt.float32), EW.MAX)
    context = g.matrix(softmax.get_output(0), vals32)
    context = g.reshape(g.cast(context, query.dtype), (1, tcfg.num_attention_heads, -1, head_dim))
    return g.reshape(context, (-1, tcfg.query_width), before=(0, 2, 1, 3))


_BF16_FINITE_MAX = 3.3895313892515355e38


def _clamp_bf16(g: Graph, x32: trt.ITensor) -> trt.ITensor:
    rank = len(x32.shape)
    hi = g.scalar(_BF16_FINITE_MAX, rank, trt.float32)
    lo = g.scalar(-_BF16_FINITE_MAX, rank, trt.float32)
    return g.cast(g.binary(g.binary(x32, hi, EW.MIN), lo, EW.MAX), trt.bfloat16)


def _swiglu_mlp(g: Graph, x: trt.ITensor, prefix: str) -> trt.ITensor:
    gate = g.silu_f32(g.linear(x, f"{prefix}.gate_proj"))
    up = g.cast(g.linear(x, f"{prefix}.up_proj"), trt.float32)
    act = _clamp_bf16(g, g.mul(gate, up))
    return g.linear(act, f"{prefix}.down_proj")


def _moe_block(g: Graph, x: trt.ITensor, prefix: str, tcfg: TextConfig) -> trt.ITensor:
    """Llama 4 top-1 MoE: router score scales input BEFORE gate_up_proj + shared_expert."""
    hidden = tcfg.hidden_size
    experts = tcfg.num_local_experts
    inter = tcfg.intermediate_size

    router_logits = g.cast(g.linear(x, f"{prefix}.router"), trt.float32)
    top = g.net.add_topk(router_logits, trt.TopKOperation.MAX, 1, 1 << 1)
    top_val = top.get_output(0)  # [R, 1] FP32
    top_idx = top.get_output(1)  # [R, 1] INT32
    score = g.cast(g.activation(top_val, trt.ActivationType.SIGMOID), x.dtype)  # [R, 1] BF16

    routed_in = g.reshape(g.mul(x, score), (1, -1, hidden))  # [1, R, H]
    w_gate_up = g.constant(g.weights(f"{prefix}.experts.gate_up_proj"))  # [E, H, 2*I]
    w_down = g.constant(g.weights(f"{prefix}.experts.down_proj"))  # [E, I, H]
    gate_up = g.matrix(routed_in, w_gate_up)  # [E, R, 2*I]

    gu_shape = g.net.add_shape(gate_up).get_output(0)
    rows = g.net.add_slice(gu_shape, (1,), (1,), (1,)).get_output(0)
    half_size = g.concat(
        [
            g.constant(np.array([experts], dtype=np.int64)),
            rows,
            g.constant(np.array([inter], dtype=np.int64)),
        ],
        axis=0,
    )
    gate_slice = g.net.add_slice(gate_up, (0, 0, 0), (1, 1, 1), (1, 1, 1))
    gate_slice.set_input(2, half_size)
    up_slice = g.net.add_slice(gate_up, (0, 0, inter), (1, 1, 1), (1, 1, 1))
    up_slice.set_input(2, half_size)

    activated = _clamp_bf16(
        g, g.mul(g.cast(up_slice.get_output(0), trt.float32), g.silu_f32(gate_slice.get_output(0)))
    )
    down = g.matrix(activated, w_down)  # [E, R, H]
    down_t = g.transpose(down, (1, 0, 2))  # [R, E, H]
    picked = g.net.add_gather(down_t, top_idx, 1)
    picked.num_elementwise_dims = 1
    routed_out = g.reshape(picked.get_output(0), (-1, hidden))
    shared_out = _swiglu_mlp(g, x, f"{prefix}.shared_expert")
    return g.add(shared_out, routed_out)


def _last_row(g: Graph, x: trt.ITensor, width: int) -> trt.ITensor:
    shape = g.net.add_shape(x).get_output(0)
    start = g.sub(shape, g.constant(np.array([1, width], dtype=np.int64)))
    layer = g.net.add_slice(x, (0, 0), (1, width), (1, 1))
    layer.set_input(1, start)
    return layer.get_output(0)


def define_stage(
    g: Graph,
    tcfg: TextConfig,
    start: int,
    end: int,
    capacity: int,
) -> None:
    """Define decoder stage covering layers ``[start, end)`` with in-place KV cache."""
    net = g.net
    hidden = net.add_input("hidden", trt.bfloat16, (-1, tcfg.hidden_size))
    position_id = net.add_input("position_id", trt.int32, (-1,))
    cache_write_indices = net.add_input("cache_write_indices", trt.int32, (1,))
    key_value_lengths = net.add_input("key_value_lengths", trt.int32, (1,))
    key_positions = net.add_input("key_positions", trt.int32, (-1,))

    full_mask, chunk_mask, active_rows = _attention_masks(
        g, position_id, key_value_lengths, key_positions, tcfg.attention_chunk_size
    )

    need_rope = any(tcfg.no_rope_layers[i] == 1 for i in range(start, end))
    need_nope_scale = tcfg.attn_temperature_tuning and any(
        tcfg.no_rope_layers[i] == 0 for i in range(start, end)
    )
    cos_pos = sin_pos = nope_scale_pos = None
    if need_rope:
        cos_np, sin_np = text_rope_tables(tcfg, capacity)
        cos_pos = g.reshape(
            net.add_gather(g.constant(cos_np), position_id, 0).get_output(0),
            (-1, 1, tcfg.head_dim // 2),
        )
        sin_pos = g.reshape(
            net.add_gather(g.constant(sin_np), position_id, 0).get_output(0),
            (-1, 1, tcfg.head_dim // 2),
        )
    if need_nope_scale:
        nope_scale_pos = net.add_gather(
            g.constant(nope_scale_table(tcfg, capacity)), position_id, 0
        ).get_output(0)

    cache_shape = (1, tcfg.num_key_value_heads, capacity, tcfg.head_dim)
    moe_set = set(tcfg.moe_layers)

    for layer_idx in range(start, end):
        p = f"language_model.model.layers.{layer_idx}"
        cache_k = net.add_input(f"cache_k_{layer_idx}", trt.bfloat16, cache_shape)
        cache_v = net.add_input(f"cache_v_{layer_idx}", trt.bfloat16, cache_shape)

        normed = g.rms_norm(hidden, f"{p}.input_layernorm", tcfg.rms_norm_eps)
        q = g.reshape(
            g.linear(normed, f"{p}.self_attn.q_proj"),
            (-1, tcfg.num_attention_heads, tcfg.head_dim),
        )
        k = g.reshape(
            g.linear(normed, f"{p}.self_attn.k_proj"),
            (-1, tcfg.num_key_value_heads, tcfg.head_dim),
        )
        v = g.reshape(
            g.linear(normed, f"{p}.self_attn.v_proj"),
            (1, -1, tcfg.num_key_value_heads, tcfg.head_dim),
            after=(0, 2, 1, 3),
        )

        use_rope = tcfg.no_rope_layers[layer_idx] == 1
        if use_rope:
            assert cos_pos is not None and sin_pos is not None
            q = g.complex_rope(
                q, cos_pos, sin_pos, heads=tcfg.num_attention_heads, head_dim=tcfg.head_dim
            )
            k = g.complex_rope(
                k, cos_pos, sin_pos, heads=tcfg.num_key_value_heads, head_dim=tcfg.head_dim
            )
            if tcfg.use_qk_norm:
                q = g.rms_norm_unweighted(q, tcfg.rms_norm_eps)
                k = g.rms_norm_unweighted(k, tcfg.rms_norm_eps)
        elif tcfg.attn_temperature_tuning:
            assert nope_scale_pos is not None
            q = g.cast(g.mul(g.cast(q, trt.float32), nope_scale_pos), q.dtype)

        q_4d = g.reshape(q, (1, tcfg.num_attention_heads, -1, tcfg.head_dim), before=(1, 0, 2))
        k_4d = g.reshape(k, (1, tcfg.num_key_value_heads, -1, tcfg.head_dim), before=(1, 0, 2))

        update_k = net.add_kv_cache_update(
            cache_k, k_4d, cache_write_indices, trt.KVCacheMode.LINEAR
        )
        update_v = net.add_kv_cache_update(cache_v, v, cache_write_indices, trt.KVCacheMode.LINEAR)
        if update_k is None or update_v is None:
            raise RuntimeError(f"TensorRT failed to add KV cache update for layer {layer_idx}")
        present_k = update_k.get_output(0)
        present_v = update_v.get_output(0)
        g.output(present_k, f"present_k_{layer_idx}")
        g.output(present_v, f"present_v_{layer_idx}")

        keys = _active_rows(g, present_k, key_positions)
        values = _active_rows(g, present_v, key_positions)
        layer_mask = chunk_mask if tcfg.layer_types[layer_idx] == "chunked_attention" else full_mask
        attended = _gqa_attention(g, tcfg, q_4d, keys, values, layer_mask, active_rows)
        hidden = g.add(hidden, g.linear(attended, f"{p}.self_attn.o_proj"))

        normed = g.rms_norm(hidden, f"{p}.post_attention_layernorm", tcfg.rms_norm_eps)
        if layer_idx in moe_set:
            ffn = _moe_block(g, normed, f"{p}.feed_forward", tcfg)
        else:
            ffn = _swiglu_mlp(g, normed, f"{p}.feed_forward")
        hidden = g.add(hidden, ffn)

    if end == tcfg.num_hidden_layers:
        last = _last_row(g, hidden, tcfg.hidden_size)
        last = g.rms_norm(last, "language_model.model.norm", tcfg.rms_norm_eps)
        lm_w = g.cast(g.parameter("language_model.lm_head", 2), trt.float32)
        logits = g.matrix(g.cast(last, trt.float32), lm_w, MATRIX.TRANSPOSE)
        g.output(logits, "logits")
    else:
        g.output(hidden, "next_hidden")


def add_stage_profiles(
    builder: trt.Builder,
    options: trt.IBuilderConfig,
    tcfg: TextConfig,
    capacity: int,
) -> int:
    """Profile 0 prefills ``1..chunk`` rows; profile 1 decodes one row."""
    chunk = min(PREFILL_CHUNK, capacity)
    opt_keys = min(256, capacity)
    for maximum in (chunk, 1):
        profile = builder.create_optimization_profile()
        bounds = {
            "hidden": [
                (1, tcfg.hidden_size),
                (maximum, tcfg.hidden_size),
                (maximum, tcfg.hidden_size),
            ],
            "position_id": [(1,), (maximum,), (maximum,)],
            "key_positions": [(1,), (opt_keys,), (capacity,)],
        }
        for name, shapes in bounds.items():
            profile.set_shape(name, *shapes)
            if [tuple(s) for s in profile.get_shape(name)] != shapes:
                raise RuntimeError(f"Invalid Llama 4 decoder profile for {name}")
        profile.extra_memory_target = 0.0
        if options.add_optimization_profile(profile) < 0:
            raise RuntimeError("TensorRT rejected Llama 4 decoder optimization profile")
    return chunk

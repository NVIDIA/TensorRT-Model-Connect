# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Chunked Qwen3.5-9B language-model text encoder for MOSS-Image.

Evaluates unpadded prompt chunks of ``S <= 64`` tokens with exact Gated DeltaNet
recurrence in FP32 and causal GQA full attention (with 25% partial RoPE and
output gating) in BF16/FP32.
"""

from __future__ import annotations

import numpy as np
import tensorrt as trt

from .checkpoint import (
    MAX_TEXT_LENGTH,
    TEXT_CHUNK_SIZE,
    TEXT_FULL_LAYERS,
    TEXT_GDN_CONV_DIM,
    TEXT_GDN_CONV_KERNEL,
    TEXT_GDN_HEAD_DIM,
    TEXT_GDN_KEY_HEADS,
    TEXT_GDN_VALUE_DIM,
    TEXT_GDN_VALUE_HEADS,
    TEXT_HEAD_DIM,
    TEXT_LAYER_TYPES,
    TEXT_LAYERS,
    TEXT_LINEAR_LAYERS,
    TEXT_MLP_DIM,
    TEXT_NUM_HEADS,
    TEXT_NUM_KV_HEADS,
    TEXT_RMS_EPS,
    TEXT_ROTARY_DIM,
    TEXT_VOCAB_SIZE,
    TEXT_WIDTH,
)
from .deltanet_rows import add_chunked_delta_rule, add_short_conv_rows

_KV_WIDTH = TEXT_NUM_KV_HEADS * TEXT_HEAD_DIM
_QK_GDN_DIM = TEXT_GDN_KEY_HEADS * TEXT_GDN_HEAD_DIM
_ROTARY_HALF = TEXT_ROTARY_DIM // 2
_OPT_CHUNK = 32


def _mlp(g, x: trt.ITensor, weights, prefix: str) -> trt.ITensor:
    gate = g.project(x, weights, f"{prefix}.mlp.gate_proj", TEXT_MLP_DIM)
    up = g.project(x, weights, f"{prefix}.mlp.up_proj", TEXT_MLP_DIM)
    return g.project(g.mul(g.silu(gate), up), weights, f"{prefix}.mlp.down_proj", TEXT_WIDTH)


def _apply_partial_rope(
    g,
    tensor: trt.ITensor,
    cos_full: trt.ITensor,
    sin_full: trt.ITensor,
    rows: trt.ITensor,
    heads: int,
) -> trt.ITensor:
    rot = g.cast(g.dynamic_slice(tensor, (0, 0, 0), (rows, heads, TEXT_ROTARY_DIM)), trt.float32)
    tail = g.dynamic_slice(
        tensor, (0, 0, TEXT_ROTARY_DIM), (rows, heads, TEXT_HEAD_DIM - TEXT_ROTARY_DIM)
    )
    first = g.dynamic_slice(rot, (0, 0, 0), (rows, heads, _ROTARY_HALF))
    second = g.dynamic_slice(rot, (0, 0, _ROTARY_HALF), (rows, heads, _ROTARY_HALF))
    rotated_half = g.concat((g.unary(second, trt.UnaryOperation.NEG), first), axis=2)
    rotated = g.cast(g.add(g.mul(rot, cos_full), g.mul(rotated_half, sin_full)), tensor.dtype)
    return g.concat((rotated, tail), axis=2)


def _linear_attention_layer(
    g,
    x: trt.ITensor,
    conv_state_in: trt.ITensor,
    ssm_state_in: trt.ITensor,
    weights,
    prefix: str,
) -> tuple[trt.ITensor, trt.ITensor, trt.ITensor]:
    normed = g.norm(x, weights, f"{prefix}.input_layernorm", TEXT_RMS_EPS, offset=True)
    attn = f"{prefix}.linear_attn"
    qkv = g.project(normed, weights, f"{attn}.in_proj_qkv", TEXT_GDN_CONV_DIM)
    z = g.project(normed, weights, f"{attn}.in_proj_z", TEXT_GDN_VALUE_DIM)
    a_raw = g.project(normed, weights, f"{attn}.in_proj_a", TEXT_GDN_VALUE_HEADS)
    b_raw = g.project(normed, weights, f"{attn}.in_proj_b", TEXT_GDN_VALUE_HEADS)

    conv_w = weights.get(
        f"{attn}.conv1d.weight", (TEXT_GDN_CONV_DIM, 1, TEXT_GDN_CONV_KERNEL)
    ).reshape(TEXT_GDN_CONV_DIM, TEXT_GDN_CONV_KERNEL)
    conv_rows, present_conv = add_short_conv_rows(
        g,
        inputs=qkv,
        conv_state=conv_state_in,
        weight=g.constant(conv_w, trt.float32),
        channels=TEXT_GDN_CONV_DIM,
        kernel=TEXT_GDN_CONV_KERNEL,
    )
    activated = g.silu(conv_rows)
    rows = g.dim_size(activated, 0)
    q_raw = g.dynamic_slice(activated, (0, 0), (rows, _QK_GDN_DIM))
    k_raw = g.dynamic_slice(activated, (0, _QK_GDN_DIM), (rows, _QK_GDN_DIM))
    v_raw = g.dynamic_slice(activated, (0, 2 * _QK_GDN_DIM), (rows, TEXT_GDN_VALUE_DIM))

    q_norm = g.l2_norm_fp32(g.reshape(q_raw, (-1, TEXT_GDN_KEY_HEADS, TEXT_GDN_HEAD_DIM)), eps=1e-6)
    k_norm = g.l2_norm_fp32(g.reshape(k_raw, (-1, TEXT_GDN_KEY_HEADS, TEXT_GDN_HEAD_DIM)), eps=1e-6)
    repeat = TEXT_GDN_VALUE_HEADS // TEXT_GDN_KEY_HEADS
    tile = g.constant(np.ones((1, 1, repeat, 1), dtype=np.float32), trt.float32)

    def expand_heads(tensor: trt.ITensor) -> trt.ITensor:
        tiled = g.mul(g.reshape(tensor, (-1, TEXT_GDN_KEY_HEADS, 1, TEXT_GDN_HEAD_DIM)), tile)
        return g.transpose(
            g.reshape(tiled, (-1, TEXT_GDN_VALUE_HEADS, TEXT_GDN_HEAD_DIM)), (1, 0, 2)
        )

    q_heads = g.mul(
        expand_heads(q_norm),
        g.constant(np.array([[[TEXT_GDN_HEAD_DIM**-0.5]]], dtype=np.float32), trt.float32),
    )
    k_heads = expand_heads(k_norm)
    v_heads = g.transpose(
        g.reshape(g.cast(v_raw, trt.float32), (-1, TEXT_GDN_VALUE_HEADS, TEXT_GDN_HEAD_DIM)),
        (1, 0, 2),
    )

    a_log = np.asarray(weights.get(f"{attn}.A_log", (TEXT_GDN_VALUE_HEADS,)), dtype=np.float32)
    neg_exp_a = g.constant((-np.exp(a_log)).reshape(1, TEXT_GDN_VALUE_HEADS), trt.float32)
    dt_bias = g.constant(
        np.asarray(
            weights.get(f"{attn}.dt_bias", (TEXT_GDN_VALUE_HEADS,)), dtype=np.float32
        ).reshape(1, TEXT_GDN_VALUE_HEADS),
        trt.float32,
    )
    decay = g.transpose(
        g.mul(neg_exp_a, g.softplus_fp32(g.add(g.cast(a_raw, trt.float32), dt_bias))), (1, 0)
    )
    beta = g.transpose(g.activation(g.cast(b_raw, trt.float32), trt.ActivationType.SIGMOID), (1, 0))

    out_heads, present_ssm = add_chunked_delta_rule(
        g,
        q=q_heads,
        k=k_heads,
        v=v_heads,
        decay_g=decay,
        beta=beta,
        state=ssm_state_in,
        num_heads=TEXT_GDN_VALUE_HEADS,
    )
    # Match Qwen3_5RMSNormGated: per-head RMSNorm in FP32 with weight (no 1+ offset) * silu(z).
    out_s = g.transpose(out_heads, (1, 0, 2))
    norm_w = np.asarray(weights.get(f"{attn}.norm.weight", (TEXT_GDN_HEAD_DIM,)), dtype=np.float32)
    normed_out = g.rms_norm(out_s, norm_w, TEXT_RMS_EPS, scale_in_float32=True)
    normed_flat = g.reshape(normed_out, (-1, TEXT_GDN_VALUE_DIM))
    z_fp32 = g.cast(z, trt.float32)
    z_silu = g.mul(z_fp32, g.activation(z_fp32, trt.ActivationType.SIGMOID))
    gated = g.cast(g.mul(normed_flat, z_silu), g.dtype)

    x = g.add(x, g.project(gated, weights, f"{attn}.out_proj", TEXT_WIDTH))
    post = g.norm(x, weights, f"{prefix}.post_attention_layernorm", TEXT_RMS_EPS, offset=True)
    return g.add(x, _mlp(g, post, weights, prefix)), present_conv, present_ssm


def _full_attention_layer(
    g,
    x: trt.ITensor,
    cache_k_in: trt.ITensor,
    cache_v_in: trt.ITensor,
    mask_4d: trt.ITensor,
    cos_full: trt.ITensor,
    sin_full: trt.ITensor,
    weights,
    prefix: str,
) -> tuple[trt.ITensor, trt.ITensor, trt.ITensor]:
    normed = g.norm(x, weights, f"{prefix}.input_layernorm", TEXT_RMS_EPS, offset=True)
    attn = f"{prefix}.self_attn"
    qg_weight = weights.get(f"{attn}.q_proj.weight", (2 * TEXT_WIDTH, TEXT_WIDTH)).reshape(
        TEXT_NUM_HEADS, 2, TEXT_HEAD_DIM, TEXT_WIDTH
    )
    q_weight = np.ascontiguousarray(qg_weight[:, 0, :, :].reshape(TEXT_WIDTH, TEXT_WIDTH))
    gate_weight = np.ascontiguousarray(qg_weight[:, 1, :, :].reshape(TEXT_WIDTH, TEXT_WIDTH))

    q = g.reshape(g.linear(normed, q_weight), (-1, TEXT_NUM_HEADS, TEXT_HEAD_DIM))
    gate = g.linear(normed, gate_weight)
    k = g.reshape(
        g.project(normed, weights, f"{attn}.k_proj", _KV_WIDTH),
        (-1, TEXT_NUM_KV_HEADS, TEXT_HEAD_DIM),
    )
    v = g.project(normed, weights, f"{attn}.v_proj", _KV_WIDTH)

    q = g.norm(q, weights, f"{attn}.q_norm", TEXT_RMS_EPS, offset=True)
    k = g.norm(k, weights, f"{attn}.k_norm", TEXT_RMS_EPS, offset=True)

    rows = g.dim_size(normed, 0)
    q = _apply_partial_rope(g, q, cos_full, sin_full, rows, TEXT_NUM_HEADS)
    k = _apply_partial_rope(g, k, cos_full, sin_full, rows, TEXT_NUM_KV_HEADS)

    present_k = g.reshape(k, (-1, _KV_WIDTH))
    present_v = v
    all_k = g.concat((g.cast(cache_k_in, g.dtype), present_k), axis=0)
    all_v = g.concat((g.cast(cache_v_in, g.dtype), present_v), axis=0)

    groups = TEXT_NUM_HEADS // TEXT_NUM_KV_HEADS
    q_4d = g.transpose(g.reshape(q, (-1, TEXT_NUM_KV_HEADS, groups, TEXT_HEAD_DIM)), (1, 2, 0, 3))
    k_4d = g.transpose(g.reshape(all_k, (-1, TEXT_NUM_KV_HEADS, 1, TEXT_HEAD_DIM)), (1, 2, 0, 3))
    v_4d = g.transpose(g.reshape(all_v, (-1, TEXT_NUM_KV_HEADS, 1, TEXT_HEAD_DIM)), (1, 2, 0, 3))
    context = g.attention(q_4d, k_4d, v_4d, bias=mask_4d)
    context_flat = g.reshape(g.transpose(g.cast(context, g.dtype), (2, 0, 1, 3)), (-1, TEXT_WIDTH))

    gate_sig = g.cast(g.activation(g.cast(gate, trt.float32), trt.ActivationType.SIGMOID), g.dtype)
    gated = g.mul(context_flat, gate_sig)
    x = g.add(x, g.project(gated, weights, f"{attn}.o_proj", TEXT_WIDTH))
    post = g.norm(x, weights, f"{prefix}.post_attention_layernorm", TEXT_RMS_EPS, offset=True)
    return g.add(x, _mlp(g, post, weights, prefix)), present_k, present_v


def build_text_encoder(g, weights, builder: trt.Builder, config: trt.IBuilderConfig) -> None:
    profile = builder.create_optimization_profile()
    input_ids = g.network.add_input("input_ids", trt.int32, (-1,))
    cos_half = g.network.add_input("cos_half", trt.float32, (-1, _ROTARY_HALF))
    sin_half = g.network.add_input("sin_half", trt.float32, (-1, _ROTARY_HALF))
    attention_mask = g.network.add_input("attention_mask", trt.float32, (-1, -1))
    profile.set_shape("input_ids", (1,), (_OPT_CHUNK,), (TEXT_CHUNK_SIZE,))
    profile.set_shape(
        "cos_half", (1, _ROTARY_HALF), (_OPT_CHUNK, _ROTARY_HALF), (TEXT_CHUNK_SIZE, _ROTARY_HALF)
    )
    profile.set_shape(
        "sin_half", (1, _ROTARY_HALF), (_OPT_CHUNK, _ROTARY_HALF), (TEXT_CHUNK_SIZE, _ROTARY_HALF)
    )
    profile.set_shape(
        "attention_mask",
        (1, 2),
        (_OPT_CHUNK, _OPT_CHUNK + 1),
        (TEXT_CHUNK_SIZE, MAX_TEXT_LENGTH + TEXT_CHUNK_SIZE),
    )

    conv_inputs = [
        g.network.add_input(
            f"conv_state_{j}", trt.float32, (TEXT_GDN_CONV_DIM, TEXT_GDN_CONV_KERNEL)
        )
        for j in range(TEXT_LINEAR_LAYERS)
    ]
    ssm_inputs = [
        g.network.add_input(
            f"ssm_state_{j}",
            trt.float32,
            (TEXT_GDN_VALUE_HEADS, TEXT_GDN_HEAD_DIM, TEXT_GDN_HEAD_DIM),
        )
        for j in range(TEXT_LINEAR_LAYERS)
    ]
    cache_k_inputs = []
    cache_v_inputs = []
    for k in range(TEXT_FULL_LAYERS):
        ck = g.network.add_input(f"cache_k_{k}", trt.float32, (-1, _KV_WIDTH))
        cv = g.network.add_input(f"cache_v_{k}", trt.float32, (-1, _KV_WIDTH))
        profile.set_shape(
            f"cache_k_{k}", (1, _KV_WIDTH), (1, _KV_WIDTH), (MAX_TEXT_LENGTH, _KV_WIDTH)
        )
        profile.set_shape(
            f"cache_v_{k}", (1, _KV_WIDTH), (1, _KV_WIDTH), (MAX_TEXT_LENGTH, _KV_WIDTH)
        )
        cache_k_inputs.append(ck)
        cache_v_inputs.append(cv)
    config.add_optimization_profile(profile)

    embed_table = g.constant(
        weights.get("language_model.embed_tokens.weight", (TEXT_VOCAB_SIZE, TEXT_WIDTH)), g.dtype
    )
    x = g.network.add_gather(embed_table, input_ids, 0).get_output(0)

    cos_full = g.reshape(g.concat((cos_half, cos_half), axis=1), (-1, 1, TEXT_ROTARY_DIM))
    sin_full = g.reshape(g.concat((sin_half, sin_half), axis=1), (-1, 1, TEXT_ROTARY_DIM))

    mask_shape = g.shape_concat(
        (1, 1, g.dim_size(attention_mask, 0), g.dim_size(attention_mask, 1))
    )
    mask_shuffle = g.network.add_shuffle(attention_mask)
    mask_shuffle.set_input(1, mask_shape)
    mask_4d = mask_shuffle.get_output(0)

    linear_idx = 0
    full_idx = 0
    for layer_idx in range(TEXT_LAYERS):
        prefix = f"language_model.layers.{layer_idx}"
        if TEXT_LAYER_TYPES[layer_idx] == "linear_attention":
            x, present_conv, present_ssm = _linear_attention_layer(
                g, x, conv_inputs[linear_idx], ssm_inputs[linear_idx], weights, prefix
            )
            g.output(present_conv, f"present_conv_{linear_idx}")
            g.output(present_ssm, f"present_ssm_{linear_idx}")
            linear_idx += 1
        else:
            x, present_k, present_v = _full_attention_layer(
                g,
                x,
                cache_k_inputs[full_idx],
                cache_v_inputs[full_idx],
                mask_4d,
                cos_full,
                sin_full,
                weights,
                prefix,
            )
            g.output(present_k, f"present_k_{full_idx}")
            g.output(present_v, f"present_v_{full_idx}")
            full_idx += 1

    x = g.norm(x, weights, "language_model.norm", TEXT_RMS_EPS, offset=True)
    g.output(x, "hidden_states")

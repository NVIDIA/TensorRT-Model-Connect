# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unified prefill + decode TensorRT engine for GLM-Image's AR language model.

Matches ``transformers.GlmImageForConditionalGeneration`` (text-to-image AR stage):
- 40 decoder layers with 4 RMSNorms per layer (pre-attn, post-attn, pre-mlp, post-mlp),
  attention Q/K/V biases, no O bias, GQA (32 Q heads / 2 KV heads, head_dim=128),
  split-half partial M-RoPE (rotary_dim=64, pass_dim=64), SwiGLU MLP, final RMSNorm,
  and ``lm_head`` projecting to ``vision_vocab_size`` (16512).
- One unified engine serves both prefill (``S = prompt_len``, ``P = 1`` masked dummy row)
  and single-token decode (``S = 1``, ``P = cache_len``), halving device memory vs two plans.
"""

from __future__ import annotations

from pathlib import Path
from typing import BinaryIO

import numpy as np
import tensorrt as trt

from . import trt_ops
from .config import ArTextConfig
from .trt_ops import DTYPES, FP32, Graph
from .weights import load_safetensors, take

_PREFIX = "model.language_model"


def expected_ar_tensors(config: ArTextConfig) -> dict[str, tuple[int, ...]]:
    """Exact tensor names and shapes required from vision_language_encoder for T2I."""
    h = config.hidden_size
    inter = config.intermediate_size
    q_dim = config.num_attention_heads * config.head_dim
    kv_dim = config.num_key_value_heads * config.head_dim
    expected: dict[str, tuple[int, ...]] = {
        f"{_PREFIX}.embed_tokens.weight": (config.vocab_size, h),
        f"{_PREFIX}.norm.weight": (h,),
        "lm_head.weight": (config.vision_vocab_size, h),
    }
    for i in range(config.num_hidden_layers):
        p = f"{_PREFIX}.layers.{i}"
        expected[f"{p}.input_layernorm.weight"] = (h,)
        expected[f"{p}.post_self_attn_layernorm.weight"] = (h,)
        expected[f"{p}.post_attention_layernorm.weight"] = (h,)
        expected[f"{p}.post_mlp_layernorm.weight"] = (h,)
        expected[f"{p}.self_attn.q_proj.weight"] = (q_dim, h)
        expected[f"{p}.self_attn.q_proj.bias"] = (q_dim,)
        expected[f"{p}.self_attn.k_proj.weight"] = (kv_dim, h)
        expected[f"{p}.self_attn.k_proj.bias"] = (kv_dim,)
        expected[f"{p}.self_attn.v_proj.weight"] = (kv_dim, h)
        expected[f"{p}.self_attn.v_proj.bias"] = (kv_dim,)
        expected[f"{p}.self_attn.o_proj.weight"] = (h, q_dim)
        expected[f"{p}.mlp.gate_up_proj.weight"] = (2 * inter, h)
        expected[f"{p}.mlp.down_proj.weight"] = (h, inter)
    return expected


def load_ar_weights(vlm_dir: Path, config: ArTextConfig) -> dict[str, np.ndarray]:
    return load_safetensors(vlm_dir, expected=expected_ar_tensors(config))


def _apply_partial_split_half_rope(
    graph: Graph,
    tensor: trt.ITensor,
    cos: trt.ITensor,
    sin: trt.ITensor,
    *,
    rotary_dim: int,
    head_dim: int,
) -> trt.ITensor:
    """Apply split-half rotary embedding in FP32 to ``[S, heads, head_dim]``.

    ``cos`` and ``sin`` have shape ``[S, 1, rotary_dim // 2]`` in FP32.
    Matches ``transformers.models.glm_image.modeling_glm_image.apply_rotary_pos_emb``.
    """
    half = rotary_dim // 2
    wide = trt_ops.cast(graph, tensor, FP32)
    idx_first = trt_ops.indices(graph, np.arange(0, half, dtype=np.int32))
    idx_second = trt_ops.indices(graph, np.arange(half, rotary_dim, dtype=np.int32))
    x1 = trt_ops.gather(graph, wide, idx_first, 2)
    x2 = trt_ops.gather(graph, wide, idx_second, 2)
    out1 = trt_ops.sub(graph, trt_ops.mul(graph, x1, cos), trt_ops.mul(graph, x2, sin))
    out2 = trt_ops.add(graph, trt_ops.mul(graph, x2, cos), trt_ops.mul(graph, x1, sin))
    parts = [out1, out2]
    if rotary_dim < head_dim:
        idx_pass = trt_ops.indices(graph, np.arange(rotary_dim, head_dim, dtype=np.int32))
        parts.append(trt_ops.gather(graph, wide, idx_pass, 2))
    return trt_ops.cast(graph, trt_ops.concat(graph, parts, 2), tensor.dtype)


def _decoder_layer(
    graph: Graph,
    x: trt.ITensor,
    layer_idx: int,
    weights: dict[str, np.ndarray],
    config: ArTextConfig,
    cos: trt.ITensor,
    sin: trt.ITensor,
    attn_mask: trt.ITensor,
) -> trt.ITensor:
    p = f"{_PREFIX}.layers.{layer_idx}"
    h_dim = config.hidden_size
    inter = config.intermediate_size
    heads = config.num_attention_heads
    kv_heads = config.num_key_value_heads
    head_dim = config.head_dim
    rotary_dim = config.rotary_dim
    eps = config.rms_norm_eps

    h = trt_ops.rms_norm(graph, x, take(weights, f"{p}.input_layernorm.weight", (h_dim,)), eps)
    q = trt_ops.linear(
        graph,
        h,
        take(weights, f"{p}.self_attn.q_proj.weight", (heads * head_dim, h_dim)),
        take(weights, f"{p}.self_attn.q_proj.bias", (heads * head_dim,)),
    )
    k = trt_ops.linear(
        graph,
        h,
        take(weights, f"{p}.self_attn.k_proj.weight", (kv_heads * head_dim, h_dim)),
        take(weights, f"{p}.self_attn.k_proj.bias", (kv_heads * head_dim,)),
    )
    v = trt_ops.linear(
        graph,
        h,
        take(weights, f"{p}.self_attn.v_proj.weight", (kv_heads * head_dim, h_dim)),
        take(weights, f"{p}.self_attn.v_proj.bias", (kv_heads * head_dim,)),
    )
    q = trt_ops.reshape(graph, q, (0, heads, head_dim))
    k = trt_ops.reshape(graph, k, (0, kv_heads, head_dim))
    v = trt_ops.reshape(graph, v, (0, kv_heads, head_dim))

    q = _apply_partial_split_half_rope(graph, q, cos, sin, rotary_dim=rotary_dim, head_dim=head_dim)
    k = _apply_partial_split_half_rope(graph, k, cos, sin, rotary_dim=rotary_dim, head_dim=head_dim)

    k.name = f"present_key_{layer_idx}"
    v.name = f"present_value_{layer_idx}"
    graph.network.mark_output(k)
    graph.network.mark_output(v)

    past_k = graph.network.add_input(
        f"past_key_{layer_idx}", graph.compute, (-1, kv_heads, head_dim)
    )
    past_v = graph.network.add_input(
        f"past_value_{layer_idx}", graph.compute, (-1, kv_heads, head_dim)
    )
    k_all = trt_ops.concat(graph, [past_k, k], 0)
    v_all = trt_ops.concat(graph, [past_v, v], 0)

    def heads_first(t: trt.ITensor, n_heads: int) -> trt.ITensor:
        return trt_ops.reshape(graph, t, (1, -1, n_heads, head_dim), second_transpose=(0, 2, 1, 3))

    groups = heads // kv_heads
    context = trt_ops.attention(
        graph,
        heads_first(q, heads),
        trt_ops.repeat_heads(graph, heads_first(k_all, kv_heads), groups),
        trt_ops.repeat_heads(graph, heads_first(v_all, kv_heads), groups),
        causal=False,
        mask=attn_mask,
    )
    context = trt_ops.reshape(graph, context, (-1, heads * head_dim), first_transpose=(0, 2, 1, 3))
    attended = trt_ops.linear(
        graph, context, take(weights, f"{p}.self_attn.o_proj.weight", (h_dim, heads * head_dim))
    )
    attended = trt_ops.rms_norm(
        graph, attended, take(weights, f"{p}.post_self_attn_layernorm.weight", (h_dim,)), eps
    )
    x = trt_ops.add(graph, x, attended)

    h = trt_ops.rms_norm(
        graph, x, take(weights, f"{p}.post_attention_layernorm.weight", (h_dim,)), eps
    )
    gate_up = take(weights, f"{p}.mlp.gate_up_proj.weight", (2 * inter, h_dim))
    gate = trt_ops.linear(graph, h, gate_up[:inter])
    up = trt_ops.linear(graph, h, gate_up[inter:])
    mlp = trt_ops.linear(
        graph,
        trt_ops.mul(graph, trt_ops.silu(graph, gate), up),
        take(weights, f"{p}.mlp.down_proj.weight", (h_dim, inter)),
    )
    mlp = trt_ops.rms_norm(
        graph, mlp, take(weights, f"{p}.post_mlp_layernorm.weight", (h_dim,)), eps
    )
    return trt_ops.add(graph, x, mlp)


def build_ar_decoder_plan(
    config: ArTextConfig,
    weights: dict[str, np.ndarray],
    destination: BinaryIO,
    *,
    precision: str,
    max_seq_len: int,
    verbose: bool,
) -> None:
    """Build and stream the unified AR prefill+decode plan to ``destination``."""
    compute = DTYPES[precision]
    half = config.rotary_dim // 2
    graph = trt_ops.create_graph(verbose=verbose, compute=compute)

    embeds = graph.network.add_input("inputs_embeds", FP32, (-1, config.hidden_size))
    cos = graph.network.add_input("rotary_cos", FP32, (-1, half))
    sin = graph.network.add_input("rotary_sin", FP32, (-1, half))
    attn_mask = graph.network.add_input("attn_mask", FP32, (1, 1, -1, -1))

    cos3 = trt_ops.reshape(graph, cos, (0, 1, half))
    sin3 = trt_ops.reshape(graph, sin, (0, 1, half))
    x = trt_ops.cast(graph, embeds, compute)
    for layer_idx in range(config.num_hidden_layers):
        x = _decoder_layer(graph, x, layer_idx, weights, config, cos3, sin3, attn_mask)

    last = trt_ops.last_row(graph, x)
    last = trt_ops.rms_norm(
        graph,
        last,
        take(weights, f"{_PREFIX}.norm.weight", (config.hidden_size,)),
        config.rms_norm_eps,
    )
    logits = trt_ops.cast(
        graph,
        trt_ops.linear(
            graph,
            last,
            take(weights, "lm_head.weight", (config.vision_vocab_size, config.hidden_size)),
        ),
        FP32,
    )
    logits.name = "logits"
    graph.network.mark_output(logits)

    opt_past = min(512, max(1, max_seq_len - 1))
    profile: dict[str, tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]] = {
        "inputs_embeds": (
            (1, config.hidden_size),
            (1, config.hidden_size),
            (max_seq_len, config.hidden_size),
        ),
        "rotary_cos": ((1, half), (1, half), (max_seq_len, half)),
        "rotary_sin": ((1, half), (1, half), (max_seq_len, half)),
        "attn_mask": (
            (1, 1, 1, 2),
            (1, 1, 1, opt_past + 1),
            (1, 1, max_seq_len, 2 * max_seq_len),
        ),
    }
    kv_shape = (config.num_key_value_heads, config.head_dim)
    for layer_idx in range(config.num_hidden_layers):
        for kind in ("key", "value"):
            profile[f"past_{kind}_{layer_idx}"] = (
                (1, *kv_shape),
                (opt_past, *kv_shape),
                (max_seq_len, *kv_shape),
            )
    trt_ops.add_profile(graph, profile)
    trt_ops.write_plan(graph, "ar_decoder", destination)

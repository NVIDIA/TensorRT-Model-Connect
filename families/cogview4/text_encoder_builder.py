# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""TensorRT engine for CogView4's ``GlmModel`` text encoder (``hidden_states[-2]``).

Matches ``transformers.GlmModel(output_hidden_states=True).hidden_states[-2]``:
- Host-gathered ``embed_tokens`` table (stored in ``text_embeddings.bin``).
- ``num_hidden_layers - 1`` causal GQA decoder layers with interleaved partial RoPE,
  scale-guarded FP32 RMSNorm, and FP32-gated SwiGLU MLP.
- All ``num_hidden_layers`` layers and ``norm.weight`` are validated in safetensors
  headers before loading, while only the ``num_hidden_layers - 1`` layers contributing
  to ``hidden_states[-2]`` are loaded and compiled into ``text_encoder.plan``.
"""

from __future__ import annotations

from pathlib import Path
from typing import BinaryIO

import numpy as np
import tensorrt as trt

from . import trt_ops
from .config import TextEncoderConfig
from .positions import compute_glm_rope_tables
from .trt_ops import DTYPES, FP32, Graph
from .weights import load_safetensors, take


def expected_text_encoder_tensors(config: TextEncoderConfig) -> dict[str, tuple[int, ...]]:
    h = config.hidden_size
    inter = config.intermediate_size
    q_dim = config.num_attention_heads * config.head_dim
    kv_dim = config.num_key_value_heads * config.head_dim

    expected: dict[str, tuple[int, ...]] = {
        "embed_tokens.weight": (config.vocab_size, h),
        "norm.weight": (h,),
    }
    for i in range(config.num_hidden_layers):
        p = f"layers.{i}"
        expected[f"{p}.input_layernorm.weight"] = (h,)
        expected[f"{p}.post_attention_layernorm.weight"] = (h,)
        expected[f"{p}.self_attn.q_proj.weight"] = (q_dim, h)
        expected[f"{p}.self_attn.k_proj.weight"] = (kv_dim, h)
        expected[f"{p}.self_attn.v_proj.weight"] = (kv_dim, h)
        if config.attention_bias:
            expected[f"{p}.self_attn.q_proj.bias"] = (q_dim,)
            expected[f"{p}.self_attn.k_proj.bias"] = (kv_dim,)
            expected[f"{p}.self_attn.v_proj.bias"] = (kv_dim,)
        expected[f"{p}.self_attn.o_proj.weight"] = (h, q_dim)
        expected[f"{p}.mlp.gate_up_proj.weight"] = (2 * inter, h)
        expected[f"{p}.mlp.down_proj.weight"] = (h, inter)
    return expected


def active_text_encoder_tensor_names(config: TextEncoderConfig) -> set[str]:
    names = {"embed_tokens.weight"}
    for i in range(config.active_layers):
        p = f"layers.{i}"
        names.update(
            {
                f"{p}.input_layernorm.weight",
                f"{p}.post_attention_layernorm.weight",
                f"{p}.self_attn.q_proj.weight",
                f"{p}.self_attn.k_proj.weight",
                f"{p}.self_attn.v_proj.weight",
                f"{p}.self_attn.o_proj.weight",
                f"{p}.mlp.gate_up_proj.weight",
                f"{p}.mlp.down_proj.weight",
            }
        )
        if config.attention_bias:
            names.update(
                {
                    f"{p}.self_attn.q_proj.bias",
                    f"{p}.self_attn.k_proj.bias",
                    f"{p}.self_attn.v_proj.bias",
                }
            )
    return names


def load_text_encoder_weights(
    text_encoder_dir: Path,
    config: TextEncoderConfig,
    *,
    root_dir: Path | None = None,
) -> dict[str, np.ndarray]:
    return load_safetensors(
        text_encoder_dir,
        expected=expected_text_encoder_tensors(config),
        load_names=active_text_encoder_tensor_names(config),
        root_dir=root_dir,
    )


def _apply_glm_partial_rope(
    graph: Graph,
    qk: trt.ITensor,
    cos_t: trt.ITensor,
    signed_sin_t: trt.ITensor,
    swap_idx_t: trt.ITensor,
    *,
    heads: int,
    seq_len: trt.ITensor,
    head_dim: int,
    rotary_dim: int,
) -> trt.ITensor:
    """Apply interleaved partial RoPE in FP32 to ``qk`` of shape ``[1, heads, S, head_dim]``."""
    one = trt_ops.constant(graph, np.array([1], dtype=np.int64))
    heads_t = trt_ops.constant(graph, np.array([heads], dtype=np.int64))
    rot_t = trt_ops.constant(graph, np.array([rotary_dim], dtype=np.int64))

    if rotary_dim == head_dim:
        rot_part = trt_ops.cast(graph, qk, FP32)
        pass_part = None
    else:
        start_rot = trt_ops.constant(graph, np.zeros((4,), dtype=np.int64))
        size_rot = trt_ops.concat(graph, [one, heads_t, seq_len, rot_t], 0)
        sl_rot = graph.network.add_slice(qk, (0, 0, 0, 0), (1, 1, 1, 1), (1, 1, 1, 1))
        sl_rot.set_input(1, start_rot)
        sl_rot.set_input(2, size_rot)
        rot_part = trt_ops.cast(graph, sl_rot.get_output(0), FP32)

        start_pass = trt_ops.constant(graph, np.array([0, 0, 0, rotary_dim], dtype=np.int64))
        pass_t = trt_ops.constant(graph, np.array([head_dim - rotary_dim], dtype=np.int64))
        size_pass = trt_ops.concat(graph, [one, heads_t, seq_len, pass_t], 0)
        sl_pass = graph.network.add_slice(qk, (0, 0, 0, 0), (1, 1, 1, 1), (1, 1, 1, 1))
        sl_pass.set_input(1, start_pass)
        sl_pass.set_input(2, size_pass)
        pass_part = sl_pass.get_output(0)

    swapped = trt_ops.gather(graph, rot_part, swap_idx_t, 3)
    rotated = trt_ops.add(
        graph, trt_ops.mul(graph, rot_part, cos_t), trt_ops.mul(graph, swapped, signed_sin_t)
    )
    rotated_cast = trt_ops.cast(graph, rotated, qk.dtype)
    if pass_part is None:
        return rotated_cast
    return trt_ops.concat(graph, [rotated_cast, pass_part], 3)


def _slice_gate_up(
    graph: Graph, gate_up: trt.ITensor, seq_len: trt.ITensor, inter_size: int
) -> tuple[trt.ITensor, trt.ITensor]:
    one = trt_ops.constant(graph, np.array([1], dtype=np.int64))
    inter_t = trt_ops.constant(graph, np.array([inter_size], dtype=np.int64))
    size_t = trt_ops.concat(graph, [one, seq_len, inter_t], 0)

    sl_gate = graph.network.add_slice(gate_up, (0, 0, 0), (1, 1, 1), (1, 1, 1))
    sl_gate.set_input(1, trt_ops.constant(graph, np.array([0, 0, 0], dtype=np.int64)))
    sl_gate.set_input(2, size_t)

    sl_up = graph.network.add_slice(gate_up, (0, 0, 0), (1, 1, 1), (1, 1, 1))
    sl_up.set_input(1, trt_ops.constant(graph, np.array([0, 0, inter_size], dtype=np.int64)))
    sl_up.set_input(2, size_t)
    return sl_gate.get_output(0), sl_up.get_output(0)


def _glm_layer(
    graph: Graph,
    hidden: trt.ITensor,
    cos_t: trt.ITensor,
    signed_sin_t: trt.ITensor,
    swap_idx_t: trt.ITensor,
    seq_len: trt.ITensor,
    layer_idx: int,
    weights: dict[str, np.ndarray],
    config: TextEncoderConfig,
) -> trt.ITensor:
    p = f"layers.{layer_idx}"
    h = config.hidden_size
    inter = config.intermediate_size
    heads = config.num_attention_heads
    kv_heads = config.num_key_value_heads
    head_dim = config.head_dim
    rot_dim = config.rotary_dim
    q_dim = heads * head_dim
    kv_dim = kv_heads * head_dim
    groups = heads // kv_heads

    normed = trt_ops.rms_norm(
        graph,
        hidden,
        take(weights, f"{p}.input_layernorm.weight", (h,)),
        config.rms_norm_eps,
    )
    q_bias = (
        take(weights, f"{p}.self_attn.q_proj.bias", (q_dim,)) if config.attention_bias else None
    )
    k_bias = (
        take(weights, f"{p}.self_attn.k_proj.bias", (kv_dim,)) if config.attention_bias else None
    )
    v_bias = (
        take(weights, f"{p}.self_attn.v_proj.bias", (kv_dim,)) if config.attention_bias else None
    )

    q = trt_ops.linear(
        graph, normed, take(weights, f"{p}.self_attn.q_proj.weight", (q_dim, h)), q_bias
    )
    k = trt_ops.linear(
        graph, normed, take(weights, f"{p}.self_attn.k_proj.weight", (kv_dim, h)), k_bias
    )
    v = trt_ops.linear(
        graph, normed, take(weights, f"{p}.self_attn.v_proj.weight", (kv_dim, h)), v_bias
    )

    q = trt_ops.reshape(graph, q, (1, -1, heads, head_dim), second_transpose=(0, 2, 1, 3))
    k = trt_ops.reshape(graph, k, (1, -1, kv_heads, head_dim), second_transpose=(0, 2, 1, 3))
    v = trt_ops.reshape(graph, v, (1, -1, kv_heads, head_dim), second_transpose=(0, 2, 1, 3))

    q = _apply_glm_partial_rope(
        graph,
        q,
        cos_t,
        signed_sin_t,
        swap_idx_t,
        heads=heads,
        seq_len=seq_len,
        head_dim=head_dim,
        rotary_dim=rot_dim,
    )
    k = _apply_glm_partial_rope(
        graph,
        k,
        cos_t,
        signed_sin_t,
        swap_idx_t,
        heads=kv_heads,
        seq_len=seq_len,
        head_dim=head_dim,
        rotary_dim=rot_dim,
    )

    k_rep = trt_ops.repeat_heads(graph, k, groups)
    v_rep = trt_ops.repeat_heads(graph, v, groups)
    attn_out = trt_ops.attention(graph, q, k_rep, v_rep, causal=True)
    attn_out = trt_ops.reshape(graph, attn_out, (1, -1, q_dim), first_transpose=(0, 2, 1, 3))
    attn_proj = trt_ops.linear(
        graph, attn_out, take(weights, f"{p}.self_attn.o_proj.weight", (h, q_dim))
    )
    hidden = trt_ops.residual_add(graph, hidden, attn_proj)

    normed_mlp = trt_ops.rms_norm(
        graph,
        hidden,
        take(weights, f"{p}.post_attention_layernorm.weight", (h,)),
        config.rms_norm_eps,
    )
    gate_up = trt_ops.linear(
        graph, normed_mlp, take(weights, f"{p}.mlp.gate_up_proj.weight", (2 * inter, h))
    )
    gate, up = _slice_gate_up(graph, gate_up, seq_len, inter)
    mlp_act = trt_ops.swiglu_fp32(graph, gate, up)
    mlp_out = trt_ops.linear_fp32(
        graph, mlp_act, take(weights, f"{p}.mlp.down_proj.weight", (h, inter))
    )
    return trt_ops.residual_add(graph, hidden, mlp_out)


def build_text_encoder_plan(
    config: TextEncoderConfig,
    weights: dict[str, np.ndarray],
    destination: BinaryIO,
    *,
    precision: str,
    max_seq_len: int,
    verbose: bool,
) -> None:
    """Build and stream the ``GlmModel`` ``hidden_states[-2]`` engine to ``destination``."""
    compute = DTYPES[precision]
    h = config.hidden_size
    rot_dim = config.rotary_dim

    graph = trt_ops.create_graph(verbose=verbose, compute=compute)
    inputs_embeds = graph.network.add_input("inputs_embeds", FP32, (1, -1, h))
    opt_seq = min(max_seq_len, max(16, min(128, max_seq_len)))
    trt_ops.add_profile(
        graph,
        {"inputs_embeds": ((1, 1, h), (1, opt_seq, h), (1, max_seq_len, h))},
    )

    seq_len = trt_ops.dim_size(graph, inputs_embeds, 1)
    cos_np, sin_np = compute_glm_rope_tables(max_seq_len, rot_dim, config.rope_theta)
    cos_full = trt_ops.constant(graph, cos_np)
    sin_full = trt_ops.constant(graph, sin_np)

    one = trt_ops.constant(graph, np.array([1], dtype=np.int64))
    rot_t = trt_ops.constant(graph, np.array([rot_dim], dtype=np.int64))
    rope_start = trt_ops.constant(graph, np.zeros((4,), dtype=np.int64))
    rope_size = trt_ops.concat(graph, [one, one, seq_len, rot_t], 0)

    sl_cos = graph.network.add_slice(cos_full, (0, 0, 0, 0), (1, 1, 1, 1), (1, 1, 1, 1))
    sl_cos.set_input(1, rope_start)
    sl_cos.set_input(2, rope_size)
    cos_t = sl_cos.get_output(0)

    sl_sin = graph.network.add_slice(sin_full, (0, 0, 0, 0), (1, 1, 1, 1), (1, 1, 1, 1))
    sl_sin.set_input(1, rope_start)
    sl_sin.set_input(2, rope_size)
    signed_sin_t = sl_sin.get_output(0)

    swap_pairs = np.arange(rot_dim, dtype=np.int32).reshape(-1, 2)[:, ::-1].reshape(-1)
    swap_idx_t = trt_ops.indices(graph, swap_pairs)

    hidden = trt_ops.cast(graph, inputs_embeds, compute)
    for layer_idx in range(config.active_layers):
        hidden = _glm_layer(
            graph,
            hidden,
            cos_t,
            signed_sin_t,
            swap_idx_t,
            seq_len,
            layer_idx,
            weights,
            config,
        )

    out = trt_ops.cast(graph, hidden, FP32)
    out.name = "hidden_states"
    graph.network.mark_output(out)
    trt_ops.write_plan(
        graph,
        "text_encoder",
        destination,
        expected_max_out={"hidden_states": (1, max_seq_len, h)},
    )

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""TensorRT builder for the Cohere ASR v2 autoregressive Transformer decoder."""

from __future__ import annotations

import numpy as np
import tensorrt as trt

from .config import PROMPT_LENGTH, ModelSpec
from .trt_ops import (
    BF16,
    FP32,
    I32,
    MASKED_SCORE,
    apply_rope,
    arange_dynamic,
    cast,
    concat,
    constant,
    constant_compute,
    constant_fp32,
    create_graph,
    dimension,
    elementwise,
    linear,
    repeat_kv,
    reshape,
    rms_norm,
    rope_tables,
    scalar_fp32,
    scaled_dot_product_attention,
    select,
    serialize,
    slice_axis_static,
    swiglu_mlp,
    transpose,
)

_DECODER_WORKSPACE_BYTES = 2 << 30


def build_decoder_engine(
    spec: ModelSpec,
    weights: dict[str, np.ndarray],
    *,
    compute: trt.DataType = BF16,
    verbose: bool = False,
    optimization_level: int = 3,
    workspace_bytes: int = _DECODER_WORKSPACE_BYTES,
    quant: object | None = None,
) -> trt.IHostMemory:
    """Build ``decoder.plan`` handling both 6-token prompt prefill and 1-token decode steps.

    ``quant`` (a ``quantization.CohereAsrV2QuantContext``) makes the listed projections FP8.
    """
    dec = spec.decoder
    max_t = spec.max_target_positions
    max_enc = spec.max_enc_frames
    opt_enc = min(126, max_enc)
    kv_groups = dec.num_attention_heads // dec.num_key_value_heads

    graph = create_graph(
        verbose=verbose,
        workspace_bytes=workspace_bytes,
        optimization_level=optimization_level,
        compute=compute,
        quant=quant,
    )

    input_ids = graph.network.add_input("input_ids", I32, (1, -1))
    position_ids = graph.network.add_input("position_ids", I32, (1, -1))
    cross_k = graph.network.add_input(
        "cross_k", compute, (dec.num_hidden_layers, dec.num_attention_heads, -1, dec.head_dim)
    )
    cross_v = graph.network.add_input(
        "cross_v", compute, (dec.num_hidden_layers, dec.num_attention_heads, -1, dec.head_dim)
    )
    enc_length = graph.network.add_input("enc_length", I32, (1,))
    cache_k = graph.network.add_input(
        "cache_k", compute, (max_t, dec.num_hidden_layers, dec.num_key_value_heads, dec.head_dim)
    )
    cache_v = graph.network.add_input(
        "cache_v", compute, (max_t, dec.num_hidden_layers, dec.num_key_value_heads, dec.head_dim)
    )
    past_length = graph.network.add_input("past_length", I32, (1,))

    profile = graph.builder.create_optimization_profile()
    profile.set_shape("input_ids", (1, 1), (1, 1), (1, PROMPT_LENGTH))
    profile.set_shape("position_ids", (1, 1), (1, 1), (1, PROMPT_LENGTH))
    profile.set_shape(
        "cross_k",
        (dec.num_hidden_layers, dec.num_attention_heads, 1, dec.head_dim),
        (dec.num_hidden_layers, dec.num_attention_heads, opt_enc, dec.head_dim),
        (dec.num_hidden_layers, dec.num_attention_heads, max_enc, dec.head_dim),
    )
    profile.set_shape(
        "cross_v",
        (dec.num_hidden_layers, dec.num_attention_heads, 1, dec.head_dim),
        (dec.num_hidden_layers, dec.num_attention_heads, opt_enc, dec.head_dim),
        (dec.num_hidden_layers, dec.num_attention_heads, max_enc, dec.head_dim),
    )
    profile.set_shape("enc_length", (1,), (1,), (1,))
    cache_shape = (max_t, dec.num_hidden_layers, dec.num_key_value_heads, dec.head_dim)
    profile.set_shape("cache_k", cache_shape, cache_shape, cache_shape)
    profile.set_shape("cache_v", cache_shape, cache_shape, cache_shape)
    profile.set_shape("past_length", (1,), (1,), (1,))
    graph.config.add_optimization_profile(profile)

    dp = "transf_decoder._decoder"
    embed_w = weights[f"{dp}.embedding.token_embedding.weight"]
    embed_const = constant_compute(graph, embed_w)
    x = graph.network.add_gather(embed_const, input_ids, axis=0).get_output(0)

    cos_np, sin_np = rope_tables(max_t, dec.head_dim, dec.rope_theta)
    cos = reshape(
        graph,
        graph.network.add_gather(constant_fp32(graph, cos_np), position_ids, axis=0).get_output(0),
        (1, 1, -1, dec.head_dim),
    )
    sin = reshape(
        graph,
        graph.network.add_gather(constant_fp32(graph, sin_np), position_ids, axis=0).get_output(0),
        (1, 1, -1, dec.head_dim),
    )

    # Self-attention mask: [1, 1, S, max_t + S]
    s_dim = dimension(graph, x, 1)
    cur_idx = arange_dynamic(graph, s_dim, PROMPT_LENGTH)
    cur_q = reshape(graph, cur_idx, (1, 1, -1, 1))
    cur_k_idx = reshape(graph, cur_idx, (1, 1, 1, -1))
    cur_keep = elementwise(
        graph,
        trt.ElementWiseOperation.LESS,
        cur_k_idx,
        elementwise(
            graph,
            trt.ElementWiseOperation.SUM,
            cur_q,
            constant(graph, np.ones((1, 1, 1, 1), dtype=np.int32)),
        ),
    )
    cur_mask = select(
        graph, cur_keep, scalar_fp32(graph, 0.0, 4), scalar_fp32(graph, MASKED_SCORE, 4)
    )

    past_idx = constant(graph, np.arange(max_t, dtype=np.int32).reshape(1, 1, 1, max_t))
    past_keep = elementwise(
        graph, trt.ElementWiseOperation.LESS, past_idx, reshape(graph, past_length, (1, 1, 1, 1))
    )
    past_mask_1 = select(
        graph, past_keep, scalar_fp32(graph, 0.0, 4), scalar_fp32(graph, MASKED_SCORE, 4)
    )
    zeros_q = cast(graph, elementwise(graph, trt.ElementWiseOperation.SUB, cur_q, cur_q), FP32)
    past_mask = elementwise(graph, trt.ElementWiseOperation.SUM, past_mask_1, zeros_q)
    self_mask = concat(graph, [past_mask, cur_mask], axis=3)

    # Cross-attention mask: [1, 1, 1, T_enc]
    t_enc_dim = dimension(graph, cross_k, 2)
    enc_idx = reshape(graph, arange_dynamic(graph, t_enc_dim, max_enc), (1, 1, 1, -1))
    cross_keep = elementwise(
        graph, trt.ElementWiseOperation.LESS, enc_idx, reshape(graph, enc_length, (1, 1, 1, 1))
    )
    cross_mask = select(
        graph, cross_keep, scalar_fp32(graph, 0.0, 4), scalar_fp32(graph, MASKED_SCORE, 4)
    )

    new_k_layers: list[trt.ITensor] = []
    new_v_layers: list[trt.ITensor] = []

    for layer_idx in range(dec.num_hidden_layers):
        lp = f"{dp}.layers.{layer_idx}"

        # Causal GQA self-attention with per-head QK RMSNorm before RoPE
        h = rms_norm(graph, x, weights[f"{lp}.self_norm.weight"], dec.rms_norm_eps)
        q = linear(
            graph,
            h,
            weights[f"{lp}.self_attention.q_proj.weight"],
            name=f"{lp}.self_attention.q_proj",
        )
        k = linear(
            graph,
            h,
            weights[f"{lp}.self_attention.k_proj.weight"],
            name=f"{lp}.self_attention.k_proj",
        )
        v = linear(
            graph,
            h,
            weights[f"{lp}.self_attention.v_proj.weight"],
            name=f"{lp}.self_attention.v_proj",
        )
        q = rms_norm(
            graph,
            reshape(graph, q, (1, -1, dec.num_attention_heads, dec.head_dim)),
            weights[f"{lp}.self_attention.q_norm.weight"],
            dec.rms_norm_eps,
        )
        k = rms_norm(
            graph,
            reshape(graph, k, (1, -1, dec.num_key_value_heads, dec.head_dim)),
            weights[f"{lp}.self_attention.k_norm.weight"],
            dec.rms_norm_eps,
        )
        v = reshape(graph, v, (1, -1, dec.num_key_value_heads, dec.head_dim))
        q = apply_rope(graph, transpose(graph, q, (0, 2, 1, 3)), cos, sin, dec.head_dim)
        k = apply_rope(graph, transpose(graph, k, (0, 2, 1, 3)), cos, sin, dec.head_dim)
        v = transpose(graph, v, (0, 2, 1, 3))

        # Save new step K/V in [S, 1, KV_heads, head_dim] for time-major cache update
        new_k_layers.append(transpose(graph, k, (2, 0, 1, 3)))
        new_v_layers.append(transpose(graph, v, (2, 0, 1, 3)))

        past_k = transpose(
            graph, slice_axis_static(graph, cache_k, axis=1, start=layer_idx, size=1), (1, 2, 0, 3)
        )
        past_v = transpose(
            graph, slice_axis_static(graph, cache_v, axis=1, start=layer_idx, size=1), (1, 2, 0, 3)
        )
        all_k = repeat_kv(
            graph,
            concat(graph, [past_k, k], axis=2),
            dec.num_key_value_heads,
            kv_groups,
            dec.head_dim,
        )
        all_v = repeat_kv(
            graph,
            concat(graph, [past_v, v], axis=2),
            dec.num_key_value_heads,
            kv_groups,
            dec.head_dim,
        )

        attn = scaled_dot_product_attention(graph, q, all_k, all_v, self_mask, dec.head_dim)
        attn = reshape(graph, transpose(graph, attn, (0, 2, 1, 3)), (1, -1, dec.hidden_size))
        attn = linear(
            graph,
            attn,
            weights[f"{lp}.self_attention.o_proj.weight"],
            name=f"{lp}.self_attention.o_proj",
        )
        x = elementwise(graph, trt.ElementWiseOperation.SUM, x, attn)

        # Multi-head cross-attention over precomputed encoder K/V
        h = rms_norm(graph, x, weights[f"{lp}.cross_norm.weight"], dec.rms_norm_eps)
        cq = linear(
            graph,
            h,
            weights[f"{lp}.cross_attention.q_proj.weight"],
            name=f"{lp}.cross_attention.q_proj",
        )
        cq = rms_norm(
            graph,
            reshape(graph, cq, (1, -1, dec.num_attention_heads, dec.head_dim)),
            weights[f"{lp}.cross_attention.q_norm.weight"],
            dec.rms_norm_eps,
        )
        cq = transpose(graph, cq, (0, 2, 1, 3))
        ck = slice_axis_static(graph, cross_k, axis=0, start=layer_idx, size=1)
        cv = slice_axis_static(graph, cross_v, axis=0, start=layer_idx, size=1)
        cross = scaled_dot_product_attention(graph, cq, ck, cv, cross_mask, dec.head_dim)
        cross = reshape(graph, transpose(graph, cross, (0, 2, 1, 3)), (1, -1, dec.hidden_size))
        cross = linear(
            graph,
            cross,
            weights[f"{lp}.cross_attention.o_proj.weight"],
            name=f"{lp}.cross_attention.o_proj",
        )
        x = elementwise(graph, trt.ElementWiseOperation.SUM, x, cross)

        # SwiGLU MLP
        h = rms_norm(graph, x, weights[f"{lp}.ffn_norm.weight"], dec.rms_norm_eps)
        ffn = swiglu_mlp(
            graph,
            h,
            weights[f"{lp}.ffn.gate_proj.weight"],
            weights[f"{lp}.ffn.up_proj.weight"],
            weights[f"{lp}.ffn.down_proj.weight"],
            prefix=f"{lp}.ffn",
        )
        x = elementwise(graph, trt.ElementWiseOperation.SUM, x, ffn)

    x = rms_norm(graph, x, weights[f"{dp}.final_norm.weight"], dec.rms_norm_eps)

    # Last-token hidden state -> tied LM head FP32 logits [1, vocab_size]
    zero = constant(graph, np.array([0], dtype=np.int64))
    last_idx = elementwise(
        graph, trt.ElementWiseOperation.SUB, s_dim, constant(graph, np.array([1], dtype=np.int64))
    )
    last_slice = graph.network.add_slice(
        x, start=(0, 0, 0), shape=(1, 1, dec.hidden_size), stride=(1, 1, 1)
    )
    last_slice.set_input(1, concat(graph, [zero, last_idx, zero], axis=0))
    last_hidden = reshape(graph, last_slice.get_output(0), (1, dec.hidden_size))
    last_hidden_fp32 = cast(graph, last_hidden, FP32)
    embed_fp32 = embed_const if compute == FP32 else cast(graph, embed_const, FP32)
    logits = graph.network.add_matrix_multiply(
        last_hidden_fp32, trt.MatrixOperation.NONE, embed_fp32, trt.MatrixOperation.TRANSPOSE
    ).get_output(0)

    new_k = concat(graph, new_k_layers, axis=1)
    new_v = concat(graph, new_v_layers, axis=1)

    logits.name = "logits"
    new_k.name = "new_k"
    new_v.name = "new_v"
    graph.network.mark_output(logits)
    graph.network.mark_output(new_k)
    graph.network.mark_output(new_v)
    return serialize(graph, "decoder")

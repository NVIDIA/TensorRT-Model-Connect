# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP32 TensorRT engine for GLM-Image's ByT5 glyph text encoder (T5EncoderModel).

Matches ``transformers.T5EncoderModel`` with ``feed_forward_proj="gated-gelu"`` and
``dense_act_fn="gelu_new"``:
- Unscaled self-attention (``Q @ K^T + position_bias``, NO ``1 / sqrt(d_kv)``).
- Bidirectional relative attention bias table in block 0 reused across all layers.
- T5LayerNorm (RMSNorm, ``eps=1e-6``) and gated ``gelu_new`` feed-forward.
"""

from __future__ import annotations

from pathlib import Path
from typing import BinaryIO

import numpy as np
import tensorrt as trt

from . import trt_ops
from .config import ByT5Config
from .trt_ops import FP32, Graph
from .weights import load_safetensors, take


def expected_byt5_tensors(config: ByT5Config) -> dict[str, tuple[int, ...]]:
    d_model = config.d_model
    inner = config.num_heads * config.d_kv
    d_ff = config.d_ff
    expected: dict[str, tuple[int, ...]] = {
        "shared.weight": (config.vocab_size, d_model),
        "encoder.final_layer_norm.weight": (d_model,),
        "encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight": (
            config.relative_attention_num_buckets,
            config.num_heads,
        ),
    }
    for i in range(config.num_layers):
        p = f"encoder.block.{i}"
        expected[f"{p}.layer.0.layer_norm.weight"] = (d_model,)
        expected[f"{p}.layer.0.SelfAttention.q.weight"] = (inner, d_model)
        expected[f"{p}.layer.0.SelfAttention.k.weight"] = (inner, d_model)
        expected[f"{p}.layer.0.SelfAttention.v.weight"] = (inner, d_model)
        expected[f"{p}.layer.0.SelfAttention.o.weight"] = (d_model, inner)
        expected[f"{p}.layer.1.layer_norm.weight"] = (d_model,)
        expected[f"{p}.layer.1.DenseReluDense.wi_0.weight"] = (d_ff, d_model)
        expected[f"{p}.layer.1.DenseReluDense.wi_1.weight"] = (d_ff, d_model)
        expected[f"{p}.layer.1.DenseReluDense.wo.weight"] = (d_model, d_ff)
    return expected


def load_byt5_weights(text_encoder_dir: Path, config: ByT5Config) -> dict[str, np.ndarray]:
    return load_safetensors(text_encoder_dir, expected=expected_byt5_tensors(config))


def _encoder_block(
    graph: Graph,
    x: trt.ITensor,
    layer_idx: int,
    weights: dict[str, np.ndarray],
    config: ByT5Config,
    position_bias: trt.ITensor,
) -> trt.ITensor:
    p = f"encoder.block.{layer_idx}"
    d_model = config.d_model
    heads = config.num_heads
    d_kv = config.d_kv
    inner = heads * d_kv
    d_ff = config.d_ff
    eps = config.layer_norm_epsilon

    h = trt_ops.rms_norm(graph, x, take(weights, f"{p}.layer.0.layer_norm.weight", (d_model,)), eps)
    q = trt_ops.linear(
        graph, h, take(weights, f"{p}.layer.0.SelfAttention.q.weight", (inner, d_model))
    )
    k = trt_ops.linear(
        graph, h, take(weights, f"{p}.layer.0.SelfAttention.k.weight", (inner, d_model))
    )
    v = trt_ops.linear(
        graph, h, take(weights, f"{p}.layer.0.SelfAttention.v.weight", (inner, d_model))
    )

    q = trt_ops.reshape(graph, q, (1, -1, heads, d_kv), second_transpose=(0, 2, 1, 3))
    k = trt_ops.reshape(graph, k, (1, -1, heads, d_kv), second_transpose=(0, 2, 1, 3))
    v = trt_ops.reshape(graph, v, (1, -1, heads, d_kv), second_transpose=(0, 2, 1, 3))

    ctx = trt_ops.t5_attention_fp32(graph, q, k, v, position_bias)
    ctx = trt_ops.reshape(graph, ctx, (1, -1, inner), first_transpose=(0, 2, 1, 3))
    attn_out = trt_ops.linear(
        graph, ctx, take(weights, f"{p}.layer.0.SelfAttention.o.weight", (d_model, inner))
    )
    x = trt_ops.add(graph, x, attn_out)

    h = trt_ops.rms_norm(graph, x, take(weights, f"{p}.layer.1.layer_norm.weight", (d_model,)), eps)
    wi0 = trt_ops.linear(
        graph, h, take(weights, f"{p}.layer.1.DenseReluDense.wi_0.weight", (d_ff, d_model))
    )
    wi1 = trt_ops.linear(
        graph, h, take(weights, f"{p}.layer.1.DenseReluDense.wi_1.weight", (d_ff, d_model))
    )
    gated = trt_ops.mul(graph, trt_ops.gelu_tanh(graph, wi0), wi1)
    ff_out = trt_ops.linear(
        graph, gated, take(weights, f"{p}.layer.1.DenseReluDense.wo.weight", (d_model, d_ff))
    )
    return trt_ops.add(graph, x, ff_out)


def build_byt5_plan(
    config: ByT5Config,
    weights: dict[str, np.ndarray],
    destination: BinaryIO,
    *,
    max_seq_len: int,
    verbose: bool,
) -> None:
    """Build and stream the FP32 ByT5 encoder plan to ``destination``."""
    graph = trt_ops.create_graph(verbose=verbose, compute=FP32)

    input_ids = graph.network.add_input("input_ids", trt.int32, (1, -1))
    rel_buckets = graph.network.add_input("relative_buckets", trt.int32, (-1, -1))

    embed_table = trt_ops.constant(
        graph,
        np.asarray(
            take(weights, "shared.weight", (config.vocab_size, config.d_model)), dtype=np.float32
        ),
    )
    x = trt_ops.gather(graph, embed_table, input_ids, 0)

    bias_table = trt_ops.constant(
        graph,
        np.asarray(
            take(
                weights,
                "encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight",
                (config.relative_attention_num_buckets, config.num_heads),
            ),
            dtype=np.float32,
        ),
    )
    # Gather [S, S] -> [S, S, num_heads] -> [num_heads, S, S] -> [1, num_heads, S, S]
    pos_bias_3d = trt_ops.transpose(
        graph, trt_ops.gather(graph, bias_table, rel_buckets, 0), (2, 0, 1)
    )
    s_dim = trt_ops.dim_size(graph, rel_buckets, 0)
    h_dim = trt_ops.constant(graph, np.array([config.num_heads], dtype=np.int64))
    one = trt_ops.constant(graph, np.array([1], dtype=np.int64))
    bias_shape = trt_ops.concat(graph, [one, h_dim, s_dim, s_dim], 0)
    shuf = graph.network.add_shuffle(pos_bias_3d)
    shuf.set_input(1, bias_shape)
    position_bias = shuf.get_output(0)

    for layer_idx in range(config.num_layers):
        x = _encoder_block(graph, x, layer_idx, weights, config, position_bias)

    out = trt_ops.rms_norm(
        graph,
        x,
        take(weights, "encoder.final_layer_norm.weight", (config.d_model,)),
        config.layer_norm_epsilon,
    )
    out.name = "hidden_states"
    graph.network.mark_output(out)

    opt_s = min(32, max_seq_len)
    trt_ops.add_profile(
        graph,
        {
            "input_ids": ((1, 1), (1, opt_s), (1, max_seq_len)),
            "relative_buckets": ((1, 1), (opt_s, opt_s), (max_seq_len, max_seq_len)),
        },
    )
    trt_ops.write_plan(graph, "text_encoder", destination)

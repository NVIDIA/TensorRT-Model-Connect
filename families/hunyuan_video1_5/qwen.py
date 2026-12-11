# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Qwen2.5-VL text encoder through the penultimate hidden-state boundary (hidden_states[-3]).

Text-only multimodal positions are identical across the three MRoPE axes, so
standard 1D RoPE produces the same rotary angles. Right padding with causal
attention keeps active tokens independent of trailing pad tokens.
"""

from __future__ import annotations

from pathlib import Path
from typing import BinaryIO

import numpy as np
import tensorrt as trt

from . import trt_ops
from .position import rotary_angles
from .trt_ops import BF16, FP32, Graph
from .weights import (
    TextEncoderConfig,
    read_json,
    read_safetensors,
    take,
    validate_text_encoder_config,
    write_plan,
)

_OPTIMIZATION_LEVEL = 3
_WORKSPACE_BYTES = 8 << 30


def load_text_encoder(text_encoder_dir: Path) -> tuple[TextEncoderConfig, dict[str, np.ndarray]]:
    config = validate_text_encoder_config(read_json(text_encoder_dir / "config.json"))
    return config, read_safetensors(text_encoder_dir)


def _rotate_half(
    graph: Graph, tensor: trt.ITensor, cos: trt.ITensor, sin: trt.ITensor
) -> trt.ITensor:
    """``x * cos + rotate_half(x) * sin`` on ``[S, heads, head_dim]`` in the compute type."""
    half = int(tensor.shape[-1]) // 2
    first = trt_ops.slice_axis(graph, tensor, 2, 0, half)
    second = trt_ops.slice_axis(graph, tensor, 2, half, half)
    low = trt_ops.sub(graph, trt_ops.mul(graph, first, cos), trt_ops.mul(graph, second, sin))
    high = trt_ops.add(graph, trt_ops.mul(graph, second, cos), trt_ops.mul(graph, first, sin))
    return trt_ops.concat(graph, [low, high], 2)


def _to_heads(graph: Graph, tensor: trt.ITensor) -> trt.ITensor:
    """``[S, heads, head_dim]`` -> ``[1, heads, S, head_dim]``."""
    sequence, heads, head_dim = trt_ops.shape_of(tensor)
    moved = trt_ops.transpose(graph, tensor, (1, 0, 2))
    return trt_ops.reshape(graph, moved, (1, heads, sequence, head_dim))


def _layer(
    graph: Graph,
    config: TextEncoderConfig,
    weights: dict[str, np.ndarray],
    index: int,
    hidden_states: trt.ITensor,
    cos: trt.ITensor,
    sin: trt.ITensor,
) -> trt.ITensor:
    hidden = config.hidden
    head_dim = config.head_dim
    kv_width = config.num_kv_heads * head_dim
    sequence = int(hidden_states.shape[0])
    prefix = f"layers.{index}"

    def weight(name: str, shape: tuple[int, ...]) -> np.ndarray:
        return take(weights, f"{prefix}.{name}", shape)

    normed = trt_ops.rms_norm(
        graph, hidden_states, weight("input_layernorm.weight", (hidden,)), config.eps
    )
    query = trt_ops.linear(
        graph,
        normed,
        weight("self_attn.q_proj.weight", (hidden, hidden)),
        weight("self_attn.q_proj.bias", (hidden,)),
    )
    key = trt_ops.linear(
        graph,
        normed,
        weight("self_attn.k_proj.weight", (kv_width, hidden)),
        weight("self_attn.k_proj.bias", (kv_width,)),
    )
    value = trt_ops.linear(
        graph,
        normed,
        weight("self_attn.v_proj.weight", (kv_width, hidden)),
        weight("self_attn.v_proj.bias", (kv_width,)),
    )
    query = trt_ops.reshape(graph, query, (sequence, config.num_heads, head_dim))
    key = trt_ops.reshape(graph, key, (sequence, config.num_kv_heads, head_dim))
    value = trt_ops.reshape(graph, value, (sequence, config.num_kv_heads, head_dim))
    context = trt_ops.attention(
        graph,
        _to_heads(graph, _rotate_half(graph, query, cos, sin)),
        _to_heads(graph, _rotate_half(graph, key, cos, sin)),
        _to_heads(graph, value),
        causal=True,
    )
    context = trt_ops.reshape(
        graph, trt_ops.transpose(graph, context, (0, 2, 1, 3)), (sequence, hidden)
    )
    hidden_states = trt_ops.add(
        graph,
        hidden_states,
        trt_ops.linear(graph, context, weight("self_attn.o_proj.weight", (hidden, hidden))),
    )

    normed = trt_ops.rms_norm(
        graph, hidden_states, weight("post_attention_layernorm.weight", (hidden,)), config.eps
    )
    inner = config.intermediate
    gate = trt_ops.silu(
        graph, trt_ops.linear(graph, normed, weight("mlp.gate_proj.weight", (inner, hidden)))
    )
    up = trt_ops.linear(graph, normed, weight("mlp.up_proj.weight", (inner, hidden)))
    feed_forward = trt_ops.linear(
        graph, trt_ops.mul(graph, gate, up), weight("mlp.down_proj.weight", (hidden, inner))
    )
    return trt_ops.add(graph, hidden_states, feed_forward)


def build_text_encoder_plan(
    config: TextEncoderConfig,
    weights: dict[str, np.ndarray],
    output: BinaryIO,
    *,
    prefix_tokens: int,
    text_tokens: int,
    verbose: bool,
    compute: trt.DataType = BF16,
) -> None:
    """Build the Qwen2.5-VL text encoder for one static token budget."""
    if prefix_tokens < 0 or text_tokens < 1:
        raise ValueError("text encoder token counts must be valid")
    sequence = prefix_tokens + text_tokens
    graph = trt_ops.create_graph(
        verbose=verbose,
        workspace_bytes=_WORKSPACE_BYTES,
        optimization_level=_OPTIMIZATION_LEVEL,
        compute=compute,
    )
    network = graph.network
    input_ids = network.add_input("input_ids", trt.int32, (sequence,))

    table = trt_ops.constant_compute(
        graph, take(weights, "embed_tokens.weight", (config.vocab_size, config.hidden))
    )
    hidden_states = network.add_gather(table, input_ids, 0).get_output(0)

    angles = rotary_angles(np.arange(sequence), config.head_dim, config.rope_theta)
    cos_table, sin_table = np.cos(angles), np.sin(angles)
    half = config.head_dim // 2
    cos = trt_ops.constant_compute(graph, cos_table.reshape(sequence, 1, half))
    sin = trt_ops.constant_compute(graph, sin_table.reshape(sequence, 1, half))
    for index in range(config.num_layers - 2):
        hidden_states = _layer(graph, config, weights, index, hidden_states, cos, sin)

    text_hidden = trt_ops.slice_axis(graph, hidden_states, 0, prefix_tokens, text_tokens)
    text_hidden = trt_ops.cast(graph, text_hidden, FP32)
    text_hidden.name = "text_hidden"
    network.mark_output(text_hidden)

    write_plan(output, trt_ops.serialize(graph, "text encoder"))

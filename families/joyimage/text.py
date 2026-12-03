# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Qwen3-VL language layers for multimodal prompt conditioning."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tensorrt as trt

from . import trt_ops
from .trt_ops import Graph
from .weights import finite_number, positive_int, read_json, read_safetensors, take

_PREFIX = "model.language_model"


@dataclass(frozen=True)
class TextEncoderConfig:
    vocab_size: int
    hidden: int
    num_layers: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    intermediate: int
    rope_theta: float
    eps: float
    rotary_sections: tuple[int, int, int]


def load_config(text_encoder_dir: Path) -> TextEncoderConfig:
    raw = read_json(text_encoder_dir / "config.json")
    if raw.get("model_type") != "qwen3_vl":
        raise ValueError(f"unsupported text encoder model_type {raw.get('model_type')!r}")
    text = raw["text_config"]
    if text.get("hidden_act") != "silu" or bool(text.get("attention_bias")):
        raise ValueError("unsupported Qwen3-VL text configuration")
    scaling = text.get("rope_scaling", {})
    if (
        not isinstance(scaling, dict)
        or scaling.get("rope_type") != "default"
        or scaling.get("mrope_interleaved") is not True
    ):
        raise ValueError("JoyImage requires interleaved Qwen3-VL MRoPE")
    rotary_sections = tuple(
        positive_int(value, "mrope_section") for value in scaling["mrope_section"]
    )
    eps = finite_number(text["rms_norm_eps"], "rms_norm_eps", positive=True)
    if eps < np.finfo(np.float32).tiny:
        raise ValueError("rms_norm_eps must be normal in FP32")
    config = TextEncoderConfig(
        vocab_size=positive_int(text["vocab_size"], "vocab_size"),
        hidden=positive_int(text["hidden_size"], "hidden_size", 16384),
        num_layers=positive_int(text["num_hidden_layers"], "num_hidden_layers"),
        num_heads=positive_int(text["num_attention_heads"], "num_attention_heads"),
        num_kv_heads=positive_int(text["num_key_value_heads"], "num_key_value_heads"),
        head_dim=positive_int(text["head_dim"], "head_dim"),
        intermediate=positive_int(text["intermediate_size"], "intermediate_size"),
        rope_theta=finite_number(text["rope_theta"], "rope_theta", positive=True),
        eps=eps,
        rotary_sections=rotary_sections,
    )
    if config.num_heads * config.head_dim != config.hidden:
        raise ValueError("Qwen3-VL attention width must equal hidden_size")
    if (
        config.num_kv_heads <= 0
        or config.num_heads % config.num_kv_heads
        or config.head_dim % 2
        or len(rotary_sections) != 3
        or sum(rotary_sections) != config.head_dim // 2
        or not (0 < rotary_sections[1] * 3 <= config.head_dim // 2)
        or not (0 < rotary_sections[2] * 3 <= config.head_dim // 2)
    ):
        raise ValueError("unsupported Qwen3-VL attention head layout")
    return config


def rotate_half(
    graph: Graph, tensor: trt.ITensor, cos: trt.ITensor, sin: trt.ITensor
) -> trt.ITensor:
    """``x * cos + rotate_half(x) * sin`` on ``[S, heads, head_dim]``."""
    half = int(tensor.shape[-1]) // 2
    first = trt_ops.slice_axis(graph, tensor, 2, 0, half)
    second = trt_ops.slice_axis(graph, tensor, 2, half, half)
    low = trt_ops.sub(graph, trt_ops.mul(graph, first, cos), trt_ops.mul(graph, second, sin))
    high = trt_ops.add(graph, trt_ops.mul(graph, second, cos), trt_ops.mul(graph, first, sin))
    return trt_ops.concat(graph, [low, high], 2)


def to_heads(graph: Graph, tensor: trt.ITensor) -> trt.ITensor:
    """``[S, heads, head_dim]`` -> ``[1, heads, S, head_dim]``."""
    sequence, heads, head_dim = trt_ops.shape_of(tensor)
    moved = trt_ops.transpose(graph, tensor, (1, 0, 2))
    return trt_ops.reshape(graph, moved, (1, heads, sequence, head_dim))


def _layer(
    graph: Graph,
    config: TextEncoderConfig,
    weights: dict,
    index: int,
    hidden_states: trt.ITensor,
    cos: trt.ITensor,
    sin: trt.ITensor,
) -> trt.ITensor:
    hidden = config.hidden
    head_dim = config.head_dim
    kv_width = config.num_kv_heads * head_dim
    sequence = int(hidden_states.shape[0])
    prefix = f"{_PREFIX}.layers.{index}"

    def weight(name: str, shape: tuple[int, ...]) -> np.ndarray:
        return take(weights, f"{prefix}.{name}", shape)

    normed = trt_ops.rms_norm(
        graph, hidden_states, weight("input_layernorm.weight", (hidden,)), config.eps
    )
    query = trt_ops.linear(graph, normed, weight("self_attn.q_proj.weight", (hidden, hidden)))
    key = trt_ops.linear(graph, normed, weight("self_attn.k_proj.weight", (kv_width, hidden)))
    value = trt_ops.linear(graph, normed, weight("self_attn.v_proj.weight", (kv_width, hidden)))
    query = trt_ops.reshape(graph, query, (sequence, config.num_heads, head_dim))
    key = trt_ops.reshape(graph, key, (sequence, config.num_kv_heads, head_dim))
    value = trt_ops.reshape(graph, value, (sequence, config.num_kv_heads, head_dim))
    query = trt_ops.rms_norm(
        graph, query, weight("self_attn.q_norm.weight", (head_dim,)), config.eps
    )
    key = trt_ops.rms_norm(graph, key, weight("self_attn.k_norm.weight", (head_dim,)), config.eps)
    context = trt_ops.attention(
        graph,
        to_heads(graph, rotate_half(graph, query, cos, sin)),
        to_heads(graph, rotate_half(graph, key, cos, sin)),
        to_heads(graph, value),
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


def build_layers(
    graph,
    directory,
    config,
    input_ids,
    image_start,
    grid_height,
    grid_width,
    visual,
    deepstack,
    dropped_prefix,
):
    from .rope import text_angles

    sequence = int(input_ids.shape[0])
    image_count = grid_height * grid_width
    after_image = image_start + image_count
    weights = read_safetensors(directory, (_PREFIX + ".",))
    table = trt_ops.constant_compute(
        graph, take(weights, f"{_PREFIX}.embed_tokens.weight", (config.vocab_size, config.hidden))
    )
    embeddings = graph.network.add_gather(table, input_ids, 0).get_output(0)
    states = trt_ops.concat(
        graph,
        [
            trt_ops.slice_axis(graph, embeddings, 0, 0, image_start),
            visual,
            trt_ops.slice_axis(graph, embeddings, 0, after_image, sequence - after_image),
        ],
        0,
    )
    angles = text_angles(
        sequence,
        image_start,
        grid_height,
        grid_width,
        config.head_dim,
        config.rope_theta,
        config.rotary_sections,
    )
    cos = trt_ops.constant_compute(graph, np.cos(angles)[:, None, :])
    sin = trt_ops.constant_compute(graph, np.sin(angles)[:, None, :])
    for index in range(config.num_layers):
        states = _layer(graph, config, weights, index, states, cos, sin)
        if index < len(deepstack):
            visual_states = trt_ops.slice_axis(graph, states, 0, image_start, image_count)
            states = trt_ops.concat(
                graph,
                [
                    trt_ops.slice_axis(graph, states, 0, 0, image_start),
                    trt_ops.add(graph, visual_states, deepstack[index]),
                    trt_ops.slice_axis(graph, states, 0, after_image, sequence - after_image),
                ],
                0,
            )
    return trt_ops.slice_axis(graph, states, 0, dropped_prefix, sequence - dropped_prefix)

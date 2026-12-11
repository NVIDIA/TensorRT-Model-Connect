# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""T5 encoder TensorRT graph for Allegro.

Engine inputs are ``input_ids`` (int32 ``[1, L]``) and ``attention_bias``
(float32 ``[1, 1, 1, L]``). The float32 ``text_embeddings`` output has shape
``[1, L, d_model]``. Padding keys are masked before the bidirectional T5
softmax. Unscaled attention and the gated feed-forward keep FP32 arithmetic.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from dataclasses import dataclass

import numpy as np

from .checkpoint import SafetensorsDirectory

if TYPE_CHECKING:
    import tensorrt as trt

    from .graph_ops import Graph


@dataclass(frozen=True)
class TextEncoderConfig:
    d_model: int = 4096
    d_kv: int = 64
    d_ff: int = 10240
    num_heads: int = 64
    num_layers: int = 24
    vocab_size: int = 32128
    num_buckets: int = 32
    max_distance: int = 128
    eps: float = 1e-6


def expected_text_encoder_tensors(config: TextEncoderConfig) -> dict[str, tuple[int, ...]]:
    """Exact tensor names and shapes required in ``text_encoder/`` safetensors."""
    d_model = config.d_model
    inner = config.num_heads * config.d_kv
    expected: dict[str, tuple[int, ...]] = {
        "shared.weight": (config.vocab_size, d_model),
        "encoder.final_layer_norm.weight": (d_model,),
        "encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight": (
            config.num_buckets,
            config.num_heads,
        ),
    }
    for index in range(config.num_layers):
        prefix = f"encoder.block.{index}.layer"
        expected[f"{prefix}.0.layer_norm.weight"] = (d_model,)
        expected[f"{prefix}.0.SelfAttention.q.weight"] = (inner, d_model)
        expected[f"{prefix}.0.SelfAttention.k.weight"] = (inner, d_model)
        expected[f"{prefix}.0.SelfAttention.v.weight"] = (inner, d_model)
        expected[f"{prefix}.0.SelfAttention.o.weight"] = (d_model, inner)
        expected[f"{prefix}.1.layer_norm.weight"] = (d_model,)
        expected[f"{prefix}.1.DenseReluDense.wi_0.weight"] = (config.d_ff, d_model)
        expected[f"{prefix}.1.DenseReluDense.wi_1.weight"] = (config.d_ff, d_model)
        expected[f"{prefix}.1.DenseReluDense.wo.weight"] = (d_model, config.d_ff)
    return expected


def relative_position_buckets(length: int, num_buckets: int, max_distance: int) -> np.ndarray:
    """Bidirectional ``T5Attention._relative_position_bucket`` in exact FP32 arithmetic."""
    context = np.arange(length, dtype=np.int64)[:, None]
    memory = np.arange(length, dtype=np.int64)[None, :]
    relative = memory - context
    half = num_buckets // 2
    buckets = (relative > 0).astype(np.int64) * half
    relative = np.abs(relative)
    max_exact = half // 2
    is_small = relative < max_exact
    safe = np.maximum(relative, 1).astype(np.float32)
    scaled = (
        np.log(safe / np.float32(max_exact))
        / np.float32(math.log(max_distance / max_exact))
        * np.float32(half - max_exact)
    )
    large = np.minimum(max_exact + scaled.astype(np.int64), half - 1)
    return buckets + np.where(is_small, relative, large)


def position_bias(
    weights: SafetensorsDirectory,
    config: TextEncoderConfig,
    length: int,
) -> np.ndarray:
    """``[1, num_heads, L, L]`` shared relative attention bias table."""
    table = weights["encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight"]
    if table.shape != (config.num_buckets, config.num_heads):
        raise ValueError(
            f"relative_attention_bias has shape {table.shape}, "
            f"expected {(config.num_buckets, config.num_heads)}"
        )
    buckets = relative_position_buckets(length, config.num_buckets, config.max_distance)
    return np.ascontiguousarray(np.transpose(table[buckets], (2, 0, 1))[None])


def build_text_encoder_network(
    graph: Graph,
    weights: SafetensorsDirectory,
    config: TextEncoderConfig = TextEncoderConfig(),
    length: int = 512,
) -> None:
    """Build the strongly typed T5 encoder network."""
    import tensorrt as trt

    weights.require_tensors(expected_text_encoder_tensors(config))
    network = graph.network
    compute = graph.dtype
    heads, head_dim, width = config.num_heads, config.d_kv, config.d_model

    input_ids = network.add_input("input_ids", trt.int32, (1, length))
    attention_bias = network.add_input("attention_bias", trt.float32, (1, 1, 1, length))
    embedding = graph.constant(weights["shared.weight"], compute)
    hidden = network.add_gather(embedding, graph.reshape(input_ids, (length,)), 0).get_output(0)
    hidden = graph.cast(graph.reshape(hidden, (1, length, width)), trt.float32)

    rel_bias = graph.add(
        graph.constant(position_bias(weights, config, length), trt.float32), attention_bias
    )

    def norm(tensor: trt.ITensor, name: str) -> trt.ITensor:
        normalized = graph.rms_norm(tensor, None, config.eps)
        normalized = graph.cast(normalized, compute)
        scale = graph.constant(weights[name].reshape(1, 1, width), compute)
        return graph.mul(normalized, scale)

    for index in range(config.num_layers):
        prefix = f"encoder.block.{index}.layer"
        x = norm(hidden, f"{prefix}.0.layer_norm.weight")
        q, k, v = (
            graph.linear(x, weights[f"{prefix}.0.SelfAttention.{name}.weight"])
            for name in ("q", "k", "v")
        )
        q, k, v = (
            graph.transpose(graph.reshape(item, (1, length, heads, head_dim)), (0, 2, 1, 3))
            for item in (q, k, v)
        )
        # T5 attention is unscaled; FP32 matmul-softmax-matmul prevents FP16 score overflow.
        context = graph.fp32_attention(q, k, v, rel_bias)
        context = graph.reshape(
            graph.transpose(context, (0, 2, 1, 3)), (1, length, heads * head_dim)
        )
        attended = graph.linear(context, weights[f"{prefix}.0.SelfAttention.o.weight"])
        hidden = graph.add(hidden, graph.cast(attended, hidden.dtype))

        x = norm(hidden, f"{prefix}.1.layer_norm.weight")
        gate = graph.gelu_tanh(
            graph.linear(x, weights[f"{prefix}.1.DenseReluDense.wi_0.weight"]),
            output_dtype=trt.float32,
        )
        linear = graph.cast(
            graph.linear(x, weights[f"{prefix}.1.DenseReluDense.wi_1.weight"]),
            trt.float32,
        )
        # GEGLU product and wo stay in FP32 to prevent FP16 overflow and match T5EncoderModel.
        product = graph.mul(gate, linear)
        projected = graph.linear(
            product,
            weights[f"{prefix}.1.DenseReluDense.wo.weight"],
            dtype=trt.float32,
        )
        hidden = graph.add(graph.cast(hidden, trt.float32), projected)

    output = norm(hidden, "encoder.final_layer_norm.weight")
    output = graph.cast(output, trt.float32)
    output.name = "text_embeddings"
    network.mark_output(output)

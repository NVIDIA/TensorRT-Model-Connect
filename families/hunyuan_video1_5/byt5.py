# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP32 Glyph ByT5 encoder with bidirectional relative-position attention."""

from __future__ import annotations

from pathlib import Path
from typing import BinaryIO

import numpy as np
import tensorrt as trt

from . import trt_ops as ops
from .position import relative_buckets
from .weights import read_json, read_safetensors, take, validate_byt5_config, write_plan


def build_byt5(directory: Path, output: BinaryIO, tokens: int, verbose: bool) -> int:
    raw = read_json(directory / "config.json")
    validate_byt5_config(raw)
    if raw.get("model_type") != "t5" or raw.get("feed_forward_proj") != "gated-gelu":
        raise ValueError("unsupported HunyuanVideo 1.5 ByT5 configuration")
    if tokens < 1:
        raise ValueError("ByT5 token count must be positive")
    width, heads, depth = raw["d_model"], raw["num_heads"], raw["d_kv"]
    inner, eps = raw["d_ff"], raw["layer_norm_epsilon"]
    weights = read_safetensors(directory)
    graph = ops.create_graph(
        verbose=verbose, workspace_bytes=4 << 30, optimization_level=3, compute=ops.FP32
    )
    network = graph.network
    ids = network.add_input("input_ids", trt.int32, (tokens,))
    mask = network.add_input("attention_bias", ops.FP32, (1, 1, 1, tokens))
    table_key = (
        "encoder.embed_tokens.weight"
        if "encoder.embed_tokens.weight" in weights
        else "shared.weight"
    )
    table = take(weights, table_key, (raw["vocab_size"], width))
    x = network.add_gather(ops.constant_compute(graph, table), ids, 0).get_output(0)

    buckets = raw["relative_attention_num_buckets"]
    bias = take(
        weights,
        "encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight",
        (buckets, heads),
    ).astype(np.float32)
    index = relative_buckets(tokens, buckets, raw["relative_attention_max_distance"])
    scores = ops.add(graph, mask, ops.constant(graph, bias[index].transpose(2, 0, 1)[None, ...]))

    def linear(tensor, name, features):
        return ops.linear(
            graph, tensor, take(weights, name + ".weight", (features, int(tensor.shape[-1])))
        )

    def norm(tensor, name):
        return ops.rms_norm_fp32_scale(graph, tensor, take(weights, name, (width,)), eps)

    for i in range(raw["num_layers"]):
        prefix = f"encoder.block.{i}."
        normalized = norm(x, prefix + "layer.0.layer_norm.weight")
        attn = prefix + "layer.0.SelfAttention."
        q, k, v = [
            ops.transpose(
                graph,
                ops.reshape(
                    graph, linear(normalized, attn + key, heads * depth), (1, tokens, heads, depth)
                ),
                (0, 2, 1, 3),
            )
            for key in ("q", "k", "v")
        ]
        readout = ops.attention(graph, q, k, v, mask=scores, scale=False)
        readout = ops.reshape(
            graph, ops.transpose(graph, readout, (0, 2, 1, 3)), (tokens, heads * depth)
        )
        x = ops.add(graph, x, linear(readout, attn + "o", width))

        normalized = norm(x, prefix + "layer.1.layer_norm.weight")
        dense = prefix + "layer.1.DenseReluDense."
        gate = ops.gelu_tanh(graph, linear(normalized, dense + "wi_0", inner))
        up = linear(normalized, dense + "wi_1", inner)
        x = ops.add(graph, x, linear(ops.mul(graph, gate, up), dense + "wo", width))

    x = norm(x, "encoder.final_layer_norm.weight")
    x.name = "glyph_hidden"
    network.mark_output(x)
    write_plan(output, ops.serialize(graph, "ByT5"))
    return width

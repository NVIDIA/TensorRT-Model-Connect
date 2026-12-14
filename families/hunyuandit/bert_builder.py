# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""BERT text conditioning, using the last encoder layer before the pooler."""

from __future__ import annotations

import tensorrt as trt

from .checkpoint import BERT_TOKENS, ComponentWeights
from .graph_ops import Graph

WIDTH = 1024
HEADS = 16
HEAD_DIM = WIDTH // HEADS


def build_bert_network(graph: Graph, weights: ComponentWeights) -> None:
    g = graph
    n = g.network
    length = BERT_TOKENS
    ids = n.add_input("input_ids", trt.int32, (1, length))
    attention_mask = n.add_input("attention_mask", trt.int32, (1, length))

    def linear(x: trt.ITensor, key: str) -> trt.ITensor:
        return g.linear(x, weights[f"{key}.weight"], weights[f"{key}.bias"])

    def norm(x: trt.ITensor, key: str) -> trt.ITensor:
        return g.layer_norm(x, 1e-12, (weights[f"{key}.weight"], weights[f"{key}.bias"]))

    table = g.constant(weights["embeddings.word_embeddings.weight"])
    x = n.add_gather(table, g.reshape(ids, (length,)), 0).get_output(0)
    x = g.reshape(x, (1, length, WIDTH))
    token_types = weights["embeddings.token_type_embeddings.weight"][0].reshape(1, 1, WIDTH)
    positions = weights["embeddings.position_embeddings.weight"][:length].reshape(1, length, WIDTH)
    x = norm(
        g.add(g.add(x, g.constant(token_types)), g.constant(positions)), "embeddings.LayerNorm"
    )

    valid = g.cast(g.reshape(attention_mask, (1, 1, 1, length)), trt.float32)
    mask = g.mul(g.sub(g.scalar(1.0, valid), valid), g.scalar(-1e9, valid))
    for index in range(24):
        key = f"encoder.layer.{index}"
        projected = [
            linear(x, f"{key}.attention.self.{name}") for name in ("query", "key", "value")
        ]
        q, k, v = (
            g.transpose(g.reshape(item, (1, length, HEADS, HEAD_DIM)), (0, 2, 1, 3))
            for item in projected
        )
        context = g.explicit_attention(q, k, v, bias=mask)
        context = g.reshape(g.transpose(context, (0, 2, 1, 3)), (1, length, WIDTH))
        x = norm(
            g.add(x, linear(context, f"{key}.attention.output.dense")),
            f"{key}.attention.output.LayerNorm",
        )
        feed_forward = g.activation(
            linear(x, f"{key}.intermediate.dense"), trt.ActivationType.GELU_ERF
        )
        x = norm(g.add(x, linear(feed_forward, f"{key}.output.dense")), f"{key}.output.LayerNorm")

    output = g.cast(x, trt.float32)
    output.name = "text_embeddings"
    n.mark_output(output)

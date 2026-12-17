# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""UMT5 text encoding, including per-block position bias and pad masking."""

from __future__ import annotations

import numpy as np
import tensorrt as trt

from .geometry import relative_position_buckets


def _norm(g, x, scale, eps):
    return g.mul(g.normalize(x, eps, center=False), g.constant(scale.reshape(1, 1, -1)))


def _block(g, weights, x, pads, buckets, config, length, prefix):
    normed = _norm(g, x, weights[f"{prefix}.0.layer_norm.weight"], config.epsilon)
    attention = f"{prefix}.0.SelfAttention"
    q, k, v = (
        g.transpose(
            g.reshape(g.linear(normed, weights[f"{attention}.{key}.weight"]), (1, length, config.heads, config.head_dim)),
            (0, 2, 1, 3),
        )
        for key in ("q", "k", "v")
    )
    table = weights[f"{attention}.relative_attention_bias.weight"]
    if table.shape != (config.relative_buckets, config.heads):
        raise ValueError(f"invalid UMT5 position bias shape {table.shape}")
    bias = g.constant(table[buckets].transpose(2, 0, 1)[None])
    context = g.attention(q, k, v, mask=g.add(bias, pads))
    context = g.reshape(g.transpose(context, (0, 2, 1, 3)), (1, length, config.heads * config.head_dim))
    x = g.add(x, g.linear(context, weights[f"{attention}.o.weight"]))

    normed = _norm(g, x, weights[f"{prefix}.1.layer_norm.weight"], config.epsilon)
    ff = f"{prefix}.1.DenseReluDense"
    gate = g.net.add_activation(
        g.linear(normed, weights[f"{ff}.wi_0.weight"]), trt.ActivationType.GELU_TANH
    ).get_output(0)
    value = g.linear(normed, weights[f"{ff}.wi_1.weight"])
    return g.add(x, g.linear(g.mul(gate, value), weights[f"{ff}.wo.weight"]))


def build_encoder(g, weights, config, length):
    ids = g.net.add_input("input_ids", trt.int32, (1, length))
    mask = g.net.add_input("attention_mask", trt.int32, (1, length))
    table = weights["shared.weight"]
    if table.shape != (config.vocabulary, config.width):
        raise ValueError(f"invalid UMT5 token embedding shape {table.shape}")
    x = g.net.add_gather(g.constant(table), ids, 0).get_output(0)
    valid = g.net.add_cast(mask, g.dtype).get_output(0)
    valid_keys = g.reshape(valid, (1, 1, 1, length))
    pad_value = -1.0e4 if g.dtype == trt.bfloat16 else float(np.finfo(np.float32).min)
    pads = g.mul(g.sub(g.scalar(1.0, valid_keys), valid_keys), g.scalar(pad_value, valid_keys))
    buckets = relative_position_buckets(length, config.relative_buckets, config.relative_distance)
    for index in range(config.layers):
        x = _block(g, weights, x, pads, buckets, config, length, f"encoder.block.{index}.layer")
    x = _norm(g, x, weights["encoder.final_layer_norm.weight"], config.epsilon)
    g.output(g.cast(g.mul(x, g.reshape(valid, (1, length, 1))), trt.float32), "text_embeddings")

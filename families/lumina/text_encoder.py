# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Penultimate Gemma features for the Lumina denoiser."""

import tensorrt as trt

from .checkpoint import TEXT_LENGTH, TEXT_WIDTH
from .positions import causal_bias, text_rotary


def _rotary(g, value, cos, sin):
    dtype = value.dtype
    value = g.cast(value, trt.float32)
    half = 128
    heads = value.shape[1]
    left = g.slice(value, (0, 0, 0, 0), (1, heads, TEXT_LENGTH, half))
    right = g.slice(value, (0, 0, 0, half), (1, heads, TEXT_LENGTH, half))
    return g.cast(
        g.concat(
            (
                g.sub(g.mul(left, cos), g.mul(right, sin)),
                g.add(g.mul(right, cos), g.mul(left, sin)),
            ),
            3,
        ),
        dtype,
    )


def _heads(g, value, count):
    return g.transpose(g.reshape(value, (1, TEXT_LENGTH, count, 256)), (0, 2, 1, 3))


def _mlp(g, norm, weights, prefix, intermediate_size):
    gate = g.project(norm, weights, prefix + ".gate_proj", intermediate_size)
    up = g.project(norm, weights, prefix + ".up_proj", intermediate_size)
    # Transformers rounds the exact GELU output and then the gated product.
    # Keep those boundaries in BF16 so the down projection uses BF16 weights.
    activated = g.cast(g.gelu_erf(g.cast(gate, trt.float32)), trt.bfloat16)
    product = g.mul(g.cast(activated, trt.float32), g.cast(up, trt.float32))
    return g.project(g.cast(product, trt.bfloat16), weights, prefix + ".down_proj", norm.shape[-1])


def build_text_encoder(g, weights):
    ids = g.network.add_input("input_ids", trt.int32, (1, TEXT_LENGTH))
    table = g.constant(weights.get("embed_tokens.weight", (256000, TEXT_WIDTH)))
    x = g.network.add_gather(table, ids, 0).get_output(0)
    x = g.mul(x, g.scalar(TEXT_WIDTH**0.5, x))
    cos, sin = (g.cast(g.constant(v), trt.float32) for v in text_rotary())
    mask = g.constant(causal_bias(), trt.float32)
    # Right-padding follows all valid keys, so masking by causality already
    # protects every output row consumed by the denoiser.
    for index in range(17):
        scope = f"layers.{index}"
        norm = g.norm(x, weights, scope + ".input_layernorm", 1e-6, rms=True, offset=True)
        prefix = scope + ".self_attn"
        q = _rotary(
            g, _heads(g, g.project(norm, weights, prefix + ".q_proj", TEXT_WIDTH), 8), cos, sin
        )
        k = _rotary(g, _heads(g, g.project(norm, weights, prefix + ".k_proj", 256), 1), cos, sin)
        v = _heads(g, g.project(norm, weights, prefix + ".v_proj", 256), 1)
        context = g.cast(g.attention(q, k, v, mask), g.dtype)
        context = g.reshape(g.transpose(context, (0, 2, 1, 3)), (1, TEXT_LENGTH, TEXT_WIDTH))
        x = g.add(x, g.project(context, weights, prefix + ".o_proj", TEXT_WIDTH))

        norm = g.norm(x, weights, scope + ".post_attention_layernorm", 1e-6, rms=True, offset=True)
        x = g.add(x, g.cast(_mlp(g, norm, weights, scope + ".mlp", 16384), g.dtype))
    g.output(x, "text_embeddings")

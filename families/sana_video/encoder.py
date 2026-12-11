# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fixed-length Gemma 2 conditioning network for the SANA-Video prompt."""

import math

import numpy as np
import tensorrt as trt

from .transformer import _matmul


def _gemma_norm(g, x, weight, eps):
    # Gemma stores a delta from 1.0. Apply this offset and the scale in FP32
    # before the single BF16 rounding of the normalized hidden states.
    return g.cast(g.rms_norm(g.cast(x, trt.float32), 1.0 + weight.astype(np.float32), eps), x.dtype)


def _rope(g, length, head_dim, theta):
    frequency = theta ** (-np.arange(0, head_dim, 2, dtype=np.float32) / head_dim)
    angle = np.arange(length, dtype=np.float32)[:, None] * frequency
    cos = g.constant(np.cos(angle)[None, None], g.dtype)
    sin = g.constant(np.sin(angle)[None, None], g.dtype)
    return cos, sin


def _rotate_half(g, x, rope):
    _, heads, tokens, channels = x.shape
    half = channels // 2
    real = g.slice(x, (0, 0, 0, 0), (1, heads, tokens, half))
    imaginary = g.slice(x, (0, 0, 0, half), (1, heads, tokens, half))
    cos, sin = rope
    return g.concat(
        [
            g.sub(g.mul(real, cos), g.mul(imaginary, sin)),
            g.add(g.mul(imaginary, cos), g.mul(real, sin)),
        ],
        3,
    )


def _projection(g, x, weight, heads):
    _, tokens, _ = x.shape
    y = g.linear(x, weight)
    return g.transpose(g.reshape(y, (1, tokens, heads, y.shape[-1] // heads)), (0, 2, 1, 3))


def _repeat_heads(g, tensor, factor):
    _, heads, tokens, dim = tensor.shape
    tensor = g.reshape(tensor, (1, heads, 1, tokens, dim))
    broadcast = g.constant(np.zeros((1, 1, factor, 1, 1), dtype=np.float32))
    return g.reshape(g.add(tensor, broadcast), (1, heads * factor, tokens, dim))


def _attention(g, weights, x, key, config, rope, mask):
    heads = config["num_attention_heads"]
    kv_heads = config["num_key_value_heads"]
    query = _rotate_half(g, _projection(g, x, weights[key + ".q_proj.weight"], heads), rope)
    key_states = _rotate_half(g, _projection(g, x, weights[key + ".k_proj.weight"], kv_heads), rope)
    value = _projection(g, x, weights[key + ".v_proj.weight"], kv_heads)
    key_states = _repeat_heads(g, key_states, heads // kv_heads)
    value = _repeat_heads(g, value, heads // kv_heads)

    # Materialize QK, softcapping, softmax and the value accumulation in FP32.
    query = g.cast(query, trt.float32)
    key_states = g.cast(key_states, trt.float32)
    scores = _matmul(g, query, key_states, transpose_right=True)
    scores = g.mul(scores, g.scalar(1.0 / math.sqrt(config["query_pre_attn_scalar"]), scores))
    cap = g.scalar(config["attn_logit_softcapping"], scores)
    scores = g.mul(g.activation(g.div(scores, cap), trt.ActivationType.TANH), cap)
    layer = g.network.add_softmax(g.add(scores, mask))
    layer.axes = 1 << 3
    context = _matmul(g, layer.get_output(0), g.cast(value, trt.float32))
    _, _, tokens, dim = context.shape
    context = g.reshape(g.transpose(context, (0, 2, 1, 3)), (1, tokens, heads * dim))
    return g.linear(g.cast(context, x.dtype), weights[key + ".o_proj.weight"])


def _layer(g, weights, x, key, config, rope, mask):
    eps = config["rms_norm_eps"]
    normalized = _gemma_norm(g, x, weights[key + ".input_layernorm.weight"], eps)
    attention = _attention(g, weights, normalized, key + ".self_attn", config, rope, mask)
    x = g.add(x, _gemma_norm(g, attention, weights[key + ".post_attention_layernorm.weight"], eps))
    y = _gemma_norm(g, x, weights[key + ".pre_feedforward_layernorm.weight"], eps)
    gate = g.gelu_tanh(g.linear(y, weights[key + ".mlp.gate_proj.weight"]))
    up = g.linear(y, weights[key + ".mlp.up_proj.weight"])
    product = g.mul(g.cast(gate, trt.float32), g.cast(up, trt.float32))
    y = g.linear(g.cast(product, x.dtype), weights[key + ".mlp.down_proj.weight"])
    return g.add(x, _gemma_norm(g, y, weights[key + ".post_feedforward_layernorm.weight"], eps))


def define_encoder(g, weights, config, length):
    token_ids = g.network.add_input("token_ids", trt.int32, (1, length))
    table = g.constant(weights["embed_tokens.weight"])
    hidden = g.network.add_gather(table, token_ids, 0).get_output(0)
    hidden = g.mul(hidden, g.scalar(math.sqrt(config["hidden_size"]), hidden))
    rotary = _rope(g, length, config["head_dim"], config["rope_theta"])
    # The fixed encoder capacity fits inside Gemma's local window. Right
    # padding cannot affect a kept token because attention is causal.
    mask = np.where(np.triu(np.ones((length, length), dtype=bool), 1), -1e30, 0.0)
    mask = g.constant(mask[None, None], trt.float32)
    for index in range(config["num_hidden_layers"]):
        hidden = _layer(g, weights, hidden, f"layers.{index}", config, rotary, mask)
    out = g.cast(
        _gemma_norm(g, hidden, weights["norm.weight"], config["rms_norm_eps"]), trt.float32
    )
    out.name = "text_embeddings"
    g.network.mark_output(out)

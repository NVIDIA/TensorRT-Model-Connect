# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The LFM2 hybrid decoder over one full prompt, with the logits of its last token.

There is no cache and no decoding: a decision reads the next-token logits once. Short-convolution
and attention blocks follow the release's hybrid stack (the norms and the rotary embedding in
FP32, rounded to BF16 where the reference rounds).
"""

import tensorrt as trt

from .graph import Graph

TEXT = "model.language_model."


def short_conv(g, x, p, width, taps):
    projected = g.linear(x, p + "in_proj", bias=False)
    b = g.columns(projected, 0, width)
    c = g.columns(projected, width, width)
    u = g.columns(projected, 2 * width, width)
    # A BF16 Conv1d accumulates in FP32 and rounds its output once.
    signal = g.reshape(g.permute(g.cast(g.mul(b, u), trt.float32), (1, 0)), (1, width, -1, 1))
    weight = g.weights[p + "conv.weight"]
    conv = g.n.add_convolution_nd(signal, width, (taps, 1), trt.Weights(), trt.Weights())
    conv.set_input(1, g.cast(g.const(weight.reshape(width, 1, taps, 1).contiguous(), trt.bfloat16), trt.float32))
    conv.num_groups = width
    conv.pre_padding = (taps - 1, 0)
    conv.post_padding = (0, 0)
    z = g.permute(g.reshape(g.cast(conv.get_output(0), trt.bfloat16), (width, -1)), (1, 0))
    return g.linear(g.mul(c, z), p + "out_proj", bias=False)


def rotate(g, x, cos, sin, half):
    """Half-split rotary embedding in FP32, rounded to BF16 once."""
    f = g.cast(x, trt.float32)
    first, second = g.columns(f, 0, half), g.columns(f, half, half)
    rotated = g.concat([g.mul(second, -1.0), first], -1)
    return g.cast(g.add(g.mul(f, cos), g.mul(rotated, sin)), trt.bfloat16)


def self_attention(g, x, p, text, cos, sin):
    heads, kv_heads = text["num_attention_heads"], text["num_key_value_heads"]
    dim = text["hidden_size"] // heads
    eps = text["norm_eps"]
    q = g.reshape(g.linear(x, p + "q_proj", bias=False), (-1, heads, dim))
    k = g.reshape(g.linear(x, p + "k_proj", bias=False), (-1, kv_heads, dim))
    v = g.reshape(g.linear(x, p + "v_proj", bias=False), (-1, kv_heads, dim))
    q = rotate(g, g.rms_norm(q, g.weights[p + "q_layernorm.weight"], eps), cos, sin, dim // 2)
    k = rotate(g, g.rms_norm(k, g.weights[p + "k_layernorm.weight"], eps), cos, sin, dim // 2)

    def heads_first(t, count):
        return g.permute(g.reshape(t, (1, -1, count, dim)), (0, 2, 1, 3))

    attended = g.attention(heads_first(q, heads), heads_first(k, kv_heads), heads_first(v, kv_heads),
                           dim**-0.5, causal=True)
    attended = g.reshape(g.permute(attended, (0, 2, 1, 3)), (-1, heads * dim))
    return g.linear(attended, p + "out_proj", bias=False)


def backbone_network(network, weights, text, fp8=None):
    g = Graph(network, weights, fp8)
    width = text["hidden_size"]
    dim = width // text["num_attention_heads"]
    eps = text["norm_eps"]
    x = network.add_input("hidden_states", trt.bfloat16, (-1, width))
    cos = network.add_input("rope_cos", trt.float32, (-1, 1, dim))
    sin = network.add_input("rope_sin", trt.float32, (-1, 1, dim))
    last = network.add_input("last_index", trt.int32, (1,))
    for index, kind in enumerate(text["layer_types"]):
        p = f"{TEXT}layers.{index}."
        h = g.rms_norm(x, g.weights[p + "operator_norm.weight"], eps)
        if kind == "conv":
            mixed = short_conv(g, h, p + "conv.", width, text["conv_L_cache"])
        else:
            mixed = self_attention(g, h, p + "self_attn.", text, cos, sin)
        x = g.add(x, mixed)
        h = g.rms_norm(x, g.weights[p + "ffn_norm.weight"], eps)
        gate = g.silu(g.linear(h, p + "feed_forward.w1", bias=False))
        h = g.mul(gate, g.linear(h, p + "feed_forward.w3", bias=False))
        x = g.add(x, g.linear(h, p + "feed_forward.w2", bias=False))
    final = g.rms_norm(g.gather(x, last, 0), g.weights[TEXT + "embedding_norm.weight"], eps)
    head = g.const(g.weights[TEXT + "embed_tokens.weight"], trt.bfloat16)
    logits = g.cast(g.mm(final, head, True), trt.float32)
    logits.name = "logits"
    network.mark_output(logits)
    return g

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""IDEFICS causal decoder and interleaved gated vision cross-attention."""

import numpy as np
import tensorrt as trt

from .graph import BF16, EW


def _swiglu(g, x, prefix):
    gate = g.linear(x, prefix + ".gate_proj")
    gate = g.binary(gate, g.activation(gate, trt.ActivationType.SIGMOID), EW.PROD)
    gated = g.binary(gate, g.linear(x, prefix + ".up_proj"), EW.PROD)
    return g.linear(gated, prefix + ".down_proj")


def _rotate(g, heads, tables, positions, cfg):
    x = g.reshape(heads, (1, cfg.heads, -1, cfg.head_dim))
    layer = g.net.add_rotary_embedding(x, tables[0], tables[1], False, cfg.head_dim)
    layer.set_input(3, positions)
    return g.reshape(layer.get_output(0), (cfg.heads, -1, cfg.head_dim))


def _decoder_layer(g, x, mask, tables, positions, prefix, cfg):
    y = g.norm(x, prefix + ".input_layernorm", cfg.rms_epsilon)
    attn = prefix + ".self_attn"
    h, d = cfg.heads, cfg.head_dim
    q, k, v = [
        g.heads(g.linear(y, attn + "." + part), h, d) for part in ("q_proj", "k_proj", "v_proj")
    ]
    q = _rotate(g, q, tables, positions, cfg)
    k = _rotate(g, k, tables, positions, cfg)
    update = g.rows(g.attention(q, k, v, d, mask), cfg.hidden_size)
    x = g.binary(x, g.linear(update, attn + ".o_proj"), EW.SUM)
    y = g.norm(x, prefix + ".post_attention_layernorm", cfg.rms_epsilon)
    return g.binary(x, _swiglu(g, y, prefix + ".mlp"), EW.SUM)


def _gated_residual(g, x, y, alpha):
    coefficient = g.parameter(alpha, 2, suffix="")
    scaled = g.binary(y, g.activation(coefficient, trt.ActivationType.TANH), EW.PROD)
    return g.binary(x, scaled, EW.SUM)


def _cross_layer(g, x, image, gate, prefix, cfg):
    y = g.norm(x, prefix + ".input_layernorm", cfg.rms_epsilon)
    attn = prefix + ".cross_attn"
    h, d = cfg.heads, cfg.head_dim
    q = g.heads(g.linear(y, attn + ".q_proj"), h, d)
    k = g.heads(g.linear(image, attn + ".k_proj"), h, d)
    v = g.heads(g.linear(image, attn + ".v_proj"), h, d)
    q = g.norm(q, attn + ".q_layer_norm", cfg.rms_epsilon)
    k = g.norm(k, attn + ".k_layer_norm", cfg.rms_epsilon)
    update = g.rows(g.attention(q, k, v, d), cfg.hidden_size)
    update = g.linear(update, attn + ".o_proj")
    update = g.net.add_select(gate, update, g.scalar(update, 0.0)).get_output(0)
    x = _gated_residual(g, x, update, prefix + ".alpha_cross_attn")
    y = g.norm(x, prefix + ".post_attention_layernorm", cfg.rms_epsilon)
    return _gated_residual(g, x, _swiglu(g, y, prefix + ".mlp"), prefix + ".alpha_dense")


def rotary_inverse_frequencies(head_dim):
    steps = np.arange(0, head_dim, 2, dtype=np.float32) / np.float32(head_dim)
    return np.float32(1) / np.power(np.float32(10000), steps)


def define_stage(g, cfg, start, end, capacity):
    network = g.net
    x = network.add_input("hidden", trt.bfloat16, (-1, cfg.hidden_size))
    image = network.add_input(
        "image_features", trt.bfloat16, (cfg.perceiver_latents, cfg.vision_width)
    )
    gate = g.cast(network.add_input("image_gate", trt.int32, (-1, 1)), trt.bool)
    mask = network.add_input("causal_mask", trt.float32, (1, -1, -1))
    positions = network.add_input("positions", trt.int32, (1, -1))

    inverse = rotary_inverse_frequencies(cfg.head_dim)
    angles = np.arange(capacity, dtype=np.float32)[:, None] * inverse
    tables = (g.constant(np.cos(angles).astype(BF16)), g.constant(np.sin(angles).astype(BF16)))
    for layer in range(start, end):
        cross = cfg.cross_layer(layer)
        if cross is not None:
            prefix = f"model.gated_cross_attn_layers.{cross}"
            x = _cross_layer(g, x, image, gate, prefix, cfg)
        x = _decoder_layer(g, x, mask, tables, positions, f"model.layers.{layer}", cfg)

    if end == cfg.layers:
        # Gather only the last prompt row before projecting to the vocabulary.
        index = network.add_input("last", trt.int32, (1,))
        x = network.add_gather(x, index, 0).get_output(0)
        x = g.norm(x, "model.norm", cfg.rms_epsilon)
        base = g.linear(x, "lm_head")
        additional = g.linear(x, "lm_head.additional_fc")
        g.output(g.cast(g.concat([base, additional], 1), trt.float32), "logits")
    else:
        g.output(x, "next_hidden")


def add_profile(builder, options, length, cfg):
    profile = builder.create_optimization_profile()
    opt = min(64, length)
    profile.set_shape(
        "hidden", (1, cfg.hidden_size), (opt, cfg.hidden_size), (length, cfg.hidden_size)
    )
    profile.set_shape("image_gate", (1, 1), (opt, 1), (length, 1))
    profile.set_shape("causal_mask", (1, 1, 1), (1, opt, opt), (1, length, length))
    profile.set_shape("positions", (1, 1), (1, opt), (1, length))
    if options.add_optimization_profile(profile) < 0:
        raise RuntimeError("TensorRT rejected the IDEFICS decoder profile")

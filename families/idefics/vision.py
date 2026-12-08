# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""IDEFICS CLIP vision and Perceiver resampler."""

import math

import tensorrt as trt

from .graph import EW, UNARY


def _gelu(g, x):
    source = g.cast(x, trt.float32)
    arg = g.binary(source, g.scalar(source, math.sqrt(0.5)), EW.PROD)
    gate = g.binary(g.unary(arg, UNARY.ERF), g.scalar(source, 1.0), EW.SUM)
    scaled = g.binary(source, g.scalar(source, 0.5), EW.PROD)
    return g.cast(g.binary(scaled, gate, EW.PROD), x.dtype)


def _project_heads(g, x, prefix, names, heads, head_dim, *, bias=False):
    return [g.heads(g.linear(x, f"{prefix}.{name}", bias=bias), heads, head_dim) for name in names]


def _vision_layer(g, x, base, cfg, eps):
    width = cfg.vision_width
    heads = cfg.vision_heads
    d = width // heads
    y = g.norm(x, base + ".layer_norm1", eps, centered=True)
    q, k, v = _project_heads(
        g, y, base + ".self_attn", ("q_proj", "k_proj", "v_proj"), heads, d, bias=True
    )
    y = g.rows(g.attention(q, k, v, d), width)
    x = g.binary(x, g.linear(y, base + ".self_attn.out_proj", bias=True), EW.SUM)
    y = g.norm(x, base + ".layer_norm2", eps, centered=True)
    y = _gelu(g, g.linear(y, base + ".mlp.fc1", bias=True))
    return g.binary(x, g.linear(y, base + ".mlp.fc2", bias=True), EW.SUM)


def _perceiver_block(g, x, latents, base, cfg):
    p = base + ".0"
    q_input = g.norm(latents, p + ".latents_layer_norm", 1e-5, centered=True)
    kv_input = g.concat([g.norm(x, p + ".context_layer_norm", 1e-5, centered=True), q_input], 0)
    h, d = cfg.perceiver_heads, cfg.perceiver_head_dim
    q = g.heads(g.linear(q_input, p + ".q_proj"), h, d)
    k, v = _project_heads(g, kv_input, p, ("k_proj", "v_proj"), h, d)
    q = g.norm(q, p + ".q_layer_norm", 1e-5, centered=True)
    k = g.norm(k, p + ".k_layer_norm", 1e-5, centered=True)
    y = g.rows(g.attention(q, k, v, d), h * d)
    latents = g.binary(latents, g.linear(y, p + ".output_proj"), EW.SUM)
    p = base + ".1"
    y = g.norm(latents, p + ".ln", 1e-5, centered=True)
    y = g.activation(g.linear(y, p + ".fc"), trt.ActivationType.RELU)
    return g.binary(latents, g.linear(y, p + ".c_proj"), EW.SUM)


def define_vision(g, cfg, eps):
    p = "model.vision_model"
    width = cfg.vision_width
    size = cfg.image_size
    patch = cfg.patch_size
    pixels = g.net.add_input("pixels", trt.float32, (1, 3, size, size))
    patch_weights = g.weights(p + ".embeddings.patch_embedding.weight")
    g.storage.append(patch_weights)
    kernel = trt.Weights(trt.bfloat16, patch_weights.ctypes.data, patch_weights.size)
    layer = g.net.add_convolution_nd(g.cast(pixels, trt.bfloat16), width, (patch, patch), kernel)
    layer.stride_nd = (patch, patch)
    patches = g.reshape(layer.get_output(0), (width, cfg.vision_tokens - 1), after=(1, 0))
    cls = g.constant(g.weights(p + ".embeddings.class_embedding"), (1, width))
    pos = g.parameter(p + ".embeddings.position_embedding", 2)
    x = g.binary(g.concat([cls, patches], 0), pos, EW.SUM)
    x = g.norm(x, p + ".pre_layrnorm", eps, centered=True)
    for layer in range(cfg.vision_layers):
        x = _vision_layer(g, x, f"{p}.encoder.layers.{layer}", cfg, eps)

    # The CLIP post norm is specific to its pooled output. IDEFICS takes all encoder rows.
    p = "model.perceiver_resampler"
    latents = g.constant(g.weights(p + ".latents"))
    for layer in range(cfg.perceiver_depth):
        latents = _perceiver_block(g, x, latents, f"{p}.blocks.{layer}", cfg)
    g.output(g.norm(latents, p + ".layer_norm", 1e-5, centered=True), "image_features")

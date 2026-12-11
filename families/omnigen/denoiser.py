# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly typed OmniGen transformer for a bounded image-edit profile."""

import numpy as np
import tensorrt as trt

from .model import HEADS, TEXT_TOKENS, WIDTH

_VOCABULARY = 32064
_HEAD_DIM = WIDTH // HEADS
_INTERMEDIATE = 8192


def _silu(g, x):
    return g.cast(g.silu_fp32(x), x.dtype)


def _patch(g, latent, height, width, position, key):
    name = f"patch_embedding.{key}_image_proj"
    kernel = g.constant(g.weights[name + ".weight", (WIDTH, 4, 2, 2)], trt.bfloat16)
    bias = g.constant(g.weights[name + ".bias", (WIDTH,)], trt.bfloat16)
    conv = g.net.add_convolution_nd(latent, WIDTH, (2, 2), trt.Weights(), trt.Weights())
    conv.set_input(1, kernel)
    conv.set_input(2, bias)
    conv.stride_nd = (2, 2)
    count = height * width
    rows = g.transpose(g.reshape(conv.get_output(0), (1, WIDTH, count)), (0, 2, 1))
    return g.add(rows, position)


def _time_embedding(g, features, name):
    hidden = g.linear(features, name + ".linear_1", WIDTH)
    return g.linear(_silu(g, hidden), name + ".linear_2", WIDTH)


def _block(g, hidden, mask, cosine, sine, layer):
    name = f"layers.{layer}"
    value = g.rms(hidden, name + ".input_layernorm", 1e-5, round_before_scale=True)
    attention = name + ".self_attn"
    q, k, v = [
        g.heads(g.linear(value, attention + ".to_" + key, WIDTH, bias=False), HEADS)
        for key in ("q", "k", "v")
    ]
    q, k = g.rotary(q, cosine, sine), g.rotary(k, cosine, sine)
    value = g.rows(g.attention(q, k, v, mask=mask))
    hidden = g.add(hidden, g.linear(value, attention + ".to_out.0", WIDTH, bias=False))
    value = g.rms(hidden, name + ".post_attention_layernorm", 1e-5, round_before_scale=True)
    mlp = name + ".mlp"
    gate_up = g.linear(value, mlp + ".gate_up_proj", 2 * _INTERMEDIATE, bias=False)
    gate = g.take(gate_up, -1, 0, _INTERMEDIATE)
    up = g.take(gate_up, -1, _INTERMEDIATE, _INTERMEDIATE)
    return g.add(hidden, g.linear(g.mul(_silu(g, gate), up), mlp + ".down_proj", WIDTH, bias=False))


def build_network(g, height, width):
    latent_h, latent_w = height // 8, width // 8
    patch_h, patch_w = latent_h // 2, latent_w // 2
    image_tokens = patch_h * patch_w
    prefix = image_tokens + TEXT_TOKENS
    sequence = prefix + 1 + image_tokens
    latent_shape = (1, 4, latent_h, latent_w)

    latent = g.cast(g.input("latent", latent_shape), trt.bfloat16)
    source = g.cast(g.input("source", latent_shape), trt.bfloat16)
    ids = g.input("token_ids", (1, prefix), trt.int32)
    slots = g.input("image_slots", (1, prefix), trt.int32)
    cosine = g.input("cosine", (1, 1, sequence, _HEAD_DIM))
    sine = g.input("sine", (1, 1, sequence, _HEAD_DIM))
    mask = g.input("attention_mask", (1, 1, sequence, sequence))
    timestep = g.cast(g.input("timestep_embedding", (1, 1, 256)), trt.bfloat16)

    grid = g.weights["patch_embedding.pos_embed", (1, 192 * 192, WIDTH)].reshape(192, 192, WIDTH)
    y, x = (192 - patch_h) // 2, (192 - patch_w) // 2
    pos = g.constant(grid[y:y + patch_h, x:x + patch_w].reshape(1, image_tokens, WIDTH), trt.bfloat16)
    source = _patch(g, source, patch_h, patch_w, pos, "input")
    latent = _patch(g, latent, patch_h, patch_w, pos, "output")
    embedding = g.constant(g.weights["embed_tokens.weight", (_VOCABULARY, WIDTH)], trt.bfloat16)
    text = g.gather(embedding, ids, 0)
    slot_mask = g.binary(trt.ElementWiseOperation.LESS, g.constant(np.full((1, 1), -1), trt.int32), slots)
    # Convert text's sentinel to an in-range index before the gather.
    valid_slots = g.binary(trt.ElementWiseOperation.MAX, slots, g.constant(np.zeros((1, 1)), trt.int32))
    image = g.gather(g.reshape(source, (image_tokens, WIDTH)), valid_slots, 0)
    condition = g.net.add_select(g.reshape(slot_mask, (1, prefix, 1)), image, text).get_output(0)
    time_token = _time_embedding(g, timestep, "time_token")
    hidden = g.concat([condition, time_token, latent], 1)

    for layer in range(32):
        hidden = _block(g, hidden, mask, cosine, sine, layer)

    hidden = g.take(hidden, 1, prefix + 1, image_tokens)
    hidden = g.rms(hidden, "norm", 1e-5, round_before_scale=True)
    time = _time_embedding(g, timestep, "t_embedder")
    affine = g.linear(_silu(g, time), "norm_out.linear", 2 * WIDTH)
    shift = g.take(affine, -1, 0, WIDTH)
    scale = g.take(affine, -1, WIDTH, WIDTH)
    hidden = g.layer_norm(hidden, 1e-6)
    hidden = g.add(g.mul(hidden, g.add(g.scalar(1.0, scale), scale)), shift)
    hidden = g.linear(hidden, "proj_out", 16)
    patches = g.reshape(hidden, (1, patch_h, patch_w, 2, 2, 4))
    g.output(g.reshape(g.transpose(patches, (0, 5, 1, 3, 2, 4)), latent_shape), "velocity")

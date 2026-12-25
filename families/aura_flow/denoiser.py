# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""AuraFlow latent patch denoiser supporting FP32/BF16, fused QKV/SwiGLU, and batch [1, 2] CFG."""

from __future__ import annotations

import math

import numpy as np
import tensorrt as trt

from .geometry import centered_position_indices


def _condition(g, weights, temb, name):
    projected = g.linear(temb, weights[f"{name}.linear.weight"])
    width = projected.shape[-1] // 6
    chunks = g.reshape(projected, (0, 1, 6, width))
    return tuple(g.gather_index(chunks, i, 2) for i in range(6))


def _modulate(g, x, shift, scale):
    return g.add(g.mul(x, g.add(scale, g.scalar(1.0, scale))), shift)


def _ff(g, weights, hidden, name):
    w1 = weights[f"{name}.linear_1.weight"]
    w2 = weights[f"{name}.linear_2.weight"]
    fused_w = np.concatenate([w1, w2], axis=0)
    fused = g.linear(hidden, fused_w, name=f"{name}.linear_1")
    ff_width = w1.shape[0]
    pair = g.reshape(fused, (0, hidden.shape[1], 2, ff_width))
    gate = g.silu(g.gather_index(pair, 0, 2))
    value = g.gather_index(pair, 1, 2)
    return g.linear(g.mul(gate, value), weights[f"{name}.out_projection.weight"], name=f"{name}.out_projection")


def _qkv(g, weights, x, config, names):
    fused_w = np.concatenate([weights[f"{name}.weight"] for name in names], axis=0)
    # The fused query, key and value GEMM is named after the query projection (one shared input).
    fused = g.linear(x, fused_w, name=names[0])
    split = g.reshape(fused, (0, x.shape[1], 3, config.heads, config.head_dim))
    q = g.normalize(g.gather_index(split, 0, 2), 1e-5, center=True)
    k = g.normalize(g.gather_index(split, 1, 2), 1e-5, center=True)
    v = g.gather_index(split, 2, 2)
    return tuple(g.transpose(item, (0, 2, 1, 3)) for item in (q, k, v))


def _finish_block(g, weights, residual, attention, modulation, name):
    _, _, attention_gate, shift, scale, ff_gate = modulation
    updated = g.add(residual, g.mul(attention_gate, attention))
    updated = _modulate(g, g.normalize(updated, 1e-5, center=True), shift, scale)
    return g.add(residual, g.mul(ff_gate, _ff(g, weights, updated, name)))


def _attention(g, qkv, config, context_qkv=None):
    if context_qkv is not None:
        qkv = tuple(g.concat([text, image], axis=2) for text, image in zip(context_qkv, qkv))
    out = g.attention(*qkv, scale=config.head_dim**-0.5)
    return g.reshape(g.transpose(out, (0, 2, 1, 3)), (0, out.shape[2], config.width))


def _joint_block(g, weights, image, text, temb, config, name):
    image_mod = _condition(g, weights, temb, f"{name}.norm1")
    text_mod = _condition(g, weights, temb, f"{name}.norm1_context")
    image_input = _modulate(g, g.normalize(image, 1e-5, center=True), *image_mod[:2])
    text_input = _modulate(g, g.normalize(text, 1e-5, center=True), *text_mod[:2])
    qkv = _qkv(g, weights, image_input, config, [f"{name}.attn.to_{key}" for key in ("q", "k", "v")])
    text_qkv = _qkv(g, weights, text_input, config, [f"{name}.attn.add_{key}_proj" for key in ("q", "k", "v")])
    combined = _attention(g, qkv, config, text_qkv)
    text_length = text.shape[1]
    attended_image = g.linear(g.slice(combined, 1, text_length, image.shape[1]), weights[f"{name}.attn.to_out.0.weight"])
    attended_text = g.linear(g.slice(combined, 1, 0, text_length), weights[f"{name}.attn.to_add_out.weight"])
    return (
        _finish_block(g, weights, image, attended_image, image_mod, f"{name}.ff"),
        _finish_block(g, weights, text, attended_text, text_mod, f"{name}.ff_context"),
    )


def _single_block(g, weights, x, temb, config, name):
    modulation = _condition(g, weights, temb, f"{name}.norm1")
    normed = _modulate(g, g.normalize(x, 1e-5, center=True), *modulation[:2])
    qkv = _qkv(g, weights, normed, config, [f"{name}.attn.to_{key}" for key in ("q", "k", "v")])
    attended = g.linear(_attention(g, qkv, config), weights[f"{name}.attn.to_out.0.weight"])
    return _finish_block(g, weights, x, attended, modulation, f"{name}.ff")


def _timestep(g, weights, timestep):
    # Keep sinusoidal frequencies and MLP in FP32, then cast to the denoiser compute dtype.
    frequencies = np.exp(np.arange(128, dtype=np.float32) * (-math.log(10000.0) / 128))
    angles = g.mul(
        g.mul(timestep, g.scalar(1000.0, timestep)),
        g.constant(frequencies.reshape(1, 1, 128), trt.float32),
    )
    embedding = g.concat([g.unary(angles, trt.UnaryOperation.COS), g.unary(angles, trt.UnaryOperation.SIN)], axis=2)
    first = g.linear(
        embedding,
        weights["time_step_proj.linear_1.weight"],
        weights["time_step_proj.linear_1.bias"],
        dtype=trt.float32,
    )
    out = g.linear(
        g.silu(first),
        weights["time_step_proj.linear_2.weight"],
        weights["time_step_proj.linear_2.bias"],
        dtype=trt.float32,
    )
    return g.cast(out, g.dtype)


def build_denoiser(g, weights, config, height, width, text_length):
    patch = config.patch_size
    rows, columns = height // patch, width // patch
    positions = centered_position_indices(rows, columns, config.positions)
    if height % patch or width % patch:
        raise ValueError("AuraFlow latent dimensions must be divisible by the patch size")
    latents = g.net.add_input("latents", trt.float32, (-1, config.channels, height, width))
    context = g.net.add_input("text_embeddings", trt.float32, (-1, text_length, config.context_dim))
    timestep = g.net.add_input("timestep", trt.float32, (1, 1, 1))

    latents_c = g.cast(latents, g.dtype)
    patches = g.reshape(latents_c, (0, config.channels, rows, patch, columns, patch))
    patches = g.transpose(patches, (0, 2, 4, 1, 3, 5))
    patches = g.reshape(patches, (0, rows * columns, config.channels * patch * patch))
    image = g.linear(patches, weights["pos_embed.proj.weight"], weights["pos_embed.proj.bias"])
    image = g.add(image, g.constant(weights["pos_embed.pos_embed"][:, positions]))

    text = g.linear(g.cast(context, g.dtype), weights["context_embedder.weight"])
    batch_zeros = g.mul(
        g.gather_index(g.gather_index(text, 0, 1, keepdims=True), 0, 2, keepdims=True),
        g.scalar(0.0, text),
    )
    registers = g.add(batch_zeros, g.constant(weights["register_tokens"]))
    text = g.concat([registers, text], axis=1)
    text_length = text.shape[1]
    temb = g.silu(_timestep(g, weights, timestep))

    for index in range(config.joint_layers):
        image, text = _joint_block(g, weights, image, text, temb, config, f"joint_transformer_blocks.{index}")

    combined = g.concat([text, image], axis=1)
    for index in range(config.single_layers):
        combined = _single_block(g, weights, combined, temb, config, f"single_transformer_blocks.{index}")

    image = g.slice(combined, 1, text_length, image.shape[1])
    affine = g.reshape(g.linear(temb, weights["norm_out.linear.weight"]), (0, 1, 2, config.width))
    scale = g.gather_index(affine, 0, 2)
    shift = g.gather_index(affine, 1, 2)
    patches = g.linear(_modulate(g, image, shift, scale), weights["proj_out.weight"])
    patches = g.reshape(patches, (0, rows, columns, patch, patch, config.channels))
    image = g.transpose(patches, (0, 5, 1, 3, 2, 4))
    g.output(g.cast(g.reshape(image, (0, config.channels, height, width)), trt.float32), "noise_prediction")

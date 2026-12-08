# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""AuraFlow latent patch denoiser following Diffusers AuraFlowTransformer2DModel."""

import math

import numpy as np
import tensorrt as trt

from .geometry import centered_position_indices


def _condition(g, weights, temb, name):
    projected = g.linear(temb, weights[f"{name}.linear.weight"])
    width = projected.shape[-1] // 6
    return tuple(g.slice(projected, -1, i * width, width) for i in range(6))


def _modulate(g, x, shift, scale):
    return g.add(g.mul(x, g.add(scale, g.scalar(1.0, scale))), shift)


def _ff(g, weights, hidden, name):
    gate = g.silu(g.linear(hidden, weights[f"{name}.linear_1.weight"]))
    value = g.linear(hidden, weights[f"{name}.linear_2.weight"])
    return g.linear(g.mul(gate, value), weights[f"{name}.out_projection.weight"])


def _qkv(g, weights, x, config, names):
    q, k, v = (
        g.reshape(g.linear(x, weights[f"{name}.weight"]), (1, x.shape[1], config.heads, config.head_dim))
        for name in names
    )
    q = g.normalize(q, 1e-5, center=True)
    k = g.normalize(k, 1e-5, center=True)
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
    return g.reshape(g.transpose(out, (0, 2, 1, 3)), (1, out.shape[2], config.width))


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
    # The engine takes Diffusers' normalized timestep, which the sinusoid rescales by 1000.
    frequencies = np.exp(np.arange(128, dtype=np.float32) * (-math.log(10000.0) / 128))
    angles = g.mul(g.mul(timestep, g.scalar(1000.0, timestep)), g.constant(frequencies.reshape(1, 1, 128)))
    embedding = g.concat([g.unary(angles, trt.UnaryOperation.COS), g.unary(angles, trt.UnaryOperation.SIN)], axis=2)
    first = g.linear(embedding, weights["time_step_proj.linear_1.weight"], weights["time_step_proj.linear_1.bias"])
    return g.linear(
        g.silu(first), weights["time_step_proj.linear_2.weight"], weights["time_step_proj.linear_2.bias"]
    )


def build_denoiser(g, weights, config, height, width, text_length):
    patch = config.patch_size
    rows, columns = height // patch, width // patch
    positions = centered_position_indices(rows, columns, config.positions)
    if height % patch or width % patch:
        raise ValueError("AuraFlow latent dimensions must be divisible by the patch size")
    latents = g.net.add_input("latents", trt.float32, (1, config.channels, height, width))
    context = g.net.add_input("text_embeddings", trt.float32, (1, text_length, config.context_dim))
    timestep = g.net.add_input("timestep", trt.float32, (1, 1, 1))

    patches = g.reshape(latents, (1, config.channels, rows, patch, columns, patch))
    patches = g.transpose(patches, (0, 2, 4, 1, 3, 5))
    patches = g.reshape(patches, (1, rows * columns, config.channels * patch * patch))
    image = g.linear(patches, weights["pos_embed.proj.weight"], weights["pos_embed.proj.bias"])
    image = g.add(image, g.constant(weights["pos_embed.pos_embed"][:, positions]))
    text = g.linear(context, weights["context_embedder.weight"])
    text = g.concat([g.constant(weights["register_tokens"]), text], axis=1)
    text_length = text.shape[1]
    temb = g.silu(_timestep(g, weights, timestep))

    for index in range(config.joint_layers):
        image, text = _joint_block(g, weights, image, text, temb, config, f"joint_transformer_blocks.{index}")

    combined = g.concat([text, image], axis=1)
    for index in range(config.single_layers):
        combined = _single_block(g, weights, combined, temb, config, f"single_transformer_blocks.{index}")

    image = g.slice(combined, 1, text_length, image.shape[1])
    affine = g.linear(temb, weights["norm_out.linear.weight"])
    scale = g.slice(affine, -1, 0, config.width)
    shift = g.slice(affine, -1, config.width, config.width)
    patches = g.linear(_modulate(g, image, shift, scale), weights["proj_out.weight"])
    patches = g.reshape(patches, (1, rows, columns, patch, patch, config.channels))
    image = g.transpose(patches, (0, 5, 1, 3, 2, 4))
    g.output(g.reshape(image, (1, config.channels, height, width)), "noise_prediction")

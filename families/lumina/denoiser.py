# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly typed Lumina-Next DiT graph for the 1024-pixel profile."""

import numpy as np
import tensorrt as trt

from .checkpoint import LATENT_SIZE, TEXT_LENGTH, TEXT_WIDTH
from .positions import MASKED_SCORE, image_rotary

GRID = LATENT_SIZE // 2
PATCHES = GRID**2
HEADS = 32
HEAD_WIDTH = 72
WIDTH = HEADS * HEAD_WIDTH
EPS = 1e-5


def _rotary(g, value, cos, sin):
    dtype = value.dtype
    x = g.cast(value, trt.float32)
    shape = (*value.shape[:-1], HEAD_WIDTH // 2, 2)
    paired = g.reshape(x, shape)
    slice_shape = (*shape[:-1], 1)
    real = g.reshape(g.slice(paired, (0, 0, 0, 0, 0), slice_shape), shape[:-1])
    imag = g.reshape(g.slice(paired, (0, 0, 0, 0, 1), slice_shape), shape[:-1])
    real_rotated = g.sub(g.mul(real, cos), g.mul(imag, sin))
    imag_rotated = g.add(g.mul(imag, cos), g.mul(real, sin))
    result = g.concat(
        (g.reshape(real_rotated, slice_shape), g.reshape(imag_rotated, slice_shape)), 4
    )
    return g.cast(g.reshape(result, value.shape), dtype)


def _heads(g, tensor, count):
    return g.transpose(g.reshape(tensor, (1, tensor.shape[1], count, HEAD_WIDTH)), (0, 2, 1, 3))


def _expand_kv(g, tensor):
    # Expand each grouped key or value head into its four query heads.
    length = tensor.shape[2]
    groups = g.reshape(tensor, (1, 8, 1, length, HEAD_WIDTH))
    repeated = g.network.add_slice(
        groups, (0, 0, 0, 0, 0), (1, 8, 4, length, HEAD_WIDTH), (1, 1, 0, 1, 1)
    ).get_output(0)
    return g.reshape(repeated, (1, HEADS, length, HEAD_WIDTH))


def _attention(g, w, query, source, name, cos, sin, bias):
    q = g.project(query, w, name + ".to_q", WIDTH)
    k = g.project(source, w, name + ".to_k", 8 * HEAD_WIDTH)
    v = g.project(source, w, name + ".to_v", 8 * HEAD_WIDTH)
    q = _heads(g, g.norm(q, w, name + ".norm_q", EPS), HEADS)
    k = _heads(g, g.norm(k, w, name + ".norm_k", EPS), 8)
    q = _rotary(g, q, cos, sin)
    if bias is None:
        k = _rotary(g, k, cos, sin)
    v = _heads(g, v, 8)
    return g.cast(g.attention(q, _expand_kv(g, k), _expand_kv(g, v), bias), g.dtype)


def _condition(g, w, text, mask, timestep):
    prefix = "time_caption_embed."
    float_text = g.cast(text, trt.float32)
    masked_text = g.mul(float_text, mask)
    summed = g.network.add_reduce(masked_text, trt.ReduceOperation.SUM, 1 << 1, True).get_output(0)
    count = g.network.add_reduce(mask, trt.ReduceOperation.SUM, 1 << 1, True).get_output(0)
    pooled = g.cast(g.div(summed, count), g.dtype)
    pooled = g.norm(pooled, w, prefix + "caption_embedder.0", EPS)
    caption = g.project(pooled, w, prefix + "caption_embedder.1", 1024, bias=True)

    powers = -np.log(10000.0) * np.arange(128, dtype=np.float32) / np.float32(128)
    frequency = g.constant(np.exp(powers).reshape(1, 1, 128), trt.float32)
    phases = g.mul(timestep, frequency)
    time = g.concat(
        (g.unary(phases, trt.UnaryOperation.COS), g.unary(phases, trt.UnaryOperation.SIN)), 2
    )
    time_prefix = prefix + "timestep_embedder."
    time = g.project(g.cast(time, g.dtype), w, time_prefix + "linear_1", 1024, bias=True)
    time = g.project(g.silu(time), w, time_prefix + "linear_2", 1024, bias=True)
    return g.silu(g.add(caption, time))


def _scaled(g, state, scale):
    return g.mul(state, g.add(scale, g.scalar(1, scale)))


def _tanh(g, value):
    return g.cast(g.activation(g.cast(value, trt.float32), trt.ActivationType.TANH), value.dtype)


def _block(g, w, x, text, condition, cos, sin, bias, scope):
    modulation = g.project(condition, w, scope + ".norm1.linear", 4 * WIDTH, bias=True)
    sa_scale, sa_gate, ff_scale, ff_gate = (
        g.slice(modulation, (0, 0, index * WIDTH), (1, 1, WIDTH)) for index in range(4)
    )
    query = _scaled(g, g.norm(x, w, scope + ".norm1.norm", EPS, rms=True), sa_scale)
    source = g.norm(text, w, scope + ".norm1_context", EPS, rms=True)

    self_attention = _attention(g, w, query, query, scope + ".attn1", cos, sin, None)
    cross_attention = _attention(g, w, query, source, scope + ".attn2", cos, sin, bias)
    cross_gate = w.get(scope + ".gate", (HEADS,)).reshape(1, HEADS, 1, 1)
    mixed = g.add(self_attention, g.mul(cross_attention, _tanh(g, g.constant(cross_gate))))
    combined = g.reshape(g.transpose(mixed, (0, 2, 1, 3)), (1, PATCHES, WIDTH))
    projected = g.project(combined, w, scope + ".attn2.to_out.0", WIDTH)
    norm = g.norm(projected, w, scope + ".norm2", EPS, rms=True)
    x = g.add(x, g.mul(_tanh(g, sa_gate), norm))

    ff_input = _scaled(g, g.norm(x, w, scope + ".ffn_norm1", EPS, rms=True), ff_scale)
    ff = scope + ".feed_forward."
    a = g.project(ff_input, w, ff + "linear_1", 6144)
    b = g.project(ff_input, w, ff + "linear_3", 6144)
    # The SwiGLU product is evaluated in FP32 and rounded once to BF16, the type
    # Diffusers feeds the output projection; an FP32 GEMM here costs about a quarter of the call.
    ff_output = g.project(g.cast(g.swiglu(a, b), g.dtype), w, ff + "linear_2", WIDTH)
    return g.add(
        x, g.mul(_tanh(g, ff_gate), g.norm(ff_output, w, scope + ".ffn_norm2", EPS, rms=True))
    )


def build_denoiser(g, w):
    latents = g.network.add_input("latents", trt.float32, (1, 4, LATENT_SIZE, LATENT_SIZE))
    text = g.network.add_input("text_embeddings", trt.float32, (1, TEXT_LENGTH, TEXT_WIDTH))
    mask = g.network.add_input("text_mask", trt.float32, (1, TEXT_LENGTH, 1))
    timestep = g.network.add_input("timestep", trt.float32, (1, 1, 1))
    text = g.cast(text, g.dtype)
    condition = _condition(g, w, text, mask, timestep)
    bias = g.mul(g.sub(g.scalar(1, mask), mask), g.scalar(MASKED_SCORE, mask))
    bias = g.reshape(bias, (1, 1, 1, TEXT_LENGTH))
    cos, sin = (g.constant(arr, trt.float32) for arr in image_rotary())

    x = g.reshape(g.cast(latents, g.dtype), (1, 4, GRID, 2, GRID, 2))
    x = g.reshape(g.transpose(x, (0, 2, 4, 1, 3, 5)), (1, PATCHES, 16))
    x = g.project(x, w, "patch_embedder.proj", WIDTH, bias=True)
    for layer in range(24):
        x = _block(g, w, x, text, condition, cos, sin, bias, f"layers.{layer}")
    scale = g.project(condition, w, "norm_out.linear_1", WIDTH, bias=True)
    x = g.project(_scaled(g, g.layer_norm(x, 1e-6), scale), w, "norm_out.linear_2", 32, bias=True)
    x = g.reshape(
        g.transpose(g.reshape(x, (1, GRID, GRID, 2, 2, 8)), (0, 5, 1, 3, 2, 4)),
        (1, 8, LATENT_SIZE, LATENT_SIZE),
    )
    velocity = g.slice(x, (0, 0, 0, 0), (1, 4, LATENT_SIZE, LATENT_SIZE))
    g.output(velocity, "velocity")

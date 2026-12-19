# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Qwen2.5-VL image patch encoder and non-autoregressive prompt encoder."""

import numpy as np
import tensorrt as trt

VISION_WIDTH = 1280
TEXT_WIDTH = 3584


def _swiglu(g, x, key, width, *, bias):
    gate = g.linear(x, key + ".gate_proj", width, bias=bias)
    up = g.linear(x, key + ".up_proj", width, bias=bias)
    gate = g.silu_fp32(gate)
    product = g.mul(gate, g.cast(up, trt.float32))
    out = g.linear(product, key + ".down_proj", x.shape[-1], bias=bias, compute=trt.float32)
    return g.cast(out, x.dtype)


def _vision_positions(grid_height, grid_width):
    # Qwen2.5-VL packs each 2x2 merger tile contiguously.
    y, x = np.indices((grid_height, grid_width), dtype=np.int32)
    y, x = (v.reshape(grid_height // 2, 2, grid_width // 2, 2).transpose(0, 2, 1, 3).ravel()
            for v in (y, x))
    frequency = 10_000.0 ** (-np.arange(0, 40, 2, dtype=np.float32) / 40)
    phase = np.concatenate((y[:, None] * frequency, x[:, None] * frequency), axis=-1)
    phase = np.concatenate((phase, phase), axis=-1).astype(np.float32)
    window = (y // 8) * ((grid_width + 7) // 8) + x // 8
    mask = np.where(window[:, None] == window[None, :], 0.0, -np.inf).astype(np.float32)
    return np.cos(phase)[None, None], np.sin(phase)[None, None], mask[None, None]


def build_vision(g, height, width):
    grid_h, grid_w = height // 14, width // 14
    count = grid_h * grid_w
    pixels = g.input("patches", (1, count, 3 * 2 * 14 * 14))
    weight = g.weights["visual.patch_embed.proj.weight", (VISION_WIDTH, 3, 2, 14, 14)]
    weight = g.constant(weight.reshape(1, VISION_WIDTH, -1), trt.bfloat16)
    x = g.matmul(g.cast(pixels, trt.bfloat16), weight, transpose_rhs=True)
    cos, sin, window = [g.constant(v) for v in _vision_positions(grid_h, grid_w)]

    for i in range(32):
        key = f"visual.blocks.{i}"
        h = g.rms(x, key + ".norm1", 1e-6, round_before_scale=True)
        qkv = g.linear(h, key + ".attn.qkv", 3 * VISION_WIDTH)
        q, k, v = [g.heads(g.take(qkv, -1, j * VISION_WIDTH, VISION_WIDTH), 16) for j in range(3)]
        q, k = [g.rotary(v, cos, sin, adjacent=False) for v in (q, k)]
        mask = None if i in (7, 15, 23, 31) else window
        h = g.rows(g.attention(q, k, v, mask=mask, fp32_scores=True))
        x = g.add(x, g.linear(h, key + ".attn.proj", VISION_WIDTH))
        x = g.add(x, _swiglu(g, g.rms(x, key + ".norm2", 1e-6, round_before_scale=True),
                             key + ".mlp", 3420, bias=True))

    h = g.rms(x, "visual.merger.ln_q", 1e-6, round_before_scale=True)
    h = g.reshape(h, (1, count // 4, 4 * VISION_WIDTH))
    h = g.gelu(g.linear(h, "visual.merger.mlp.0", 4 * VISION_WIDTH), approximate=False)
    g.output(g.linear(h, "visual.merger.mlp.2", TEXT_WIDTH), "vision_features")


def _text_rotary(graph, value, cosine, sine):
    # Qwen exposes its rotary tables in the query dtype. Keep the
    # subsequent multiply and addition in FP32.
    cosine = graph.cast(graph.cast(cosine, value.dtype), trt.float32)
    sine = graph.cast(graph.cast(sine, value.dtype), trt.float32)
    return graph.rotary(value, cosine, sine, adjacent=False)


def build_text(g, length, image_start, image_count, suffix_length):
    tokens = g.input("token_ids", (1, length), trt.int32)
    vision = g.cast(g.input("vision_features", (1, image_count, TEXT_WIDTH)), trt.bfloat16)
    mask = g.input("causal_mask", (1, 1, 1, length, length))
    cos, sin = (g.input(name, (1, 1, length, 128)) for name in ("rope_cos", "rope_sin"))
    table = g.constant(g.weights["model.embed_tokens.weight", (152064, TEXT_WIDTH)], trt.bfloat16)
    visual_end = image_start + image_count
    before = g.take(tokens, 1, 0, image_start)
    after = g.take(tokens, 1, visual_end, length - visual_end)
    x = g.concat([g.gather(table, before, 0), vision, g.gather(table, after, 0)], 1)

    for i in range(28):
        key = f"model.layers.{i}"
        h = g.rms(x, key + ".input_layernorm", 1e-6, round_before_scale=True)
        attention = key + ".self_attn"
        q = g.heads(g.linear(h, attention + ".q_proj", TEXT_WIDTH), 28)
        k = g.heads(g.linear(h, attention + ".k_proj", 512), 4)
        v = g.heads(g.linear(h, attention + ".v_proj", 512), 4)
        q, k = (_text_rotary(g, t, cos, sin) for t in (q, k))
        q = g.reshape(q, (1, 4, 7, length, 128))
        k, v = (g.reshape(t, (1, 4, 1, length, 128)) for t in (k, v))
        h = g.attention(q, k, v, mask=mask, fp32_scores=True)
        h = g.rows(g.reshape(h, (1, 28, length, 128)))
        x = g.add(x, g.linear(h, attention + ".o_proj", TEXT_WIDTH, bias=False))
        h = g.rms(x, key + ".post_attention_layernorm", 1e-6, round_before_scale=True)
        x = g.add(x, _swiglu(g, h, key + ".mlp", 18944, bias=False))

    x = g.rms(x, "model.norm", 1e-6, round_before_scale=True)
    # Retain the vision start marker, image tokens, vision end and padded instruction.
    begin = image_start - 1
    g.output(g.take(x, 1, begin, length - begin - suffix_length), "text_features")

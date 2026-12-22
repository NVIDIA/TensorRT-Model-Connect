# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Gemma 2's penultimate hidden state for Lumina 2 text conditioning."""

import numpy as np

from .geometry import gemma_rope


_WIDTH = 2304
_INNER = 9216
_HEAD = 256
_HEADS = 8
_KV_HEADS = 4
_LAYERS = 25


def encoder_shapes():
    shapes = {"embed_tokens.weight": (256000, _WIDTH)}
    for index in range(_LAYERS):
        name = f"layers.{index}"
        for norm in ("input", "post_attention", "pre_feedforward", "post_feedforward"):
            shapes[f"{name}.{norm}_layernorm.weight"] = (_WIDTH,)
        for proj, heads in (("q", _HEADS), ("k", _KV_HEADS), ("v", _KV_HEADS)):
            shapes[f"{name}.self_attn.{proj}_proj.weight"] = (heads * _HEAD, _WIDTH)
        shapes[f"{name}.self_attn.o_proj.weight"] = (_WIDTH, _HEADS * _HEAD)
        shapes[f"{name}.mlp.gate_proj.weight"] = (_INNER, _WIDTH)
        shapes[f"{name}.mlp.up_proj.weight"] = (_INNER, _WIDTH)
        shapes[f"{name}.mlp.down_proj.weight"] = (_WIDTH, _INNER)
    return shapes


def _gelu(g, x):
    import tensorrt as trt

    # Gemma 2 uses the tanh approximation in its gated feed-forward network.
    square = g.mul(x, x)
    inner = g.mul(x, g.add(g.scalar(1.0, x), g.mul(g.scalar(0.044715, x), square)))
    tanh = g.act(g.mul(g.scalar(np.sqrt(2.0 / np.pi), x), inner), trt.ActivationType.TANH)
    return g.mul(x, g.mul(g.scalar(0.5, x), g.add(g.scalar(1.0, x), tanh)))


def _attention(g, weights, x, cos, sin, mask, name):
    import tensorrt as trt

    length = x.shape[1]
    qkv = []
    for proj, heads in (("q", _HEADS), ("k", _KV_HEADS), ("v", _KV_HEADS)):
        vector = g.reshape(g.linear(x, weights[f"{name}.{proj}_proj.weight"]), (1, length, heads, _HEAD))
        if proj != "v":
            vector = g.rope(vector, cos, sin, interleaved=False)
        vector = g.transpose(vector, (0, 2, 1, 3))
        qkv.append(vector if proj == "q" else g.repeat_heads(vector, _HEADS))
    q, k, v = qkv
    # Gemma applies softcapping before the additive causal mask.
    q = g.mul(q, g.scalar(_HEAD ** -0.5 / 50.0, q))
    logits = g.net.add_matrix_multiply(q, trt.MatrixOperation.NONE, k, trt.MatrixOperation.TRANSPOSE).get_output(0)
    logits = g.mul(g.scalar(50.0, logits), g.act(logits, trt.ActivationType.TANH))
    softmax = g.net.add_softmax(g.add(logits, g.cast(mask, logits.dtype)))
    softmax.axes = 1 << 3
    out = g.net.add_matrix_multiply(softmax.get_output(0), trt.MatrixOperation.NONE,
                                    v, trt.MatrixOperation.NONE).get_output(0)
    out = g.reshape(g.transpose(out, (0, 2, 1, 3)), (1, length, _HEADS * _HEAD))
    return g.linear(out, weights[f"{name}.o_proj.weight"])


def build_encoder(g, weights, length):
    import tensorrt as trt

    ids = g.net.add_input("input_ids", trt.int32, (1, length))
    embedding = g.constant(weights["embed_tokens.weight"], g.dtype)
    x = g.net.add_gather(embedding, ids, 0).get_output(0)
    x = g.mul(x, g.scalar(np.sqrt(_WIDTH), x))
    cos, sin = (g.constant(value) for value in gemma_rope(length))
    # Right padding only follows all live tokens, so a causal mask suffices for
    # every context state consumed by the denoiser. The full supported sequence
    # is shorter than Gemma 2's 4096-token sliding window.
    mask = g.constant(np.where(np.tri(length, dtype=bool), 0.0, -np.inf).reshape(1, 1, length, length))
    for index in range(_LAYERS):
        name = f"layers.{index}"
        h = g.rms(x, weights[f"{name}.input_layernorm.weight"], 1e-6, offset=1.0)
        h = _attention(g, weights, h, cos, sin, mask, f"{name}.self_attn")
        x = g.add(x, g.rms(h, weights[f"{name}.post_attention_layernorm.weight"], 1e-6, offset=1.0))
        h = g.rms(x, weights[f"{name}.pre_feedforward_layernorm.weight"], 1e-6, offset=1.0)
        gate = _gelu(g, g.linear(h, weights[f"{name}.mlp.gate_proj.weight"]))
        h = g.linear(g.mul(gate, g.linear(h, weights[f"{name}.mlp.up_proj.weight"])),
                     weights[f"{name}.mlp.down_proj.weight"])
        x = g.add(x, g.rms(h, weights[f"{name}.post_feedforward_layernorm.weight"], 1e-6, offset=1.0))
    g.output(x, "text_embeddings")

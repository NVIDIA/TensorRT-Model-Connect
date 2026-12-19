# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""HunyuanDiT's dual-text-conditioned denoiser supporting batch=1 and batched-CFG batch=2."""

from __future__ import annotations

import ml_dtypes
import numpy as np
import tensorrt as trt

from .checkpoint import BERT_TOKENS, IMAGE_SIZE, LATENT_SIZE, T5_TOKENS, ComponentWeights
from .graph_ops import Graph
from .positions import GRID, image_rotary, timestep_features

WIDTH = 1408
HEADS = 16
TEXT_WIDTH = 1024
T5_WIDTH = 2048
BLOCKS = 40


def _heads(g: Graph, x: trt.ITensor, heads: int) -> trt.ITensor:
    _, length, width = x.shape
    return g.transpose(g.reshape(x, (0, length, heads, width // heads)), (0, 2, 1, 3))


def _attend(g: Graph, q: trt.ITensor, k: trt.ITensor, v: trt.ITensor) -> trt.ITensor:
    _, heads, length, head_dim = q.shape
    x = g.fused_attention(q, k, v)
    return g.reshape(g.transpose(x, (0, 2, 1, 3)), (0, length, heads * head_dim))


def _rotary(g: Graph, x: trt.ITensor, cosine: trt.ITensor, sine: trt.ITensor) -> trt.ITensor:
    _, heads, length, width = x.shape
    x32 = g.cast(x, trt.float32)
    pairs = g.reshape(x32, (0, heads, length, width // 2, 2))
    real = g.gather_index(pairs, 0, 4, keepdims=True)
    imag = g.gather_index(pairs, 1, 4, keepdims=True)
    rotated = g.concat([g.unary(imag, trt.UnaryOperation.NEG), real], 4)
    rotated = g.reshape(rotated, (0, heads, length, width))
    return g.cast(g.add(g.mul(x32, cosine), g.mul(rotated, sine)), x.dtype)


def build_denoiser_network(g: Graph, w: ComponentWeights, quant=None) -> None:
    """Define the denoiser; ``quant`` (a ``quantization.QuantContext``) makes its projections FP8."""
    n = g.network
    latent = n.add_input("latents", trt.float32, (-1, 4, LATENT_SIZE, LATENT_SIZE))
    bert = n.add_input("bert", trt.float32, (-1, BERT_TOKENS, TEXT_WIDTH))
    t5 = n.add_input("t5", trt.float32, (-1, T5_TOKENS, T5_WIDTH))
    mask = n.add_input("text_mask", trt.int32, (-1, BERT_TOKENS + T5_TOKENS, 1))
    timestep = n.add_input("timestep", trt.int32, (1,))

    def linear(x: trt.ITensor, name: str) -> trt.ITensor:
        if quant is not None and quant.quantized(name):
            return quant.linear(g, x, w[f"{name}.weight"], w[f"{name}.bias"], name)
        return g.linear(x, w[f"{name}.weight"], w[f"{name}.bias"])

    def norm(x: trt.ITensor, name: str) -> trt.ITensor:
        return g.layer_norm(x, 1e-6, (w[f"{name}.weight"], w[f"{name}.bias"]))

    def embed(x: trt.ITensor, name: str) -> trt.ITensor:
        return linear(g.silu(linear(x, f"{name}.linear_1")), f"{name}.linear_2")

    t5 = g.cast(t5, g.dtype)
    root = "time_extra_emb"
    pool = f"{root}.pooler"
    mean = g.cast(g.mean(g.cast(t5, trt.float32), 1), g.dtype)
    pooled_input = g.add(
        g.concat([mean, t5], 1), g.constant(w[f"{pool}.positional_embedding"][None])
    )
    pooled_query = g.gather_index(pooled_input, 0, 1, keepdims=True)
    q = _heads(g, linear(pooled_query, f"{pool}.q_proj"), 8)
    k = _heads(g, linear(pooled_input, f"{pool}.k_proj"), 8)
    v = _heads(g, linear(pooled_input, f"{pool}.v_proj"), 8)
    pool_ctx = g.reshape(g.transpose(g.explicit_attention(q, k, v), (0, 2, 1, 3)), (0, 1, T5_WIDTH))
    pooled = g.reshape(linear(pool_ctx, f"{pool}.c_proj"), (0, TEXT_WIDTH))

    size = timestep_features(np.array([1024, 1024, IMAGE_SIZE, IMAGE_SIZE, 0, 0])).reshape(
        1, 6 * 256
    )
    style = g.constant(w[f"{root}.style_embedder.weight"])
    batch_zeros = g.mul(g.gather_index(pooled, 0, 1, keepdims=True), g.scalar(0.0, pooled))
    size_b = g.add(batch_zeros, g.constant(size))
    style_b = g.add(batch_zeros, style)
    extra = embed(g.concat([pooled, size_b, style_b], 1), f"{root}.extra_embedder")
    steps = np.arange(1000, dtype=np.float32).astype(ml_dtypes.bfloat16).astype(np.float32)
    table = g.constant(timestep_features(steps))
    time_features = n.add_gather(table, timestep, 0).get_output(0)
    time = g.add(embed(time_features, f"{root}.timestep_embedder"), extra)
    time = g.reshape(time, (0, 1, WIDTH))
    time_gate = g.silu(time)

    projected = embed(t5, "text_embedder")
    context = g.concat([g.cast(bert, g.dtype), projected], 1)
    zero = g.constant(np.zeros((1, 1, 1), np.int32), trt.int32)
    valid = n.add_elementwise(mask, zero, trt.ElementWiseOperation.GREATER).get_output(0)
    padding = g.constant(w["text_embedding_padding"][None])
    context = n.add_select(valid, context, padding).get_output(0)
    cosine, sine = (g.constant(item, trt.float32) for item in image_rotary())

    def attention(
        query: trt.ITensor, source: trt.ITensor, name: str, self_attention: bool
    ) -> trt.ITensor:
        q = norm(_heads(g, linear(query, f"{name}.to_q"), HEADS), f"{name}.norm_q")
        k = norm(_heads(g, linear(source, f"{name}.to_k"), HEADS), f"{name}.norm_k")
        v = _heads(g, linear(source, f"{name}.to_v"), HEADS)
        q = _rotary(g, q, cosine, sine)
        if self_attention:
            k = _rotary(g, k, cosine, sine)
        return linear(_attend(g, q, k, v), f"{name}.to_out.0")

    x = g.conv2d(
        g.cast(latent, g.dtype), w["pos_embed.proj.weight"], w["pos_embed.proj.bias"], 0, stride=2
    )
    x = g.transpose(g.reshape(x, (0, WIDTH, GRID * GRID)), (0, 2, 1))
    skips = []
    for index in range(BLOCKS):
        name = f"blocks.{index}"
        if index > BLOCKS // 2:
            x = linear(
                norm(g.concat([x, skips.pop()], 2), f"{name}.skip_norm"), f"{name}.skip_linear"
            )
        query = g.add(norm(x, f"{name}.norm1.norm"), linear(time_gate, f"{name}.norm1.linear"))
        x = g.add(x, attention(query, query, f"{name}.attn1", True))
        x = g.add(x, attention(norm(x, f"{name}.norm2"), context, f"{name}.attn2", False))
        hidden = g.gelu_tanh(linear(norm(x, f"{name}.norm3"), f"{name}.ff.net.0.proj"))
        x = g.add(x, linear(hidden, f"{name}.ff.net.2"))
        if index < BLOCKS // 2 - 1:
            skips.append(x)

    modulation = g.reshape(linear(time_gate, "norm_out.linear"), (0, 1, 2, WIDTH))
    scale = g.gather_index(modulation, 0, 2)
    shift = g.gather_index(modulation, 1, 2)
    x = g.layer_norm(x, 1e-6)
    x = g.add(g.mul(x, g.add(scale, g.scalar(1.0, scale))), shift)
    x = g.reshape(linear(x, "proj_out"), (0, GRID, GRID, 2, 2, 8))
    x = g.reshape(g.transpose(x, (0, 5, 1, 3, 2, 4)), (0, 2, 4, LATENT_SIZE, LATENT_SIZE))
    velocity = g.cast(g.gather_index(x, 0, 1), trt.float32)
    velocity.name = "velocity"
    n.mark_output(velocity)

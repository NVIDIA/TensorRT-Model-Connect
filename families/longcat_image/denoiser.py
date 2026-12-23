# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""LongCat dual-stream and single-stream denoiser."""

import numpy as np
import tensorrt as trt

from .rotary import rotary_tables


WIDTH = 3072
HEADS = 24
CONTEXT_WIDTH = 3584
PACKED_CHANNELS = 64


def _modulation(graph, embedding, name, arity):
    values = graph.linear(embedding, name + ".linear", arity * WIDTH)
    return [graph.take(values, -1, i * WIDTH, WIDTH) for i in range(arity)]


def _modulate(graph, hidden, shift, scale):
    hidden = graph.layer_norm(hidden, 1e-6)
    return graph.add(graph.mul(hidden, graph.add(scale, graph.scalar(1.0, scale))), shift)


def _residual(graph, state, update, gate):
    # A single cast at the block output avoids an intermediate rounded product.
    update = graph.mul(graph.cast(update, trt.float32), graph.cast(gate, trt.float32))
    return graph.cast(graph.add(graph.cast(state, trt.float32), update), state.dtype)


def _project_qkv(graph, hidden, name, *, context=False):
    projection = ("add_q_proj", "add_k_proj", "add_v_proj") if context else ("to_q", "to_k", "to_v")
    norms = ("norm_added_q", "norm_added_k") if context else ("norm_q", "norm_k")
    q, k, v = [graph.heads(graph.linear(hidden, f"{name}.{part}", WIDTH), HEADS) for part in projection]
    return graph.rms(q, f"{name}.{norms[0]}", 1e-6), graph.rms(k, f"{name}.{norms[1]}", 1e-6), v


def _attention(graph, qkv, cos, sin):
    q, k, v = qkv
    q = graph.rotary(q, cos, sin, adjacent=True)
    k = graph.rotary(k, cos, sin, adjacent=True)
    return graph.rows(graph.attention(q, k, v))


def _feed_forward(graph, normed, name):
    x = graph.linear(normed, name + ".net.0.proj", 4 * WIDTH)
    return graph.linear(graph.gelu(x, approximate=True), name + ".net.2", WIDTH)


def _dual(graph, text, image, time, cos, sin, index):
    block = f"transformer_blocks.{index}"
    attention = block + ".attn"
    m_text = _modulation(graph, time, block + ".norm1_context", 6)
    m_image = _modulation(graph, time, block + ".norm1", 6)
    qkv_text = _project_qkv(graph, _modulate(graph, text, *m_text[:2]), attention, context=True)
    qkv_image = _project_qkv(graph, _modulate(graph, image, *m_image[:2]), attention)
    qkv = [graph.concat([t, i], 2) for t, i in zip(qkv_text, qkv_image, strict=True)]
    joint = _attention(graph, qkv, cos, sin)
    text_update = graph.linear(graph.take(joint, 1, 0, text.shape[1]), attention + ".to_add_out", WIDTH)
    image_update = graph.linear(
        graph.take(joint, 1, text.shape[1], image.shape[1]), attention + ".to_out.0", WIDTH
    )
    text = _residual(graph, text, text_update, m_text[2])
    image = _residual(graph, image, image_update, m_image[2])
    text_update = _feed_forward(graph, _modulate(graph, text, *m_text[3:5]), block + ".ff_context")
    image_update = _feed_forward(graph, _modulate(graph, image, *m_image[3:5]), block + ".ff")
    return _residual(graph, text, text_update, m_text[5]), _residual(graph, image, image_update, m_image[5])


def _single(graph, hidden, time, cos, sin, index):
    block = f"single_transformer_blocks.{index}"
    shift, scale, gate = _modulation(graph, time, block + ".norm", 3)
    x = _modulate(graph, hidden, shift, scale)
    attention = _attention(graph, _project_qkv(graph, x, block + ".attn"), cos, sin)
    mlp = graph.gelu(graph.linear(x, block + ".proj_mlp", 4 * WIDTH), approximate=True)
    # FP8 builds keep the attention columns of proj_out in BF16 (no FP8 Quantize right after attention).
    projected = graph.split_linear(attention, mlp, block + ".proj_out", WIDTH)
    return _residual(graph, hidden, projected, gate)


def build_network(graph, height, width, text_length):
    rows, columns = height // 16, width // 16
    image_tokens = rows * columns
    image = graph.input("latent_tokens", (1, 2 * image_tokens, PACKED_CHANNELS))
    text = graph.input("text_features", (1, text_length, CONTEXT_WIDTH))
    # The runtime supplies the raw timestep after the reference's input rounding.
    timestep = graph.input("timestep", (1, 1, 1))
    frequency = np.exp(-np.log(10_000.0) * np.arange(128, dtype=np.float32) / 128.0)
    phase = graph.mul(timestep, graph.constant(frequency.reshape(1, 1, 128)))
    time_features = graph.concat([graph.unary(trt.UnaryOperation.COS, phase),
                                  graph.unary(trt.UnaryOperation.SIN, phase)], -1)
    time = graph.linear(graph.cast(time_features, trt.bfloat16), "time_embed.timestep_embedder.linear_1", WIDTH)
    time = graph.linear(graph.cast(graph.silu_fp32(time), trt.bfloat16), "time_embed.timestep_embedder.linear_2", WIDTH)
    time = graph.cast(graph.silu_fp32(time), trt.bfloat16)
    image = graph.linear(graph.cast(image, trt.bfloat16), "x_embedder", WIDTH)
    text = graph.linear(graph.cast(text, trt.bfloat16), "context_embedder", WIDTH)
    cos, sin = [graph.constant(t) for t in rotary_tables(text_length, rows, columns)]

    for i in range(10):
        text, image = _dual(graph, text, image, time, cos, sin, i)
    hidden = graph.concat([text, image], 1)
    for i in range(20):
        hidden = _single(graph, hidden, time, cos, sin, i)

    generated = graph.take(hidden, 1, text_length, image_tokens)
    scale, shift = _modulation(graph, time, "norm_out", 2)
    noise = graph.linear(_modulate(graph, generated, shift, scale), "proj_out", PACKED_CHANNELS)
    graph.output(noise, "noise")

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Latte's interleaved spatial and temporal denoiser."""

from __future__ import annotations

import numpy as np

WIDTH = 1152
HEADS = 16
HEAD_DIM = 72
FRAMES = 16
LATENT_SIDE = 64
PATCH = 2
GRID = LATENT_SIDE // PATCH
PATCHES = GRID * GRID
CHANNELS = 4
TEXT_LENGTH = 120
TEXT_WIDTH = 4096
LAYERS = 28
EPS = 1e-6


def expected_tensors():
    expected = {
        "pos_embed.proj.weight": (WIDTH, CHANNELS, PATCH, PATCH),
        "pos_embed.proj.bias": (WIDTH,),
        "scale_shift_table": (2, WIDTH),
    }

    def linear(name, output, input_width):
        expected[f"{name}.weight"] = (output, input_width)
        expected[f"{name}.bias"] = (output,)

    linear("caption_projection.linear_1", WIDTH, TEXT_WIDTH)
    linear("caption_projection.linear_2", WIDTH, WIDTH)
    linear("adaln_single.emb.timestep_embedder.linear_1", WIDTH, 256)
    linear("adaln_single.emb.timestep_embedder.linear_2", WIDTH, WIDTH)
    linear("adaln_single.linear", 6 * WIDTH, WIDTH)
    linear("proj_out", PATCH * PATCH * 2 * CHANNELS, WIDTH)
    for index in range(LAYERS):
        for spatial in (True, False):
            group = "transformer_blocks" if spatial else "temporal_transformer_blocks"
            block = f"{group}.{index}"
            expected[f"{block}.scale_shift_table"] = (6, WIDTH)
            for attention in ("attn1", "attn2") if spatial else ("attn1",):
                for projection in ("to_q", "to_k", "to_v", "to_out.0"):
                    linear(f"{block}.{attention}.{projection}", WIDTH, WIDTH)
            linear(f"{block}.ff.net.0.proj", 4 * WIDTH, WIDTH)
            linear(f"{block}.ff.net.2", WIDTH, 4 * WIDTH)
    return expected


def sinusoidal(positions, width):
    frequency = np.power(10000.0, -np.arange(width // 2, dtype=np.float64) / (width // 2))
    angle = np.asarray(positions).reshape(-1, 1) * frequency
    return np.concatenate((np.sin(angle), np.cos(angle)), axis=1).astype(np.float32)


def spatial_positions():
    x, y = np.meshgrid(np.arange(GRID), np.arange(GRID))
    return np.concatenate((sinusoidal(x, WIDTH // 2), sinusoidal(y, WIDTH // 2)), axis=1)


def build_transformer_network(graph, weights, precision="fp32"):
    """The denoiser network; ``precision`` is the type of the transformer blocks.

    FP32 keeps the explicit FP32 attention. FP16 runs the blocks, their weights, the
    residual stream and the fused attention in FP16; the patch embedding, positional
    tables, caption and timestep projections, layer-norm statistics, GELU, the final
    projection and the engine inputs and output stay FP32.
    """
    import tensorrt as trt

    compute = {"fp32": trt.float32, "fp16": trt.float16}[precision]
    network = graph.network
    latents = network.add_input(
        "hidden_states", trt.float32, (1, CHANNELS, FRAMES, LATENT_SIDE, LATENT_SIDE)
    )
    text = network.add_input("encoder_hidden_states", trt.float32, (1, TEXT_LENGTH, TEXT_WIDTH))
    text_bias = network.add_input("encoder_attention_bias", trt.float32, (1, 1, 1, TEXT_LENGTH))
    t = network.add_input("timestep_embedding", trt.float32, (1, 256))

    def linear(x, name):
        return graph.linear(x, weights[f"{name}.weight"], weights[f"{name}.bias"])

    def attention(x, context, name, bias=None):
        def project(value, projection):
            batch, length, _ = value.shape
            projected = linear(value, f"{name}.{projection}")
            return graph.transpose(
                graph.reshape(projected, (batch, length, HEADS, HEAD_DIM)), (0, 2, 1, 3)
            )

        q, k, v = project(x, "to_q"), project(context, "to_k"), project(context, "to_v")
        q = graph.mul(q, graph.scalar(HEAD_DIM**-0.5, q))
        if compute == trt.float32:
            value = graph.fp32_attention(q, k, v, bias)
        else:
            value = graph.fused_attention(q, k, v, bias)
        value = graph.reshape(graph.transpose(value, (0, 2, 1, 3)), x.shape)
        return linear(value, f"{name}.to_out.0")

    def modulate(x, scale, shift):
        normalized = graph.layer_norm(x, None, None, EPS)
        return graph.add(graph.mul(normalized, graph.add(scale, graph.scalar(1.0, scale))), shift)

    def block(x, name, captions=None):
        table = graph.constant(weights[f"{name}.scale_shift_table"].reshape(1, 6, WIDTH))
        conditioning = graph.cast(graph.add(time_modulation, table), compute)
        shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = (
            graph.slice(conditioning, (0, index, 0), (1, 1, WIDTH)) for index in range(6)
        )
        norm = modulate(x, scale_a, shift_a)
        attended = attention(norm, norm, f"{name}.attn1")
        x = graph.add(x, graph.mul(gate_a, attended))
        if captions is not None:
            x = graph.add(x, attention(x, captions, f"{name}.attn2", text_bias))
        ff = linear(modulate(x, scale_f, shift_f), f"{name}.ff.net.0.proj")
        ff = linear(graph.gelu_tanh(ff), f"{name}.ff.net.2")
        return graph.add(x, graph.mul(gate_f, ff))

    frame_input = graph.reshape(
        graph.transpose(latents, (0, 2, 1, 3, 4)), (FRAMES, CHANNELS, LATENT_SIDE, LATENT_SIDE)
    )
    patches = graph.conv2d(
        frame_input, weights["pos_embed.proj.weight"], weights["pos_embed.proj.bias"], stride=PATCH
    )
    x = graph.transpose(graph.reshape(patches, (FRAMES, WIDTH, PATCHES)), (0, 2, 1))
    x = graph.cast(graph.add(x, graph.constant(spatial_positions()[None])), compute)
    text = linear(
        graph.gelu_tanh(linear(text, "caption_projection.linear_1")), "caption_projection.linear_2"
    )
    text = graph.cast(text, compute)
    time = linear(
        graph.silu(linear(t, "adaln_single.emb.timestep_embedder.linear_1")),
        "adaln_single.emb.timestep_embedder.linear_2",
    )
    time_modulation = graph.reshape(linear(graph.silu(time), "adaln_single.linear"), (1, 6, WIDTH))
    temporal_positions = graph.constant(sinusoidal(np.arange(FRAMES), WIDTH)[None], compute)

    for index in range(LAYERS):
        x = block(x, f"transformer_blocks.{index}", text)
        x = graph.transpose(x, (1, 0, 2))
        if index == 0:
            x = graph.add(x, temporal_positions)
        x = block(x, f"temporal_transformer_blocks.{index}")
        x = graph.transpose(x, (1, 0, 2))

    x = graph.cast(x, trt.float32)
    conditioning = graph.add(
        graph.reshape(time, (1, 1, WIDTH)), graph.constant(weights["scale_shift_table"][None])
    )
    shift = graph.slice(conditioning, (0, 0, 0), (1, 1, WIDTH))
    scale = graph.slice(conditioning, (0, 1, 0), (1, 1, WIDTH))
    x = linear(modulate(x, scale, shift), "proj_out")
    x = graph.reshape(x, (FRAMES, GRID, GRID, PATCH, PATCH, 2 * CHANNELS))
    x = graph.transpose(x, (5, 0, 1, 3, 2, 4))
    x = graph.reshape(x, (1, 2 * CHANNELS, FRAMES, LATENT_SIDE, LATENT_SIDE))
    eps = graph.slice(x, (0, 0, 0, 0, 0), (1, CHANNELS, FRAMES, LATENT_SIDE, LATENT_SIDE))
    eps.name = "noise_pred"
    network.mark_output(eps)

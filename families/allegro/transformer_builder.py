# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Allegro patch embeddings, three-axis rotary attention and AdaLN-single."""

import numpy as np

HEADS = 24
HEAD_WIDTH = 96
WIDTH = HEADS * HEAD_WIDTH
BLOCKS = 32


def rotary_tables(frames, height, width):
    axes = np.indices((frames, height, width), dtype=np.float32).reshape(3, -1)
    frequencies = np.float32(10000) ** (
        -np.arange(0, HEAD_WIDTH // 3, 2, dtype=np.float32) / (HEAD_WIDTH // 3)
    )
    angles = axes[:, :, None] / np.array([2.2, 2, 2], dtype=np.float32)[:, None, None]
    angles = angles * frequencies
    angles = np.concatenate((angles, angles), axis=-1)
    angles = angles.transpose(1, 0, 2).reshape(1, 1, -1, HEAD_WIDTH)
    return np.cos(angles), np.sin(angles)


def transformer_tensors():
    shapes = {"scale_shift_table": (2, WIDTH)}
    for name, out_features, in_features in (
        ("adaln_single.emb.timestep_embedder.linear_1", WIDTH, 256),
        ("adaln_single.emb.timestep_embedder.linear_2", WIDTH, WIDTH),
        ("adaln_single.linear", 6 * WIDTH, WIDTH),
        ("caption_projection.linear_1", WIDTH, 4096),
        ("caption_projection.linear_2", WIDTH, WIDTH),
        ("proj_out", 16, WIDTH),
    ):
        shapes[f"{name}.weight"] = (out_features, in_features)
        shapes[f"{name}.bias"] = (out_features,)
    shapes["pos_embed.proj.weight"] = (WIDTH, 4, 2, 2)
    shapes["pos_embed.proj.bias"] = (WIDTH,)
    for index in range(BLOCKS):
        block = f"transformer_blocks.{index}"
        shapes[f"{block}.scale_shift_table"] = (6, WIDTH)
        for attn in ("attn1", "attn2"):
            for projection in ("to_q", "to_k", "to_v", "to_out.0"):
                shapes[f"{block}.{attn}.{projection}.weight"] = (WIDTH, WIDTH)
                shapes[f"{block}.{attn}.{projection}.bias"] = (WIDTH,)
        shapes[f"{block}.ff.net.0.proj.weight"] = (4 * WIDTH, WIDTH)
        shapes[f"{block}.ff.net.0.proj.bias"] = (4 * WIDTH,)
        shapes[f"{block}.ff.net.2.weight"] = (WIDTH, 4 * WIDTH)
        shapes[f"{block}.ff.net.2.bias"] = (WIDTH,)
    return shapes


def build_transformer_network(graph, weights, latent_shape, quant_ctx=None):
    """Build the denoiser; ``quant_ctx`` (``quantization.QuantContext``) makes its projections FP8."""
    import tensorrt as trt

    weights.require_tensors(transformer_tensors(), dtype="BF16")
    network = graph.network
    _, channels, frames, height, width = latent_shape
    grid_h, grid_w = height // 2, width // 2
    tokens = frames * grid_h * grid_w
    latent = network.add_input("hidden_states", trt.float32, latent_shape)
    caption = network.add_input("encoder_hidden_states", trt.float32, (1, 512, 4096))
    caption_bias = network.add_input("caption_bias", trt.float32, (1, 1, 1, 512))
    time = network.add_input("timestep_embedding", trt.float32, (1, 1, 256))

    def linear(x, path, dtype=None):
        if quant_ctx is not None and quant_ctx.quantized(path):
            return quant_ctx.linear(
                graph, x, weights[f"{path}.weight"], weights[f"{path}.bias"], path
            )
        return graph.linear(x, weights[f"{path}.weight"], weights[f"{path}.bias"], dtype=dtype)

    def quant(x):
        return graph.cast(x, trt.bfloat16)

    def f32(x):
        return graph.cast(x, trt.float32)

    def add(a, b):
        return quant(graph.add(f32(a), f32(b)))

    def mul(a, b):
        return quant(graph.mul(f32(a), f32(b)))

    def shift_and_scale(x, shift, scale):
        norm = graph.layer_norm(x, None, None, 1e-6)
        return add(mul(norm, add(scale, graph.scalar(1.0, scale))), shift)

    def project_heads(x, path):
        x = linear(x, path)
        return graph.transpose(graph.reshape(x, (1, x.shape[1], HEADS, HEAD_WIDTH)), (0, 2, 1, 3))

    cos, sin = rotary_tables(frames, grid_h, grid_w)
    cos, sin = (graph.constant(table, trt.float32) for table in (cos, sin))

    def rotate(x):
        x = f32(x)
        halves = []
        for axis in range(3):
            start = axis * 32
            lo = graph.slice(x, (0, 0, 0, start), (1, HEADS, tokens, 16))
            hi = graph.slice(x, (0, 0, 0, start + 16), (1, HEADS, tokens, 16))
            halves.extend((graph.unary(hi, trt.UnaryOperation.NEG), lo))
        return quant(graph.add(graph.mul(x, cos), graph.mul(graph.concat(halves, 3), sin)))

    def attention(q_input, kv_input, path, *, rotary=False):
        q = project_heads(q_input, f"{path}.to_q")
        k = project_heads(kv_input, f"{path}.to_k")
        v = project_heads(kv_input, f"{path}.to_v")
        if rotary:
            q, k = rotate(q), rotate(k)
        q = mul(q, graph.scalar(HEAD_WIDTH**-0.5, q))
        values = graph.attention(q, k, v, None if rotary else caption_bias)
        values = graph.reshape(graph.transpose(values, (0, 2, 1, 3)), (1, tokens, WIDTH))
        return linear(values, f"{path}.to_out.0")

    latent = graph.reshape(
        graph.transpose(latent, (0, 2, 1, 3, 4)), (frames, channels, height, width)
    )
    x = graph.conv2d(
        quant(latent), weights["pos_embed.proj.weight"], weights["pos_embed.proj.bias"], stride=2
    )
    x = graph.reshape(graph.transpose(x, (0, 2, 3, 1)), (1, tokens, WIDTH))
    caption = linear(
        graph.gelu_tanh(linear(quant(caption), "caption_projection.linear_1")),
        "caption_projection.linear_2",
    )

    stem = "adaln_single.emb.timestep_embedder"
    time = linear(graph.silu(linear(quant(time), f"{stem}.linear_1")), f"{stem}.linear_2")
    modulation = graph.reshape(linear(graph.silu(time), "adaln_single.linear"), (1, 6, WIDTH))

    for index in range(BLOCKS):
        path = f"transformer_blocks.{index}"
        table = graph.constant(weights[f"{path}.scale_shift_table"].reshape(1, 6, WIDTH))
        row = add(table, modulation)
        shift, scale, gate, ff_shift, ff_scale, ff_gate = (
            graph.slice(row, (0, i, 0), (1, 1, WIDTH)) for i in range(6)
        )
        h = shift_and_scale(x, shift, scale)
        x = add(x, mul(gate, attention(h, h, f"{path}.attn1", rotary=True)))
        x = add(x, attention(x, caption, f"{path}.attn2"))
        h = shift_and_scale(x, ff_shift, ff_scale)
        h = linear(graph.gelu_tanh(linear(h, f"{path}.ff.net.0.proj")), f"{path}.ff.net.2")
        x = add(x, mul(h, ff_gate))

    final = add(time, graph.constant(weights["scale_shift_table"].reshape(1, 2, WIDTH)))
    shift, scale = (graph.slice(final, (0, i, 0), (1, 1, WIDTH)) for i in range(2))
    x = linear(shift_and_scale(x, shift, scale), "proj_out")
    x = graph.reshape(x, (1, frames, grid_h, grid_w, 2, 2, channels))
    x = graph.transpose(x, (0, 6, 1, 2, 4, 3, 5))
    output = f32(graph.reshape(x, latent_shape))
    output.name = "noise_pred"
    network.mark_output(output)

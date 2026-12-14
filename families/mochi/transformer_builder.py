# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly typed Mochi AsymmDiT. The text and video streams have different widths."""

from __future__ import annotations

import math

import numpy as np
import tensorrt as trt

from .checkpoint import CHANNELS, PATCH, TEXT_LENGTH, Profile, SafetensorsDirectory
from .graph_ops import Graph

HEADS = 24
HEAD_DIM = 128
WIDTH = HEADS * HEAD_DIM
CONTEXT_WIDTH = 1536
T5_WIDTH = 4096
TIME_WIDTH = 256
BLOCKS = 48
EPS = 1e-6


def rotary_tables(
    frequencies: np.ndarray, frames: int, height: int, width: int
) -> tuple[np.ndarray, np.ndarray]:
    """Learned per-head frequencies over centered spatiotemporal patch positions."""
    scale = 192 / math.sqrt(height * width)

    def positions(size: int) -> np.ndarray:
        return (np.arange(size, dtype=np.float32) + 0.5 - size / 2) * scale

    axes = np.meshgrid(
        np.arange(frames, dtype=np.float32), positions(height), positions(width), indexing="ij"
    )
    points = np.stack(axes, axis=-1).reshape(-1, 3)
    angles = np.einsum("nd,dhf->nhf", points, np.asarray(frequencies, dtype=np.float32))
    return np.cos(angles)[None], np.sin(angles)[None]


def _parts(graph: Graph, tensor: trt.ITensor, count: int) -> tuple[trt.ITensor, ...]:
    batch, tokens, width = tensor.shape
    size = width // count
    return tuple(graph.slice(tensor, (0, 0, i * size), (batch, tokens, size)) for i in range(count))


def _rms_modulated(
    graph: Graph, tensor: trt.ITensor, modulation: trt.ITensor, *, scale: bool
) -> trt.ITensor:
    value = graph.cast(modulation, trt.float32)
    if scale:
        value = graph.add(graph.scalar(1, value), value)
    normalized = graph.rms_norm(graph.cast(tensor, trt.float32), None, EPS)
    return graph.cast(graph.mul(normalized, value), tensor.dtype)


def _linear(graph: Graph, weights: SafetensorsDirectory, x: trt.ITensor, name: str) -> trt.ITensor:
    bias = weights[name + ".bias"] if name + ".bias" in weights else None
    return graph.linear(x, weights[name + ".weight"], bias)


def _heads(graph: Graph, value: trt.ITensor, heads: int, size: int) -> trt.ITensor:
    return graph.transpose(graph.reshape(value, (1, value.shape[1], heads, size)), (0, 2, 1, 3))


def _prefix_mask(graph: Graph, mask: trt.ITensor, count: int) -> trt.ITensor:
    """Prepend always-visible positions in the request mask's dtype."""
    leading = graph.constant(np.ones((1, count), np.float32), mask.dtype)
    return graph.concat([leading, mask], 1)


def _masked_token_mean(graph: Graph, text: trt.ITensor, mask: trt.ITensor) -> trt.ITensor:
    mask_f32 = graph.reshape(mask, (1, text.shape[1], 1))
    count = graph.network.add_reduce(mask_f32, trt.ReduceOperation.SUM, 2, True).get_output(0)
    count = graph.network.add_elementwise(
        count, graph.scalar(1, count), trt.ElementWiseOperation.MAX
    ).get_output(0)
    # Diffusers rounds the normalized mask and per-token product before the FP32 sum.
    normalized = graph.cast(graph.div(mask_f32, count), text.dtype)
    weighted = graph.cast(graph.mul(text, normalized), trt.float32)
    pooled = graph.network.add_reduce(weighted, trt.ReduceOperation.SUM, 2, True).get_output(0)
    return graph.cast(pooled, text.dtype)


def _pool_caption(
    graph: Graph, weights: SafetensorsDirectory, text: trt.ITensor, mask: trt.ITensor
) -> trt.ITensor:
    pooled = _masked_token_mean(graph, text, mask)
    packed = graph.concat([pooled, text], 1)
    q = _linear(graph, weights, pooled, "time_embed.pooler.to_q")
    k, v = _parts(graph, _linear(graph, weights, packed, "time_embed.pooler.to_kv"), 2)
    q, k, v = (_heads(graph, t, 8, T5_WIDTH // 8) for t in (q, k, v))
    pool_mask = _prefix_mask(graph, mask, 1)
    penalty = graph.sub(pool_mask, graph.scalar(1, pool_mask))
    penalty = graph.mul(penalty, graph.scalar(1e9, penalty))
    q32 = graph.cast(q, trt.float32)
    q32 = graph.mul(q32, graph.scalar((T5_WIDTH // 8) ** -0.5, q32))
    result = graph.fp32_attention(q32, k, v, graph.reshape(penalty, (1, 1, 1, TEXT_LENGTH + 1)))
    result = graph.cast(graph.reshape(result, (1, 1, T5_WIDTH)), text.dtype)
    return _linear(graph, weights, result, "time_embed.pooler.to_out")


def _time_and_caption(
    graph: Graph,
    weights: SafetensorsDirectory,
    time: trt.ITensor,
    text: trt.ITensor,
    mask: trt.ITensor,
) -> tuple[trt.ITensor, trt.ITensor]:
    time = graph.cast(graph.cast(time, graph.dtype), trt.float32)
    freqs = np.exp(
        -np.float32(math.log(10000))
        * np.arange(TIME_WIDTH // 2, dtype=np.float32)
        / np.float32(TIME_WIDTH // 2)
    )
    angles = graph.mul(
        graph.reshape(time, (1, 1, 1)), graph.constant(freqs.reshape(1, 1, -1), trt.float32)
    )
    embed = graph.concat(
        [graph.unary(angles, trt.UnaryOperation.COS), graph.unary(angles, trt.UnaryOperation.SIN)],
        2,
    )
    time_emb = _linear(
        graph, weights, graph.cast(embed, graph.dtype), "time_embed.timestep_embedder.linear_1"
    )
    time_emb = _linear(
        graph, weights, graph.silu(time_emb), "time_embed.timestep_embedder.linear_2"
    )
    return graph.add(time_emb, _pool_caption(graph, weights, text, mask)), _linear(
        graph, weights, text, "time_embed.caption_proj"
    )


def _add_rotary(
    graph: Graph, tensor: trt.ITensor, cos: trt.ITensor, sin: trt.ITensor
) -> trt.ITensor:
    shape = tuple(tensor.shape)
    x = graph.cast(tensor, trt.float32)
    pairs = graph.reshape(x, (*shape[:-1], HEAD_DIM // 2, 2))
    part_shape = (*shape[:-1], HEAD_DIM // 2, 1)
    real = graph.reshape(graph.slice(pairs, (0, 0, 0, 0, 0), part_shape), part_shape[:-1])
    imag = graph.reshape(graph.slice(pairs, (0, 0, 0, 0, 1), part_shape), part_shape[:-1])
    even = graph.sub(graph.mul(real, cos), graph.mul(imag, sin))
    odd = graph.add(graph.mul(real, sin), graph.mul(imag, cos))
    mixed = graph.reshape(
        graph.concat([graph.reshape(even, part_shape), graph.reshape(odd, part_shape)], 4), shape
    )
    return graph.cast(mixed, tensor.dtype)


def _project_attention(
    graph: Graph,
    weights: SafetensorsDirectory,
    query: trt.ITensor,
    prefix: str,
    *,
    text: bool,
    rotary: tuple[trt.ITensor, trt.ITensor],
) -> list[trt.ITensor]:
    tokens = query.shape[1]
    result = []
    for axis in ("q", "k", "v"):
        name = f"add_{axis}_proj" if text else f"to_{axis}"
        value = _linear(graph, weights, query, f"{prefix}.{name}")
        value = graph.reshape(value, (1, tokens, HEADS, HEAD_DIM))
        if axis in ("q", "k"):
            norm = f"norm_added_{axis}" if text else f"norm_{axis}"
            normalized = graph.rms_norm(
                graph.cast(value, trt.float32), weights[f"{prefix}.{norm}.weight"], 1e-5
            )
            value = graph.cast(normalized, value.dtype)
            if not text:
                value = _add_rotary(graph, value, *rotary)
        result.append(graph.transpose(value, (0, 2, 1, 3)))
    return result


def _joint_attention(
    graph: Graph,
    weights: SafetensorsDirectory,
    video: trt.ITensor,
    text: trt.ITensor,
    key_mask: trt.ITensor,
    text_mask: trt.ITensor,
    rope: tuple[trt.ITensor, trt.ITensor],
    prefix: str,
    last: bool,
) -> tuple[trt.ITensor, trt.ITensor | None]:
    video_parts = _project_attention(graph, weights, video, prefix, text=False, rotary=rope)
    text_parts = _project_attention(graph, weights, text, prefix, text=True, rotary=rope)
    q, k, v = (graph.concat([a, b], 2) for a, b in zip(video_parts, text_parts, strict=True))
    q32 = graph.cast(q, trt.float32)
    q = graph.cast(graph.mul(q32, graph.scalar(HEAD_DIM**-0.5, q32)), q.dtype)
    attention = graph.attention(q, k, v, key_mask)
    tokens = video.shape[1]
    combined = graph.reshape(
        graph.transpose(attention, (0, 2, 1, 3)), (1, tokens + TEXT_LENGTH, WIDTH)
    )
    attended = graph.slice(combined, (0, 0, 0), (1, tokens, WIDTH))
    video_output = _linear(graph, weights, attended, f"{prefix}.to_out.0")
    if last:
        return video_output, None
    attended = graph.slice(combined, (0, tokens, 0), (1, TEXT_LENGTH, WIDTH))
    # Diffusers packs active prefix tokens, pads the attention result with zeros, then adds bias.
    attended = graph.mul(
        attended, graph.cast(graph.reshape(text_mask, (1, TEXT_LENGTH, 1)), attended.dtype)
    )
    return video_output, _linear(graph, weights, attended, f"{prefix}.to_add_out")


def _swiglu_product(graph: Graph, value: trt.ITensor, gate: trt.ITensor) -> trt.ITensor:
    # SiLU is evaluated in FP32 and returns the input dtype before the pointwise product.
    return graph.mul(value, graph.silu(gate))


def _feed_forward(
    graph: Graph,
    weights: SafetensorsDirectory,
    x: trt.ITensor,
    attended: trt.ITensor,
    params: tuple[trt.ITensor, ...],
    prefix: str,
) -> trt.ITensor:
    gate_attention, scale_ff, gate_ff = params
    gate = graph.activation(gate_attention, trt.ActivationType.TANH)
    x = graph.add(x, _rms_modulated(graph, attended, gate, scale=False))
    normalized = _rms_modulated(graph, x, scale_ff, scale=True)
    packed = _linear(graph, weights, normalized, f"{prefix}.net.0.proj")
    value, gate = _parts(graph, packed, 2)
    gated = _swiglu_product(graph, value, gate)
    ff = _linear(graph, weights, gated, f"{prefix}.net.2")
    return graph.add(
        x,
        _rms_modulated(graph, ff, graph.activation(gate_ff, trt.ActivationType.TANH), scale=False),
    )


def _output_affine(
    graph: Graph, value: trt.ITensor, scale: trt.ITensor, shift: trt.ITensor
) -> trt.ITensor:
    # LayerNorm's internal statistics remain FP32; its output and the affine
    # operations follow AdaLayerNormContinuous's BF16 output boundaries.
    normalized = graph.layer_norm(value, None, None, EPS)
    one_plus = graph.add(graph.scalar(1, scale), scale)
    product = graph.mul(graph.cast(normalized, trt.float32), graph.cast(one_plus, trt.float32))
    scaled = graph.cast(product, value.dtype)
    shifted = graph.add(graph.cast(scaled, trt.float32), graph.cast(shift, trt.float32))
    return graph.cast(shifted, value.dtype)


def _patch_projection(
    graph: Graph, patches: trt.ITensor, kernel: np.ndarray, bias: np.ndarray
) -> trt.ITensor:
    # Diffusers' patch Conv2d rounds the convolution result before adding
    # bias. Keep FP32 accumulation and make that BF16 boundary explicit.
    projected = graph.linear(patches, kernel)
    value = graph.cast(projected, trt.float32)
    offset = graph.constant(bias.reshape(1, 1, -1), trt.float32)
    return graph.cast(graph.add(value, offset), projected.dtype)


def build_transformer(graph: Graph, weights: SafetensorsDirectory, profile: Profile) -> None:
    network = graph.network
    _, channels, frames, height, width = profile.latent_shape
    ph, pw = height // PATCH, width // PATCH
    tokens = frames * ph * pw
    video = network.add_input("latents", trt.float32, profile.latent_shape)
    text = network.add_input("text_embeddings", trt.float32, (1, TEXT_LENGTH, T5_WIDTH))
    time = network.add_input("timestep", trt.float32, (1,))
    mask = network.add_input("text_mask", trt.float32, (1, TEXT_LENGTH))
    video, text = (graph.cast(x, graph.dtype) for x in (video, text))

    patched = graph.reshape(video, (1, channels, frames, ph, PATCH, pw, PATCH))
    patched = graph.transpose(patched, (0, 2, 3, 5, 1, 4, 6))
    patched = graph.reshape(patched, (1, tokens, channels * PATCH**2))
    patch_kernel = weights["patch_embed.proj.weight"].reshape(WIDTH, channels * PATCH**2)
    video = _patch_projection(graph, patched, patch_kernel, weights["patch_embed.proj.bias"])
    conditioning, text = _time_and_caption(graph, weights, time, text, mask)
    temb = graph.silu(conditioning)
    rope = tuple(
        graph.constant(table, trt.float32)
        for table in rotary_tables(weights["pos_frequencies"], frames, ph, pw)
    )
    extended_mask = _prefix_mask(graph, mask, tokens)
    key_mask = graph.cast(graph.reshape(extended_mask, (1, 1, 1, tokens + TEXT_LENGTH)), trt.bool)

    for layer in range(BLOCKS):
        prefix = f"transformer_blocks.{layer}"
        last = layer == BLOCKS - 1
        video_scale, *video_params = _parts(
            graph, _linear(graph, weights, temb, f"{prefix}.norm1.linear"), 4
        )
        tmod = _linear(graph, weights, temb, f"{prefix}.norm1_context.linear{'_1' if last else ''}")
        if last:
            text_scale, text_params = tmod, ()
        else:
            text_scale, *text_params = _parts(graph, tmod, 4)
        video_input = _rms_modulated(graph, video, video_scale, scale=True)
        text_input = _rms_modulated(graph, text, text_scale, scale=True)
        v_out, t_out = _joint_attention(
            graph, weights, video_input, text_input, key_mask, mask, rope, f"{prefix}.attn1", last
        )
        video = _feed_forward(graph, weights, video, v_out, tuple(video_params), f"{prefix}.ff")
        if t_out is not None:
            text = _feed_forward(
                graph, weights, text, t_out, tuple(text_params), f"{prefix}.ff_context"
            )

    scale, shift = _parts(graph, _linear(graph, weights, temb, "norm_out.linear"), 2)
    video = _linear(graph, weights, _output_affine(graph, video, scale, shift), "proj_out")
    video = graph.reshape(video, (1, frames, ph, pw, PATCH, PATCH, CHANNELS))
    video = graph.reshape(graph.transpose(video, (0, 6, 1, 2, 4, 3, 5)), profile.latent_shape)
    output = graph.cast(video, trt.float32)
    output.name = "noise_pred"
    network.mark_output(output)

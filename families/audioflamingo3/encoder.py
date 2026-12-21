# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The Audio Flamingo 3 audio engine: one 30 s window of log-mel features to projected audio embeddings.

The graph follows Transformers' ``AudioFlamingo3Encoder`` and ``AudioFlamingo3MultiModalProjector``: two GELU
convolutions (the second with stride 2), learned positions, pre-LayerNorm self-attention layers whose keys past the
window's valid frames are masked, a 2 x average pool over time, a final LayerNorm, then the two-layer GELU projector
into the decoder's embedding space. The convolutions are written as products of the stacked kernel taps.
"""

from __future__ import annotations

import numpy as np
import tensorrt as trt

from .checkpoint import Checkpoint, ModelConfig
from .graph import Graph, builder_config, new_network, serialize

_TOWER = "audio_tower"
_PROJECTOR = "multi_modal_projector"


def _conv_taps(g: Graph, x: trt.ITensor, length: int, stride: int, out_length: int) -> trt.ITensor:
    """[1, T, C] time-major input, zero-padded by one row on both sides (padding=1), to the three kernel taps of
    every output position stacked as [1, out_length, 3 * C] (tap-major), so a k=3 convolution is one product."""
    if (out_length - 1) * stride + 3 > length + 2:
        raise ValueError("audioflamingo3: invalid convolution geometry")
    channels = int(x.shape[-1])
    zero = g.cast(g.constant(np.zeros((1, 1, channels), dtype=np.float32)), g.work)
    padded = g.concat([zero, x, zero], axis=1)  # [1, T + 2, C]
    taps = [g.slice(padded, (0, tap, 0), (1, out_length, channels), (1, stride, 1)) for tap in range(3)]
    return g.concat(taps, axis=2)


def _conv(g: Graph, x: trt.ITensor, name: str, in_channels: int, out_channels: int, length: int, stride: int,
          out_length: int) -> trt.ITensor:
    # Conv1d weight [out, in, 3] -> [out, 3 * in] in the tap-major order of _conv_taps.
    weight = g.work_array(g.checkpoint.tensor(f"{name}.weight", (out_channels, in_channels, 3)))
    matrix = np.ascontiguousarray(weight.transpose(0, 2, 1).reshape(1, out_channels, 3 * in_channels))
    product = g.matmul(_conv_taps(g, x, length, stride, out_length), g.array(matrix), transpose_b=True)
    bias = g.weight(f"{name}.bias", (out_channels,), (1, 1, out_channels))
    return g.gelu(g.add(product, bias))


def _layer(g: Graph, x: trt.ITensor, allowed: trt.ITensor, prefix: str, config: ModelConfig) -> trt.ITensor:
    a = config.audio
    width, heads, head_dim, frames = a.hidden_size, a.num_heads, a.head_dim, a.max_source_positions
    normed = g.layer_norm(x, f"{prefix}.self_attn_layer_norm", width)
    # The reference scales the projected queries (in the build precision) before the score product.
    q = g.mul(g.linear(normed, f"{prefix}.self_attn.q_proj", width, width, bias=True),
              g.scalar(head_dim ** -0.5, g.work, 3))
    k = g.linear(normed, f"{prefix}.self_attn.k_proj", width, width, bias=False)
    v = g.linear(normed, f"{prefix}.self_attn.v_proj", width, width, bias=True)

    def heads_first(rows):
        return g.transpose(g.reshape(rows, (1, frames, heads, head_dim)), (0, 2, 1, 3))

    context = g.attention(heads_first(q), heads_first(k), heads_first(v), allowed, scale=None)
    context = g.reshape(g.transpose(context, (0, 2, 1, 3)), (1, frames, width))
    x = g.add(x, g.linear(context, f"{prefix}.self_attn.out_proj", width, width, bias=True))
    normed = g.layer_norm(x, f"{prefix}.final_layer_norm", width)
    hidden = g.gelu(g.linear(normed, f"{prefix}.fc1", a.intermediate_size, width, bias=True))
    return g.add(x, g.linear(hidden, f"{prefix}.fc2", width, a.intermediate_size, bias=True))


def build_audio_engine(checkpoint: Checkpoint, config: ModelConfig, precision: str, verbose: bool) -> bytes:
    """Static engine: ``input_features`` FP32 [1, mel bins, 2 * positions] and ``frame_count`` int32 [1] (valid
    mel frames of the window) to ``audio_embeds`` [1, positions / 2, decoder hidden] in the build precision."""
    a, t = config.audio, config.text
    frames = a.max_source_positions
    mel_frames = 2 * frames
    builder, network, _ = new_network(verbose)
    g = Graph(network, trt.bfloat16 if precision == "bf16" else trt.float32, checkpoint)

    features = network.add_input("input_features", trt.float32, (1, a.num_mel_bins, mel_frames))
    frame_count = network.add_input("frame_count", trt.int32, (1,))

    # Conv front end on time-major rows: [1, 3000, 128] -> [1, 3000, 1280] -> [1, 1500, 1280].
    x = g.to_work(g.transpose(features, (0, 2, 1)))
    x = _conv(g, x, f"{_TOWER}.conv1", a.num_mel_bins, a.hidden_size, mel_frames, 1, mel_frames)
    x = _conv(g, x, f"{_TOWER}.conv2", a.hidden_size, a.hidden_size, mel_frames, 2, frames)
    x = g.add(x, g.weight(f"{_TOWER}.embed_positions.weight", (frames, a.hidden_size), (1, frames, a.hidden_size)))

    # Keys at or past the window's valid convolution outputs, (frame_count - 1) // 2 + 1, are masked.
    one = g.constant(np.array([1], dtype=np.int32), np.int32)
    two = g.constant(np.array([2], dtype=np.int32), np.int32)
    valid = g.add(g.binary(g.sub(frame_count, one), two, trt.ElementWiseOperation.FLOOR_DIV), one)
    positions = g.constant(np.arange(frames, dtype=np.int32).reshape(1, 1, 1, frames), np.int32)
    allowed = g.binary(positions, g.reshape(valid, (1, 1, 1, 1)), trt.ElementWiseOperation.LESS)

    for layer in range(a.num_layers):
        x = _layer(g, x, allowed, f"{_TOWER}.layers.{layer}", config)

    # AvgPool1d(2, 2) over time in FP32, then the final LayerNorm and the projector.
    pairs = g.reshape(g.fp32(x), (1, frames // 2, 2, a.hidden_size))
    x = g.to_work(g.reshape(g.reduce(pairs, trt.ReduceOperation.AVG, 2), (1, frames // 2, a.hidden_size)))
    x = g.layer_norm(x, f"{_TOWER}.layer_norm", a.hidden_size)
    x = g.gelu(g.linear(x, f"{_PROJECTOR}.linear_1", t.hidden_size, a.hidden_size, bias=True))
    x = g.linear(x, f"{_PROJECTOR}.linear_2", t.hidden_size, t.hidden_size, bias=True)
    x.name = "audio_embeds"
    network.mark_output(x)
    return serialize(builder, network, builder_config(builder, precision), "audio")

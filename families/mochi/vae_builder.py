# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Mochi causal VAE decoder with replicate padding and per-frame GroupNorm."""

import numpy as np
import tensorrt as trt

from .checkpoint import TEMPORAL_RATIO, Profile, SafetensorsDirectory
from .graph_ops import Graph


def _causal_extend(graph: Graph, x: trt.ITensor) -> trt.ITensor:
    batch, channels, frames, height, width = x.shape
    layer = graph.network.add_slice(
        x, (0, 0, -2, -1, -1), (batch, channels, frames + 2, height + 2, width + 2), (1, 1, 1, 1, 1)
    )
    layer.mode = trt.SampleMode.CLAMP
    return layer.get_output(0)


def _normalize_frames(
    graph: Graph, x: trt.ITensor, gamma: np.ndarray, beta: np.ndarray
) -> trt.ITensor:
    _, channels, frames, height, width = x.shape
    frame_batch = graph.reshape(
        graph.transpose(x, (0, 2, 1, 3, 4)), (frames, channels, 1, height, width)
    )
    result = graph.group_norm_3d(frame_batch, 32, gamma, beta, 1e-5)
    return graph.transpose(
        graph.reshape(result, (1, frames, channels, height, width)), (0, 2, 1, 3, 4)
    )


def _resnet(
    graph: Graph, weights: SafetensorsDirectory, x: trt.ITensor, prefix: str
) -> trt.ITensor:
    residual = x
    for index in (1, 2):
        norm = f"{prefix}.norm{index}.norm_layer"
        conv = f"{prefix}.conv{index}.conv"
        x = _normalize_frames(graph, x, weights[norm + ".weight"], weights[norm + ".bias"])
        x = _causal_extend(graph, graph.silu(x))
        x = graph.conv3d(x, weights[conv + ".weight"], weights[conv + ".bias"])
    return graph.add(x, residual)


def _linear_channels(
    graph: Graph, weights: SafetensorsDirectory, x: trt.ITensor, prefix: str
) -> trt.ITensor:
    x = graph.transpose(x, (0, 2, 3, 4, 1))
    x = graph.linear(x, weights[prefix + ".weight"], weights[prefix + ".bias"])
    return graph.transpose(x, (0, 4, 1, 2, 3))


def _upsample(graph: Graph, x: trt.ITensor, temporal: int) -> trt.ITensor:
    _, packed, frames, height, width = x.shape
    channels = packed // (temporal * 4)
    x = graph.reshape(x, (1, channels, temporal, 2, 2, frames, height, width))
    x = graph.transpose(x, (0, 1, 5, 2, 6, 3, 7, 4))
    return graph.reshape(x, (1, channels, frames * temporal, height * 2, width * 2))


def build_decoder(
    graph: Graph, weights: SafetensorsDirectory, profile: Profile, config: dict
) -> None:
    network = graph.network
    x = network.add_input("latents", trt.float32, profile.latent_shape)
    _, channels, _, _, _ = profile.latent_shape
    shape = (1, channels, 1, 1, 1)
    x = graph.cast(x, graph.dtype)
    std = graph.constant(np.asarray(config["latents_std"], np.float32).reshape(shape))
    mean = graph.constant(np.asarray(config["latents_mean"], np.float32).reshape(shape))
    x = graph.add(graph.mul(x, std), mean)
    x = graph.conv3d(x, weights["decoder.conv_in.weight"], weights["decoder.conv_in.bias"])
    for layer in range(3):
        x = _resnet(graph, weights, x, f"decoder.block_in.resnets.{layer}")
    for stage, (count, temporal) in enumerate(((6, 3), (4, 2), (3, 1))):
        prefix = f"decoder.up_blocks.{stage}"
        for layer in range(count):
            x = _resnet(graph, weights, x, f"{prefix}.resnets.{layer}")
        x = _upsample(graph, _linear_channels(graph, weights, x, prefix + ".proj"), temporal)
    # Only the first expanded latent contributes a single output frame.
    # Causality and per-frame normalization make the crop safe before the final resnets
    # only after those resnets have consumed the preceding frames, so crop after them.
    for layer in range(3):
        x = _resnet(graph, weights, x, f"decoder.block_out.resnets.{layer}")
    x = _linear_channels(graph, weights, graph.silu(x), "decoder.proj_out")
    x = graph.slice(
        x, (0, 0, TEMPORAL_RATIO - 1, 0, 0), (1, 3, profile.frames, profile.height, profile.width)
    )
    output = graph.cast(x, trt.float32)
    output.name = "frames"
    network.mark_output(output)

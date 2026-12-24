# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""HunyuanVideo 1.5 3D causal VAE decoder."""

from __future__ import annotations

import math
from pathlib import Path
from typing import BinaryIO

import numpy as np
import tensorrt as trt

from . import trt_ops as ops
from .weights import read_json, read_safetensors, take, validate_vae_config, write_plan

# The full-resolution decoder layers of the 121-frame default need more than 48 GiB of TensorRT
# workspace (the engine then uses about 65 GiB of device memory). With 8 GiB no tactic fits from
# 33 frames on. TensorRT takes only what the chosen tactics need (about 5 GiB at 9 frames).
_WORKSPACE_BYTES = 64 << 30


def _repeat_channels_5d(g, x: trt.ITensor, repeats: int) -> trt.ITensor:
    if repeats == 1:
        return x
    batch, channels, frames, height, width = ops.shape_of(x)
    expanded = ops.reshape(g, x, (batch, channels, 1, frames, height, width))
    ones = ops.constant_compute(g, np.ones((1, 1, repeats, 1, 1, 1), np.float32))
    tiled = ops.mul(g, expanded, ones)
    return ops.reshape(g, tiled, (batch, channels * repeats, frames, height, width))


def _dcae_upsample_rearrange(g, x: trt.ITensor, r1: int, r2: int = 2, r3: int = 2) -> trt.ITensor:
    """``(b, r1*r2*r3*c, f, h, w) -> (b, c, r1*f, r2*h, r3*w)``."""
    b, packed_c, f, h, w = ops.shape_of(x)
    c = packed_c // (r1 * r2 * r3)
    t = ops.reshape(g, x, (b, r1, r2, r3, c, f, h, w))
    t = ops.transpose(g, t, (0, 4, 5, 1, 6, 2, 7, 3))
    return ops.reshape(g, t, (b, c, f * r1, h * r2, w * r3))


def _mid_attention(
    g, query: trt.ITensor, key: trt.ITensor, value: trt.ITensor, frames: int, hw: int
):
    """Run exact frame-causal mid-block attention in FP32 without materializing a dense mask."""
    query, key, value = [ops.cast(g, t, ops.FP32) for t in (query, key, value)]
    query = ops.mul_scalar(g, query, int(query.shape[-1]) ** -0.5)
    outputs = []
    for frame in range(frames):
        q_f = ops.slice_axis(g, query, 2, frame * hw, hw)
        kv_len = (frame + 1) * hw
        k_f = ops.slice_axis(g, key, 2, 0, kv_len)
        v_f = ops.slice_axis(g, value, 2, 0, kv_len)
        scores = g.network.add_matrix_multiply(
            q_f, trt.MatrixOperation.NONE, k_f, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        softmax = g.network.add_softmax(scores)
        softmax.axes = 1 << (len(scores.shape) - 1)
        out_f = g.network.add_matrix_multiply(
            softmax.get_output(0), trt.MatrixOperation.NONE, v_f, trt.MatrixOperation.NONE
        ).get_output(0)
        outputs.append(out_f)
    output = outputs[0] if len(outputs) == 1 else ops.concat(g, outputs, 2)
    return ops.cast(g, output, g.compute)


class Decoder3D:
    def __init__(self, graph, weights: dict[str, np.ndarray]):
        self.g = graph
        self.weights = weights

    def causal_conv3d(self, x: trt.ITensor, key: str, out_channels: int) -> trt.ITensor:
        in_channels = int(x.shape[1])
        weight = take(self.weights, key + ".conv.weight", (out_channels, in_channels, 3, 3, 3))
        bias = take(self.weights, key + ".conv.bias", (out_channels,))
        padded = ops.pad_replicate_axis(self.g, x, 2, 2, 0)
        padded = ops.pad_replicate_axis(self.g, padded, 3, 1, 1)
        padded = ops.pad_replicate_axis(self.g, padded, 4, 1, 1)
        return ops.conv3d(self.g, padded, weight, bias)

    def conv1x1x1(self, x: trt.ITensor, key: str, out_channels: int) -> trt.ITensor:
        in_channels = int(x.shape[1])
        weight = take(self.weights, key + ".weight", (out_channels, in_channels, 1, 1, 1))
        bias = take(self.weights, key + ".bias", (out_channels,))
        return ops.conv3d(self.g, x, weight, bias)

    def norm(self, x: trt.ITensor, key: str) -> trt.ITensor:
        channels = int(x.shape[1])
        gamma = take(self.weights, key + ".gamma", (channels, 1, 1, 1))
        return ops.channel_rms_norm_5d(self.g, x, gamma)

    def residual(self, x: trt.ITensor, key: str, out_channels: int) -> trt.ITensor:
        hidden = self.causal_conv3d(
            ops.silu(self.g, self.norm(x, key + ".norm1")), key + ".conv1", out_channels
        )
        hidden = self.causal_conv3d(
            ops.silu(self.g, self.norm(hidden, key + ".norm2")), key + ".conv2", out_channels
        )
        shortcut = x
        if int(x.shape[1]) != out_channels:
            shortcut = self.conv1x1x1(x, key + ".conv_shortcut", out_channels)
        return ops.add(self.g, shortcut, hidden)

    def mid_attention(self, x: trt.ITensor, key: str) -> trt.ITensor:
        g = self.g
        _, channels, frames, height, width = ops.shape_of(x)
        seq = frames * height * width
        normed = self.norm(x, key + ".norm")
        qkv = []
        for proj in ("to_q", "to_k", "to_v"):
            projected = self.conv1x1x1(normed, key + "." + proj, channels)
            projected = ops.reshape(g, projected, (1, 1, channels, seq))
            qkv.append(ops.transpose(g, projected, (0, 1, 3, 2)))
        hidden = _mid_attention(g, *qkv, frames=frames, hw=height * width)
        hidden = ops.reshape(
            g, ops.transpose(g, hidden, (0, 1, 3, 2)), (1, channels, frames, height, width)
        )
        return ops.add(g, x, self.conv1x1x1(hidden, key + ".proj_out", channels))

    def upsample(
        self, x: trt.ITensor, key: str, out_channels: int, *, add_temporal: bool
    ) -> trt.ITensor:
        g = self.g
        in_channels = int(x.shape[1])
        frames = int(x.shape[2])
        factor = 8 if add_temporal else 4
        repeats = (factor * out_channels) // in_channels
        h = self.causal_conv3d(x, key + ".conv", out_channels * factor)
        if not add_temporal:
            h = _dcae_upsample_rearrange(g, h, r1=1, r2=2, r3=2)
            shortcut = _repeat_channels_5d(g, x, repeats)
            shortcut = _dcae_upsample_rearrange(g, shortcut, r1=1, r2=2, r3=2)
            return ops.add(g, h, shortcut)

        h_first = ops.slice_axis(g, h, 2, 0, 1)
        h_first = _dcae_upsample_rearrange(g, h_first, r1=1, r2=2, r3=2)
        h_first = ops.slice_axis(g, h_first, 1, 0, out_channels)

        x_first = ops.slice_axis(g, x, 2, 0, 1)
        x_first = _dcae_upsample_rearrange(g, x_first, r1=1, r2=2, r3=2)
        x_first = _repeat_channels_5d(g, x_first, repeats // 2)

        if frames == 1:
            return ops.add(g, h_first, x_first)

        h_next = ops.slice_axis(g, h, 2, 1, frames - 1)
        h_next = _dcae_upsample_rearrange(g, h_next, r1=2, r2=2, r3=2)
        h_out = ops.concat(g, [h_first, h_next], 2)

        x_next = ops.slice_axis(g, x, 2, 1, frames - 1)
        x_next = _dcae_upsample_rearrange(g, x_next, r1=2, r2=2, r3=2)
        x_next = _repeat_channels_5d(g, x_next, repeats)
        shortcut = ops.concat(g, [x_first, x_next], 2)
        return ops.add(g, h_out, shortcut)


def build_vae(
    directory: Path,
    output: BinaryIO,
    *,
    frames: int,
    height: int,
    width: int,
    verbose: bool,
    compute=ops.BF16,
) -> None:
    config = read_json(directory / "config.json")
    if config.get("_class_name") != "AutoencoderKLHunyuanVideo15":
        raise ValueError("unsupported HunyuanVideo 1.5 VAE configuration")
    multiplier = validate_vae_config(config)
    if min(frames, height, width) < 1:
        raise ValueError("HunyuanVideo 1.5 VAE latent dimensions must be positive")

    channels = config["latent_channels"]
    blocks = list(reversed(config["block_out_channels"]))
    spatial_steps = int(round(math.log2(config["spatial_compression_ratio"])))
    temporal_steps = int(round(math.log2(config["temporal_compression_ratio"])))

    graph = ops.create_graph(
        verbose=verbose, workspace_bytes=_WORKSPACE_BYTES, optimization_level=3, compute=compute
    )
    decoder = Decoder3D(graph, read_safetensors(directory, prefixes=("decoder.",)))
    latent = graph.network.add_input("latents", ops.FP32, (1, channels, frames, height, width))
    x = ops.cast(graph, latent, graph.compute)
    scaled = ops.mul_scalar(graph, ops.cast(graph, x, ops.FP32), multiplier)
    x = ops.cast(graph, scaled, graph.compute)

    x = ops.add(
        graph,
        decoder.causal_conv3d(x, "decoder.conv_in", blocks[0]),
        _repeat_channels_5d(graph, x, blocks[0] // channels),
    )

    mid = "decoder.mid_block"
    x = decoder.residual(x, mid + ".resnets.0", blocks[0])
    x = decoder.mid_attention(x, mid + ".attentions.0")
    x = decoder.residual(x, mid + ".resnets.1", blocks[0])

    for i, out_c in enumerate(blocks):
        block_prefix = f"decoder.up_blocks.{i}"
        for j in range(config["layers_per_block"] + 1):
            x = decoder.residual(x, f"{block_prefix}.resnets.{j}", out_c)
        if i < spatial_steps:
            next_c = blocks[i + 1] if config["upsample_match_channel"] else out_c
            x = decoder.upsample(
                x,
                f"{block_prefix}.upsamplers.0",
                next_c,
                add_temporal=i < temporal_steps,
            )

    x = ops.silu(graph, decoder.norm(x, "decoder.norm_out"))
    x = decoder.causal_conv3d(x, "decoder.conv_out", config["out_channels"])
    out_frames = (frames - 1) * config["temporal_compression_ratio"] + 1
    out_h = height * config["spatial_compression_ratio"]
    out_w = width * config["spatial_compression_ratio"]
    x_fp32 = ops.cast(graph, x, ops.FP32)
    pixels = ops.clamp(
        graph, ops.add_scalar(graph, ops.mul_scalar(graph, x_fp32, 0.5), 0.5), 0.0, 1.0
    )
    pixels = ops.reshape(
        graph,
        ops.transpose(graph, pixels, (0, 2, 3, 4, 1)),
        (out_frames, out_h, out_w, config["out_channels"]),
    )
    pixels.name = "frames"
    graph.network.mark_output(pixels)
    write_plan(output, ops.serialize(graph, "VAE"))

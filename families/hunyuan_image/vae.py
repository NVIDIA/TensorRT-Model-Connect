# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""HunyuanImage VAE decoder with repeat-and-shuffle residual upsampling."""

from pathlib import Path
from typing import BinaryIO

import numpy as np
import tensorrt as trt

from . import trt_ops as ops
from .weights import read_json, read_safetensors, take


def _repeat_channels(g, x, repeats):
    _, channels, height, width = ops.shape_of(x)
    shape = (1, channels, 1, height, width)
    tiled = ops.mul(
        g,
        ops.reshape(g, x, shape),
        ops.constant_compute(g, np.ones((1, 1, repeats, 1, 1), np.float32)),
    )
    return ops.reshape(g, tiled, (1, channels * repeats, height, width))


def _shuffle(g, x):
    _, channels, height, width = ops.shape_of(x)
    t = ops.reshape(g, x, (1, 2, 2, channels // 4, height, width))
    t = ops.transpose(g, t, (0, 3, 4, 1, 5, 2))
    return ops.reshape(g, t, (1, channels // 4, height * 2, width * 2))


def _mid_attention(g, query, key, value):
    """Use FP32 for the 1024-wide VAE head and its full spatial softmax."""
    query, key, value = [ops.cast(g, x, ops.FP32) for x in (query, key, value)]
    query = ops.mul_scalar(g, query, int(query.shape[-1]) ** -0.5)
    scores = g.network.add_matrix_multiply(
        query, trt.MatrixOperation.NONE, key, trt.MatrixOperation.TRANSPOSE
    ).get_output(0)
    softmax = g.network.add_softmax(scores)
    softmax.axes = 1 << (len(scores.shape) - 1)
    output = g.network.add_matrix_multiply(
        softmax.get_output(0), trt.MatrixOperation.NONE, value, trt.MatrixOperation.NONE
    ).get_output(0)
    return ops.cast(g, output, g.compute)


class Decoder:
    def __init__(self, graph, weights):
        self.graph = graph
        self.weights = weights

    def conv(self, x, key, channels, kernel):
        weight = take(self.weights, key + ".weight", (channels, int(x.shape[1]), kernel, kernel))
        bias = take(self.weights, key + ".bias", (channels,))
        return ops.conv2d(self.graph, x, weight, bias, padding=kernel // 2)

    def norm(self, x, key):
        g = self.graph
        batch, channels, height, width = ops.shape_of(x)
        grouped = ops.reshape(
            g, ops.cast(g, x, ops.FP32), (batch, 32, channels // 32, height, width)
        )
        axes = 0b11100
        mean = g.network.add_reduce(grouped, trt.ReduceOperation.AVG, axes, True).get_output(0)
        centered = ops.sub(g, grouped, mean)
        variance = g.network.add_reduce(
            ops.mul(g, centered, centered), trt.ReduceOperation.AVG, axes, True
        ).get_output(0)
        stddev = g.network.add_unary(
            ops.add_scalar(g, variance, 1e-6), trt.UnaryOperation.SQRT
        ).get_output(0)
        normalized = g.network.add_elementwise(
            centered, stddev, trt.ElementWiseOperation.DIV
        ).get_output(0)
        y = ops.reshape(g, normalized, (batch, channels, height, width))
        values = [
            take(self.weights, key + suffix, (channels,)).astype(np.float32)
            for suffix in (".weight", ".bias")
        ]
        scale, bias = [ops.constant(g, value.reshape(1, channels, 1, 1)) for value in values]
        return ops.cast(g, ops.add(g, ops.mul(g, y, scale), bias), g.compute)

    def residual(self, x, key, channels):
        g = self.graph
        norm = self.norm(x, key + ".norm1")
        hidden = self.conv(ops.silu(g, norm), key + ".conv1", channels, 3)
        norm = self.norm(hidden, key + ".norm2")
        hidden = self.conv(ops.silu(g, norm), key + ".conv2", channels, 3)
        if int(x.shape[1]) != channels:
            x = self.conv(x, key + ".conv_shortcut", channels, 1)
        return ops.add(g, x, hidden)

    def middle_attention(self, x, key):
        g = self.graph
        _, channels, height, width = ops.shape_of(x)
        norm = self.norm(x, key + ".norm")
        qkv = []
        for projection in ("to_q", "to_k", "to_v"):
            hidden = self.conv(norm, key + "." + projection, channels, 1)
            hidden = ops.reshape(g, hidden, (1, 1, channels, height * width))
            qkv.append(ops.transpose(g, hidden, (0, 1, 3, 2)))
        hidden = _mid_attention(g, *qkv)
        hidden = ops.reshape(
            g, ops.transpose(g, hidden, (0, 1, 3, 2)), (1, channels, height, width)
        )
        return ops.add(g, x, self.conv(hidden, key + ".proj", channels, 1))

    def upsample(self, x, key, channels):
        g = self.graph
        expanded = self.conv(x, key + ".conv", channels * 4, 3)
        residual = _repeat_channels(g, x, channels * 4 // int(x.shape[1]))
        return ops.add(g, _shuffle(g, expanded), _shuffle(g, residual))


def build_vae(
    directory: Path, output: BinaryIO, *, height: int, width: int, verbose: bool, compute=ops.BF16
) -> None:
    config = read_json(directory / "config.json")
    channels = config["latent_channels"]
    blocks = config["block_out_channels"][::-1]
    factor = config["spatial_compression_ratio"]
    if config["_class_name"] != "AutoencoderKLHunyuanImage" or factor != 2 ** (len(blocks) - 1):
        raise ValueError("unsupported HunyuanImage VAE configuration")
    graph = ops.create_graph(
        verbose=verbose, workspace_bytes=8 << 30, optimization_level=3, compute=compute
    )
    decoder = Decoder(graph, read_safetensors(directory, prefixes=("decoder.",)))
    latent = graph.network.add_input("latents", ops.FP32, (1, channels, height, width))
    x = ops.cast(graph, latent, graph.compute)
    normalized = ops.mul_scalar(graph, ops.cast(graph, x, ops.FP32), 1 / config["scaling_factor"])
    x = ops.cast(graph, normalized, graph.compute)
    x = ops.add(
        graph,
        decoder.conv(x, "decoder.conv_in", blocks[0], 3),
        _repeat_channels(graph, x, blocks[0] // channels),
    )

    mid = "decoder.mid_block"
    x = decoder.residual(x, mid + ".resnets.0", blocks[0])
    x = decoder.middle_attention(x, mid + ".attentions.0")
    x = decoder.residual(x, mid + ".resnets.1", blocks[0])
    index = 0
    for i, count in enumerate(blocks):
        for _ in range(config["layers_per_block"] + 1):
            x = decoder.residual(x, f"decoder.up_blocks.{index}", count)
            index += 1
        if i + 1 < len(blocks):
            out = blocks[i + 1] if config["upsample_match_channel"] else count
            x = decoder.upsample(x, f"decoder.up_blocks.{index}", out)
            index += 1

    x = ops.silu(graph, decoder.norm(x, "decoder.norm_out"))
    x = decoder.conv(x, "decoder.conv_out", config["out_channels"], 3)
    x = ops.transpose(graph, ops.cast(graph, x, ops.FP32), (0, 2, 3, 1))
    image = ops.clamp(graph, ops.add_scalar(graph, ops.mul_scalar(graph, x, 0.5), 0.5), 0.0, 1.0)
    image.name = "pixels"
    graph.network.mark_output(image)
    output.write(memoryview(ops.serialize(graph, "VAE")))

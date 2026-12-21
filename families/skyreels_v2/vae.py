# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Two FP32 TensorRT graphs for the causal SkyReels V2 video decoder."""

import math

import numpy as np
from safetensors import safe_open
import tensorrt as trt

from .graph import Graph


class Decoder:
    def __init__(self, graph, reader, first_frame):
        self.graph = graph
        self.reader = reader
        self.first_frame = first_frame
        self.cache_shapes = []

    def weight(self, name, shape):
        entry = self.reader.get_slice(name)
        if entry.get_dtype() != "F32" or tuple(entry.get_shape()) != shape:
            raise ValueError(f"SkyReels V2 VAE tensor {name} must be F32 with shape {shape}")
        return np.ascontiguousarray(self.reader.get_tensor(name), dtype=np.float32)

    def norm(self, tensor, prefix):
        graph = self.graph
        channels = tensor.shape[1]
        abs_values = graph.net.add_unary(tensor, trt.UnaryOperation.ABS).get_output(0)
        scale = graph.net.add_reduce(abs_values, trt.ReduceOperation.MAX, 1 << 1, True).get_output(
            0
        )
        scale = graph.binary(
            scale, graph.scalar(1.0e-12, len(tensor.shape)), trt.ElementWiseOperation.MAX
        )
        scaled = graph.binary(tensor, scale, trt.ElementWiseOperation.DIV)
        squares = graph.product(scaled, scaled)
        squared_norm = graph.net.add_reduce(
            squares, trt.ReduceOperation.SUM, 1 << 1, True
        ).get_output(0)
        norm = graph.net.add_unary(squared_norm, trt.UnaryOperation.SQRT).get_output(0)
        eps = graph.binary(
            graph.scalar(1.0e-12, len(tensor.shape)), scale, trt.ElementWiseOperation.DIV
        )
        norm = graph.binary(norm, eps, trt.ElementWiseOperation.MAX)
        normalized = graph.binary(scaled, norm, trt.ElementWiseOperation.DIV)
        gamma_shape = (channels,) + (1,) * (len(tensor.shape) - 2)
        gamma = graph.constant(self.weight(f"{prefix}.gamma", gamma_shape)[None, ...])
        return graph.product(
            graph.product(normalized, graph.scalar(math.sqrt(channels), len(tensor.shape))), gamma
        )

    def conv(self, tensor, prefix, out_channels, kernel, padding):
        graph = self.graph
        shape = (out_channels, tensor.shape[1], *kernel)
        weights = self.weight(f"{prefix}.weight", shape)
        bias = self.weight(f"{prefix}.bias", (out_channels,))
        graph.refs.extend((weights, bias))
        layer = graph.net.add_convolution_nd(tensor, out_channels, kernel, weights, bias)
        layer.padding_nd = padding
        return layer.get_output(0)

    def causal(self, tensor, prefix, out_channels, spatial_kernel, *, skip=False):
        graph = self.graph
        _, channels, frames, height, width = tensor.shape
        shape = (1, channels, 2, height, width)
        index = len(self.cache_shapes)
        self.cache_shapes.append(shape)
        history = graph.net.add_input(f"cache_{index}", trt.float32, shape)
        # The first latent frame bypasses temporal upsampling and gives the
        # next step a zero history for that upsampler.
        if skip:
            graph.mark(graph.net.add_identity(history).get_output(0), f"cache_out_{index}")
            return tensor
        concat = graph.net.add_concatenation([history, tensor])
        concat.axis = 2
        padded = concat.get_output(0)
        tail = graph.net.add_slice(padded, (0, 0, frames, 0, 0), shape, (1, 1, 1, 1, 1))
        graph.mark(tail.get_output(0), f"cache_out_{index}")

        pad = spatial_kernel // 2
        return self.conv(
            padded, prefix, out_channels, (3, spatial_kernel, spatial_kernel), (0, pad, pad)
        )

    def block(self, tensor, prefix, out_channels):
        shortcut = tensor
        if tensor.shape[1] != out_channels:
            shortcut = self.conv(
                tensor, f"{prefix}.conv_shortcut", out_channels, (1, 1, 1), (0, 0, 0)
            )
        tensor = self.graph.silu(self.norm(tensor, f"{prefix}.norm1"))
        tensor = self.causal(tensor, f"{prefix}.conv1", out_channels, 3)
        tensor = self.graph.silu(self.norm(tensor, f"{prefix}.norm2"))
        tensor = self.causal(tensor, f"{prefix}.conv2", out_channels, 3)
        return self.graph.add(tensor, shortcut)

    def attention(self, tensor):
        graph = self.graph
        _, channels, frames, height, width = tensor.shape
        prefix = "decoder.mid_block.attentions.0"
        image_batch = graph.reshape(
            tensor, (frames, channels, height, width), before=[0, 2, 1, 3, 4]
        )
        rows = graph.reshape(
            self.norm(image_batch, f"{prefix}.norm"),
            (frames, height * width, channels),
            before=[0, 2, 3, 1],
        )
        qkv = graph.linear(
            graph.reshape(rows, (frames * height * width, channels)),
            self.weight(f"{prefix}.to_qkv.weight", (3 * channels, channels, 1, 1)).reshape(
                3 * channels, channels
            ),
            self.weight(f"{prefix}.to_qkv.bias", (3 * channels,)),
            dtype=trt.float32,
        )
        qkv = graph.reshape(qkv, (frames, height * width, 3 * channels))
        query, key, value = [
            graph.net.add_slice(
                qkv, (0, 0, i * channels), (frames, height * width, channels), (1, 1, 1)
            ).get_output(0)
            for i in range(3)
        ]
        scores = graph.matmul(
            graph.product(query, graph.scalar(channels**-0.5, 3)), key, transpose=True
        )
        softmax = graph.net.add_softmax(scores)
        softmax.axes = 1 << 2
        attended = graph.matmul(softmax.get_output(0), value)
        projected = graph.linear(
            graph.reshape(attended, (frames * height * width, channels)),
            self.weight(f"{prefix}.proj.weight", (channels, channels, 1, 1)).reshape(
                channels, channels
            ),
            self.weight(f"{prefix}.proj.bias", (channels,)),
            dtype=trt.float32,
        )
        return graph.add(
            tensor,
            graph.reshape(projected, (1, frames, height, width, channels), after=[0, 4, 1, 2, 3]),
        )

    def upsample(self, tensor, prefix, temporal):
        graph = self.graph
        _, channels, frames, height, width = tensor.shape
        if temporal:
            tensor = self.causal(
                tensor, f"{prefix}.time_conv", 2 * channels, 1, skip=self.first_frame
            )
            if not self.first_frame:
                tensor = graph.reshape(
                    tensor, (1, 2, channels, frames, height, width), after=[0, 2, 3, 1, 4, 5]
                )
                frames *= 2
                tensor = graph.reshape(tensor, (1, channels, frames, height, width))
        rows = graph.reshape(tensor, (frames, channels, height, width), before=[0, 2, 1, 3, 4])
        resized = graph.net.add_resize(rows)
        resized.resize_mode = trt.InterpolationMode.NEAREST
        resized.shape = (frames, channels, height * 2, width * 2)
        conv = self.conv(
            resized.get_output(0), f"{prefix}.resample.1", channels // 2, (3, 3), (1, 1)
        )
        return graph.reshape(
            conv, (1, frames, channels // 2, height * 2, width * 2), after=[0, 2, 1, 3, 4]
        )

    def build(self, profile, means, stds):
        graph = self.graph
        _, channels, _, height, width = profile.latent_shape
        latent = graph.net.add_input("latent_frame", trt.float32, (1, channels, 1, height, width))
        mean = graph.constant(np.asarray(means).reshape(1, channels, 1, 1, 1))
        std = graph.constant(np.asarray(stds).reshape(1, channels, 1, 1, 1))
        latent = graph.add(graph.product(latent, std), mean)
        tensor = self.conv(latent, "post_quant_conv", channels, (1, 1, 1), (0, 0, 0))
        tensor = self.causal(tensor, "decoder.conv_in", 384, 3)
        tensor = self.block(tensor, "decoder.mid_block.resnets.0", 384)
        tensor = self.attention(tensor)
        tensor = self.block(tensor, "decoder.mid_block.resnets.1", 384)
        for level, out_channels in enumerate((384, 384, 192, 96)):
            prefix = f"decoder.up_blocks.{level}"
            for block in range(3):
                tensor = self.block(tensor, f"{prefix}.resnets.{block}", out_channels)
            if level < 3:
                tensor = self.upsample(tensor, f"{prefix}.upsamplers.0", temporal=level < 2)
        tensor = graph.silu(self.norm(tensor, "decoder.norm_out"))
        graph.mark(self.causal(tensor, "decoder.conv_out", 3, 3), "video_frame")
        return graph.serialize("VAE decoder", 8, strict_fp32=True), self.cache_shapes


def build_decoder(directory, profile, config, *, first_frame, verbose=False):
    with safe_open(directory / "diffusion_pytorch_model.safetensors", framework="np") as reader:
        graph = Graph(verbose=verbose)
        return Decoder(graph, reader, first_frame).build(
            profile, config["latents_mean"], config["latents_std"]
        )

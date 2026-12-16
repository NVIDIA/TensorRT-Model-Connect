# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Framewise AutoencoderKL decoder for Latte."""

from __future__ import annotations

CHANNELS = (512, 512, 256, 128)


def expected_tensors():
    expected = {}

    def affine(name, shape):
        expected[f"{name}.weight"] = shape
        expected[f"{name}.bias"] = (shape[0],)

    def resnet(name, input_width, output_width):
        affine(f"{name}.norm1", (input_width,))
        affine(f"{name}.conv1", (output_width, input_width, 3, 3))
        affine(f"{name}.norm2", (output_width,))
        affine(f"{name}.conv2", (output_width, output_width, 3, 3))
        if input_width != output_width:
            affine(f"{name}.conv_shortcut", (output_width, input_width, 1, 1))

    affine("post_quant_conv", (4, 4, 1, 1))
    affine("decoder.conv_in", (512, 4, 3, 3))
    mid = "decoder.mid_block"
    for index in range(2):
        resnet(f"{mid}.resnets.{index}", 512, 512)
    affine(f"{mid}.attentions.0.group_norm", (512,))
    for projection in ("to_q", "to_k", "to_v", "to_out.0"):
        affine(f"{mid}.attentions.0.{projection}", (512, 512))

    input_width = CHANNELS[0]
    for index, width in enumerate(CHANNELS):
        group = f"decoder.up_blocks.{index}"
        for layer in range(3):
            resnet(f"{group}.resnets.{layer}", input_width, width)
            input_width = width
        if index + 1 < len(CHANNELS):
            affine(f"{group}.upsamplers.0.conv", (width, width, 3, 3))
    affine("decoder.conv_norm_out", (128,))
    affine("decoder.conv_out", (3, 128, 3, 3))
    return expected


def build_decoder_network(graph, weights):
    import tensorrt as trt

    def conv(x, name, padding=0):
        return graph.conv2d(x, weights[f"{name}.weight"], weights[f"{name}.bias"], padding=padding)

    def norm(x, name, eps):
        batch, width, height, side = x.shape
        x = graph.reshape(x, (batch, width, 1, height, side))
        normalized = graph.group_norm_3d(
            x, 32, weights[f"{name}.weight"], weights[f"{name}.bias"], eps
        )
        return graph.reshape(normalized, (batch, width, height, side))

    def resnet(x, name, width):
        skip = x if x.shape[1] == width else conv(x, f"{name}.conv_shortcut")
        x = conv(graph.silu(norm(x, f"{name}.norm1", 1e-6)), f"{name}.conv1", 1)
        x = conv(graph.silu(norm(x, f"{name}.norm2", 1e-6)), f"{name}.conv2", 1)
        return graph.add(x, skip)

    x = graph.network.add_input("latents", trt.float32, (1, 4, 64, 64))
    x = conv(conv(x, "post_quant_conv"), "decoder.conv_in", 1)
    mid = "decoder.mid_block"
    x = resnet(x, f"{mid}.resnets.0", 512)
    name = f"{mid}.attentions.0"
    y = norm(x, f"{name}.group_norm", 1e-6)
    y = graph.transpose(graph.reshape(y, (1, 512, 4096)), (0, 2, 1))

    def linear(z, projection):
        return graph.linear(
            z, weights[f"{name}.{projection}.weight"], weights[f"{name}.{projection}.bias"]
        )

    q, k, v = (linear(y, projection) for projection in ("to_q", "to_k", "to_v"))
    q = graph.mul(q, graph.scalar(512**-0.5, q))
    y = linear(graph.fp32_attention(q, k, v), "to_out.0")
    y = graph.reshape(graph.transpose(y, (0, 2, 1)), (1, 512, 64, 64))
    x = resnet(graph.add(x, y), f"{mid}.resnets.1", 512)

    for index, width in enumerate(CHANNELS):
        group = f"decoder.up_blocks.{index}"
        for layer in range(3):
            x = resnet(x, f"{group}.resnets.{layer}", width)
        if index + 1 < len(CHANNELS):
            _, _, height, side = x.shape
            x = graph.resize_nearest_nd(x, (1, width, height * 2, side * 2))
            x = conv(x, f"{group}.upsamplers.0.conv", 1)
    x = conv(graph.silu(norm(x, "decoder.conv_norm_out", 1e-6)), "decoder.conv_out", 1)
    x.name = "frames"
    graph.network.mark_output(x)

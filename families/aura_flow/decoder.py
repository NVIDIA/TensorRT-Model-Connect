# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""AutoencoderKL's post-quant convolution and image decoder."""

import tensorrt as trt


def _conv(g, weights, x, name):
    kernel = weights[f"{name}.weight"]
    channels, _, height, width = kernel.shape
    layer = g.net.add_convolution_nd(x, channels, (height, width), trt.Weights(), trt.Weights())
    layer.set_input(1, g.constant(kernel))
    layer.padding_nd = (height // 2, width // 2)
    return g.add(layer.get_output(0), g.constant(weights[f"{name}.bias"].reshape(1, channels, 1, 1)))


def _norm(g, weights, x, groups, name):
    n, c, h, w = x.shape
    grouped = g.reshape(x, (n, groups, (c // groups) * h * w))
    normed = g.reshape(g.normalize(grouped, 1e-6, center=True), (n, c, h, w))
    scale = g.constant(weights[f"{name}.weight"].reshape(1, c, 1, 1))
    bias = g.constant(weights[f"{name}.bias"].reshape(1, c, 1, 1))
    return g.add(g.mul(normed, scale), bias)


def _resnet(g, weights, x, channels, groups, name):
    h = _conv(g, weights, g.silu(_norm(g, weights, x, groups, f"{name}.norm1")), f"{name}.conv1")
    h = _conv(g, weights, g.silu(_norm(g, weights, h, groups, f"{name}.norm2")), f"{name}.conv2")
    if x.shape[1] != channels:
        x = _conv(g, weights, x, f"{name}.conv_shortcut")
    return g.add(x, h)


def _attention(g, weights, x, groups, name):
    _, channels, height, width = x.shape
    tokens = height * width
    h = _norm(g, weights, x, groups, f"{name}.group_norm")
    h = g.transpose(g.reshape(h, (1, channels, tokens)), (0, 2, 1))
    q, k, v = (
        g.reshape(g.linear(h, weights[f"{name}.to_{key}.weight"], weights[f"{name}.to_{key}.bias"]),
                  (1, 1, tokens, channels))
        for key in ("q", "k", "v")
    )
    h = g.reshape(g.attention(q, k, v, scale=channels**-0.5), (1, tokens, channels))
    h = g.linear(h, weights[f"{name}.to_out.0.weight"], weights[f"{name}.to_out.0.bias"])
    return g.add(x, g.reshape(g.transpose(h, (0, 2, 1)), (1, channels, height, width)))


def _upsample(g, x):
    layer = g.net.add_resize(x)
    layer.resize_mode = trt.InterpolationMode.NEAREST
    layer.coordinate_transformation = trt.ResizeCoordinateTransformation.ASYMMETRIC
    layer.nearest_rounding = trt.ResizeRoundMode.FLOOR
    layer.scales = [1.0, 1.0, 2.0, 2.0]
    return layer.get_output(0)


def build_decoder(g, weights, config, height, width):
    latent = g.net.add_input("latents", trt.float32, (1, config.channels, height, width))
    unscaled = g.mul(latent, g.scalar(1.0 / config.latent_scale, latent))
    x = _conv(g, weights, _conv(g, weights, unscaled, "post_quant_conv"), "decoder.conv_in")
    groups = config.groups
    mid_channels = config.block_channels[-1]
    x = _resnet(g, weights, x, mid_channels, groups, "decoder.mid_block.resnets.0")
    x = _attention(g, weights, x, groups, "decoder.mid_block.attentions.0")
    x = _resnet(g, weights, x, mid_channels, groups, "decoder.mid_block.resnets.1")
    blocks = len(config.block_channels)
    for index, channels in enumerate(reversed(config.block_channels)):
        name = f"decoder.up_blocks.{index}"
        for block in range(config.layers_per_block + 1):
            x = _resnet(g, weights, x, channels, groups, f"{name}.resnets.{block}")
        if index + 1 < blocks:
            x = _conv(g, weights, _upsample(g, x), f"{name}.upsamplers.0.conv")
    x = g.silu(_norm(g, weights, x, groups, "decoder.conv_norm_out"))
    g.output(_conv(g, weights, x, "decoder.conv_out"), "image")

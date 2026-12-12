# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Two-dimensional AutoencoderKL encoder and decoder for the OmniGen v1 checkpoint."""

import tensorrt as trt


def _convolution(g, x, key, channels, kernel=3, *, downsample=False):
    weight = g.constant(g.weights[key + ".weight", (channels, x.shape[1], kernel, kernel)], trt.float32)
    bias = g.constant(g.weights[key + ".bias", (channels,)], trt.float32)
    layer = g.net.add_convolution_nd(x, channels, (kernel, kernel), trt.Weights(), trt.Weights())
    layer.set_input(1, g.cast(weight, x.dtype))
    layer.set_input(2, g.cast(bias, x.dtype))
    if downsample:
        # Diffusers' Downsample2D with padding=0 adds one row/column at bottom/right.
        layer.stride_nd = (2, 2)
        layer.post_padding = (1, 1)
    else:
        layer.padding_nd = (kernel // 2, kernel // 2)
    return layer.get_output(0)


def _group_norm(g, x, key):
    _, channels, height, width = x.shape
    groups = g.reshape(g.cast(x, trt.float32), (1, 32, channels // 32, height, width))
    norm = g.normalize(groups, (1 << 2) | (1 << 3) | (1 << 4), 1e-6, center=True)
    norm = g.reshape(norm, tuple(x.shape))
    weight = g.constant(g.weights[key + ".weight", (channels,)].reshape(1, channels, 1, 1))
    bias = g.constant(g.weights[key + ".bias", (channels,)].reshape(1, channels, 1, 1))
    return g.cast(g.add(g.mul(norm, weight), bias), x.dtype)


def _norm_activation(g, x, key):
    return g.cast(g.silu_fp32(_group_norm(g, x, key)), x.dtype)


def _resnet(g, x, key, channels):
    h = _convolution(g, _norm_activation(g, x, key + ".norm1"), key + ".conv1", channels)
    h = _convolution(g, _norm_activation(g, h, key + ".norm2"), key + ".conv2", channels)
    if channels != x.shape[1]:
        x = _convolution(g, x, key + ".conv_shortcut", channels, 1)
    return g.add(x, h)


def _mid_block(g, x, key):
    channels = 512
    x = _resnet(g, x, key + ".resnets.0", channels)
    name = key + ".attentions.0"
    h = _group_norm(g, x, name + ".group_norm")
    h = g.transpose(g.reshape(h, (1, channels, -1)), (0, 2, 1))
    q, k, v = [g.heads(g.linear(h, name + ".to_" + item, channels), 1) for item in ("q", "k", "v")]
    # Retain the checkpoint VAE FP32 attention and softmax.
    h = g.rows(g.attention(q, k, v, fp32_scores=True))
    h = g.linear(h, name + ".to_out.0", channels)
    h = g.reshape(g.transpose(h, (0, 2, 1)), tuple(x.shape))
    return _resnet(g, g.add(x, h), key + ".resnets.1", channels)


def _upsample(g, x):
    resize = g.net.add_resize(x)
    resize.resize_mode = trt.InterpolationMode.NEAREST
    resize.scales = (1.0, 1.0, 2.0, 2.0)
    return resize.get_output(0)


def build_encoder(g, height, width):
    pixels = g.input("pixels", (1, 3, height, width))
    x = _convolution(g, pixels, "encoder.conv_in", 128)
    for block, channels in enumerate((128, 256, 512, 512)):
        path = f"encoder.down_blocks.{block}"
        for i in range(2):
            x = _resnet(g, x, f"{path}.resnets.{i}", channels)
        if block < 3:
            x = _convolution(g, x, path + ".downsamplers.0.conv", channels, downsample=True)
    x = _mid_block(g, x, "encoder.mid_block")
    moments = _convolution(g, _norm_activation(g, x, "encoder.conv_norm_out"), "encoder.conv_out", 8)
    g.output(_convolution(g, moments, "quant_conv", 8, 1), "moments")


def build_decoder(g, height, width):
    latent = g.input("latent", (1, 4, height // 8, width // 8))
    x = _convolution(g, latent, "post_quant_conv", 4, 1)
    x = _convolution(g, x, "decoder.conv_in", 512)
    x = _mid_block(g, x, "decoder.mid_block")
    for block, channels in enumerate((512, 512, 256, 128)):
        path = f"decoder.up_blocks.{block}"
        for i in range(3):
            x = _resnet(g, x, f"{path}.resnets.{i}", channels)
        if block < 3:
            x = _convolution(g, _upsample(g, x), path + ".upsamplers.0.conv", channels)
    g.output(_convolution(g, _norm_activation(g, x, "decoder.conv_norm_out"), "decoder.conv_out", 3), "image")

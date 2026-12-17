# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Streaming TensorRT lowering for the checkpoint's Wan 2.1 video decoder."""

import math

import numpy as np
import tensorrt as trt

from .transformer import _conv


def _zeros(g, shape):
    value = g.constant(np.zeros((1,) * len(shape), dtype=np.float32), trt.float32)
    layer = g.network.add_slice(value, (0,) * len(shape), shape, (1,) * len(shape))
    layer.mode = trt.SampleMode.WRAP
    return layer.get_output(0)


def _history(g, x, cache_specs, first):
    _, channels, frames, height, width = x.shape
    name = f"cache_{len(cache_specs)}"
    shape = (1, channels, 2, height, width)
    cache_specs.append({"name": name, "shape": shape})
    if first:
        history = _zeros(g, shape)
    else:
        history = g.network.add_input(name + "_in", trt.float32, shape)
    joined = g.concat([history, x], 2)
    return name, joined, g.slice(joined, (0, 0, frames, 0, 0), shape)


def _causal(g, weights, x, key, cache_specs, first, *, temporal_upsample=False):
    name, joined, updated = _history(g, x, cache_specs, first)
    if first and temporal_upsample:
        # The first chunk bypasses temporal upsampling. Its next chunk starts
        # with two zero history frames, unlike a regular causal convolution.
        updated = _zeros(g, cache_specs[-1]["shape"])
    updated.name = name + "_out"
    g.network.mark_output(updated)
    if first and temporal_upsample:
        return x

    spatial_padding = 0 if temporal_upsample else 1
    return _conv(g, weights, joined, key, padding=(0, spatial_padding, spatial_padding))


def _norm(g, x, gamma):
    # Wan uses normalize(eps=1e-12) times sqrt(channels), rather than adding
    # epsilon to the mean square. FP32 is used throughout the decoder.
    channels = x.shape[1]
    sumsq = g.network.add_reduce(g.mul(x, x), trt.ReduceOperation.SUM, 1 << 1, True).get_output(0)
    norm = g.unary(sumsq, trt.UnaryOperation.SQRT)
    denominator = g.network.add_elementwise(
        norm, g.scalar(1e-12, norm), trt.ElementWiseOperation.MAX
    ).get_output(0)
    scale = g.constant((gamma.reshape(1, channels, 1, 1, 1) * math.sqrt(channels)), trt.float32)
    return g.mul(g.div(x, denominator), scale)


def _resnet(g, weights, x, key, cache_specs, first):
    h = x
    for index in (1, 2):
        h = g.silu(_norm(g, h, weights[f"{key}.norm{index}.gamma"]))
        h = _causal(g, weights, h, f"{key}.conv{index}", cache_specs, first)
    if x.shape[1] != h.shape[1]:
        x = _conv(g, weights, x, key + ".conv_shortcut")
    return g.add(x, h)


def _spatial_attention(g, weights, x):
    key = "decoder.mid_block.attentions.0"
    _, channels, frames, height, width = x.shape
    y = _norm(g, x, weights[key + ".norm.gamma"])
    y = g.reshape(g.transpose(y, (0, 2, 1, 3, 4)), (frames, channels, height, width))
    qkv = _conv(g, weights, y, key + ".to_qkv")
    qkv = g.reshape(g.transpose(qkv, (0, 2, 3, 1)), (frames, 1, height * width, 3 * channels))
    shape = (frames, 1, height * width, channels)
    q, k, v = (g.slice(qkv, (0, 0, 0, i * channels), shape) for i in range(3))
    q = g.mul(q, g.scalar(1.0 / math.sqrt(channels), q))
    h = g.fp32_attention(q, k, v)
    h = g.transpose(g.reshape(h, (frames, height, width, channels)), (0, 3, 1, 2))
    h = _conv(g, weights, h, key + ".proj")
    h = g.transpose(g.reshape(h, (1, frames, channels, height, width)), (0, 2, 1, 3, 4))
    return g.add(x, h)


def _spatial_upsample(g, weights, x, key):
    _, channels, frames, height, width = x.shape
    x = g.reshape(g.transpose(x, (0, 2, 1, 3, 4)), (frames, channels, height, width))
    resize = g.network.add_resize(x)
    resize.resize_mode = trt.InterpolationMode.NEAREST
    resize.coordinate_transformation = trt.ResizeCoordinateTransformation.ASYMMETRIC
    resize.nearest_rounding = trt.ResizeRoundMode.FLOOR
    resize.shape = (frames, channels, 2 * height, 2 * width)
    x = _conv(g, weights, resize.get_output(0), key, padding=(1, 1))
    return g.transpose(g.reshape(x, (1, *x.shape)), (0, 2, 1, 3, 4))


def _temporal_upsample(g, weights, x, key, cache_specs, first):
    _, channels, frames, height, width = x.shape
    x = _causal(g, weights, x, key, cache_specs, first, temporal_upsample=True)
    if first:
        return x
    y = g.reshape(x, (1, 2, channels, frames, height, width))
    y = g.transpose(y, (0, 2, 3, 1, 4, 5))
    return g.reshape(y, (1, channels, frames * 2, height, width))


def define_vae(g, weights, config, latent_shape, first):
    _, channels, _, height, width = latent_shape
    x = g.network.add_input("latent_frame", trt.float32, (1, channels, 1, height, width))
    mean = g.constant(np.asarray(config["latents_mean"], np.float32).reshape(1, channels, 1, 1, 1))
    inv_std = np.reciprocal(np.asarray(config["latents_std"], np.float32))
    inv_std = g.constant(inv_std.reshape(1, channels, 1, 1, 1))
    x = g.add(g.div(x, inv_std), mean)
    x = _conv(g, weights, x, "post_quant_conv")

    cache_specs = []
    x = _causal(g, weights, x, "decoder.conv_in", cache_specs, first)
    x = _resnet(g, weights, x, "decoder.mid_block.resnets.0", cache_specs, first)
    x = _spatial_attention(g, weights, x)
    x = _resnet(g, weights, x, "decoder.mid_block.resnets.1", cache_specs, first)

    num_levels = len(config["dim_mult"])
    temporal = list(reversed(config["temperal_downsample"]))
    for level in range(num_levels):
        key = f"decoder.up_blocks.{level}"
        for index in range(config["num_res_blocks"] + 1):
            x = _resnet(g, weights, x, f"{key}.resnets.{index}", cache_specs, first)
        if level < num_levels - 1:
            up = key + ".upsamplers.0"
            if temporal[level]:
                x = _temporal_upsample(g, weights, x, up + ".time_conv", cache_specs, first)
            x = _spatial_upsample(g, weights, x, up + ".resample.1")

    x = g.silu(_norm(g, x, weights["decoder.norm_out.gamma"]))
    x = _causal(g, weights, x, "decoder.conv_out", cache_specs, first)
    x.name = "frames"
    g.network.mark_output(x)
    return cache_specs

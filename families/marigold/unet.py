# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Marigold appearance velocity predictor."""

import math

import numpy as np
import tensorrt as trt

from . import graph as g

_CHANNELS = (320, 640, 1280, 1280)
_HEADS = (5, 10, 20, 20)


def _linear(network, x, weights, name, quant=None):
    """Linear layer ``name``; FP8 through ``quant`` when it selects the layer."""
    weight, bias = weights[f"{name}.weight"], weights.get(f"{name}.bias")
    if quant is not None and quant.should_quantize(name):
        return quant.linear(network, x, weight, bias, name)
    return g.add_linear(network, x, weight, bias)


def _conv(network, x, weights, name, *, stride=(1, 1), padding=(0, 0), quant=None):
    """Conv2d layer ``name``; FP8 through ``quant`` when it selects the layer."""
    weight, bias = weights[f"{name}.weight"], weights[f"{name}.bias"]
    if quant is not None and quant.should_quantize(name):
        return quant.conv2d(network, x, weight, bias, name, stride=stride, padding=padding)
    return g.add_conv2d(network, x, weight, bias, stride=stride, padding=padding)


def _norm(network, x, weights, name, *, eps=1e-5):
    return g.add_group_norm(network, x, weights[f"{name}.weight"], weights[f"{name}.bias"], 32, eps)


def _embedding(network, timestep, weights, work_type):
    half = _CHANNELS[0] // 2
    frequencies = np.exp(-math.log(10000) * np.arange(half, dtype=np.float32) / half)
    table = g.add_constant(network, (1, half), frequencies)
    angle = network.add_elementwise(timestep, table, trt.ElementWiseOperation.PROD).get_output(0)
    cos = network.add_unary(angle, trt.UnaryOperation.COS).get_output(0)
    sin = network.add_unary(angle, trt.UnaryOperation.SIN).get_output(0)
    # The sinusoid stays FP32; the projections run in the work type.
    frequency = g.concat(network, [cos, sin], axis=1)
    if work_type != trt.float32:
        frequency = network.add_cast(frequency, work_type).get_output(0)
    h = _linear(network, frequency, weights, "time_embedding.linear_1")
    return _linear(network, g.add_silu(network, h), weights, "time_embedding.linear_2")


def _resnet(network, x, embedding, weights, prefix, output_channels, quant=None):
    h = g.add_silu(network, _norm(network, x, weights, f"{prefix}.norm1"))
    h = _conv(network, h, weights, f"{prefix}.conv1", padding=(1, 1), quant=quant)
    time = _linear(network, g.add_silu(network, embedding), weights, f"{prefix}.time_emb_proj", quant)
    time_spatial = network.add_shuffle(time)
    time_spatial.reshape_dims = (1, output_channels, 1, 1)
    h = g.add_sum(network, h, time_spatial.get_output(0))
    h = g.add_silu(network, _norm(network, h, weights, f"{prefix}.norm2"))
    h = _conv(network, h, weights, f"{prefix}.conv2", padding=(1, 1), quant=quant)
    if x.shape[1] != output_channels:
        x = _conv(network, x, weights, f"{prefix}.conv_shortcut", quant=quant)
    return g.add_sum(network, h, x)


def _attention(network, x, conditioning, weights, prefix, heads, quant=None):
    def project(tensor, suffix):
        value = _linear(network, tensor, weights, f"{prefix}.{suffix}", quant)
        return g.split_heads(network, value, tensor.shape[1], heads, 64)

    q = project(x, "to_q")
    k = project(conditioning, "to_k")
    v = project(conditioning, "to_v")
    y = g.merge_heads(network, g.add_attention(network, q, k, v, 1 / 8), x.shape[1], heads * 64)
    return _linear(network, y, weights, f"{prefix}.to_out.0", quant)


def _transformer(network, x, context, weights, prefix, heads, quant=None):
    height, width = x.shape[2:]
    # Transformer2DModel's spatial epsilon is independent of the UNet ResNet epsilon.
    h = g.spatial_to_tokens(network, _norm(network, x, weights, f"{prefix}.norm", eps=1e-6))
    h = _linear(network, h, weights, f"{prefix}.proj_in", quant)
    block = f"{prefix}.transformer_blocks.0"
    for i in (1, 2):
        name = f"{block}.norm{i}"
        normed = g.add_layer_norm(network, h, weights[f"{name}.weight"], weights[f"{name}.bias"], 1e-5)
        condition = normed if i == 1 else context
        out = _attention(network, normed, condition, weights, f"{block}.attn{i}", heads, quant)
        h = g.add_sum(network, h, out)
    name = f"{block}.norm3"
    normed = g.add_layer_norm(network, h, weights[f"{name}.weight"], weights[f"{name}.bias"], 1e-5)
    projected = _linear(network, normed, weights, f"{block}.ff.net.0.proj", quant)
    inner = g.gate_projection(network, projected)
    h = g.add_sum(network, h, _linear(network, inner, weights, f"{block}.ff.net.2", quant))
    h = _linear(network, h, weights, f"{prefix}.proj_out", quant)
    return g.add_sum(network, x, g.tokens_to_spatial(network, h, height, width))


def populate(network, weights, height, width, conditioning, work_type=trt.float32, quant=None):
    """The UNet in ``work_type`` (fp16 or FP32); the engine input and output stay FP32.

    ``quant`` is an optional FP8 context (see ``quantization``) that takes over the layers it
    selects; it needs an fp16 ``work_type``.
    """
    h = network.add_input("sample", trt.float32, (1, 12, height, width))
    timestep = network.add_input("timestep", trt.float32, (1, 1))
    if work_type != trt.float32:
        h = network.add_cast(h, work_type).get_output(0)
    context = g.add_constant(network, (1, 2, 1024), conditioning, dtype=g.weight_type(h))
    embedding = _embedding(network, timestep, weights, work_type)
    h = _conv(network, h, weights, "conv_in", padding=(1, 1), quant=quant)
    skips = [h]
    for i, (channels, heads) in enumerate(zip(_CHANNELS, _HEADS, strict=True)):
        block = f"down_blocks.{i}"
        for j in range(2):
            h = _resnet(network, h, embedding, weights, f"{block}.resnets.{j}", channels, quant)
            if i < 3:
                h = _transformer(network, h, context, weights, f"{block}.attentions.{j}", heads, quant)
            skips.append(h)
        if i < 3:
            h = _conv(network, h, weights, f"{block}.downsamplers.0.conv", stride=(2, 2), padding=(1, 1), quant=quant)
            skips.append(h)
    h = _resnet(network, h, embedding, weights, "mid_block.resnets.0", _CHANNELS[-1], quant)
    h = _transformer(network, h, context, weights, "mid_block.attentions.0", _HEADS[-1], quant)
    h = _resnet(network, h, embedding, weights, "mid_block.resnets.1", _CHANNELS[-1], quant)
    for i, (channels, heads) in enumerate(zip(reversed(_CHANNELS), reversed(_HEADS), strict=True)):
        block = f"up_blocks.{i}"
        for j in range(3):
            h = g.concat(network, [h, skips.pop()], axis=1)
            h = _resnet(network, h, embedding, weights, f"{block}.resnets.{j}", channels, quant)
            if i > 0:
                h = _transformer(network, h, context, weights, f"{block}.attentions.{j}", heads, quant)
        if i < 3:
            height, width = h.shape[2:]
            h = g.add_resize_nearest(network, h, (height * 2, width * 2))
            h = _conv(network, h, weights, f"{block}.upsamplers.0.conv", padding=(1, 1), quant=quant)
    h = g.add_silu(network, _norm(network, h, weights, "conv_norm_out"))
    result = _conv(network, h, weights, "conv_out", padding=(1, 1), quant=quant)
    if result.dtype != trt.float32:
        result = network.add_cast(result, trt.float32).get_output(0)
    result.name = "velocity"
    network.mark_output(result)

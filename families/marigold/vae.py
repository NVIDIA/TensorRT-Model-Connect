# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""AutoencoderKL encoder and decoder for Marigold; the engine inputs and outputs stay FP32."""

import math

import tensorrt as trt

from . import graph as g


_BLOCKS = 4
_GROUPS = 32
_EPS = 1e-6


def _resnet(network, x, weights, prefix, groups, eps):
    """The VAE resnet: no timestep term, unlike the UNet's."""
    residual = x
    h = g.add_group_norm(network, x, weights[f"{prefix}.norm1.weight"],
                         weights[f"{prefix}.norm1.bias"], groups, eps)
    h = g.add_silu(network, h)
    h = g.add_conv2d(network, h, weights[f"{prefix}.conv1.weight"],
                     weights[f"{prefix}.conv1.bias"], padding=(1, 1))
    h = g.add_group_norm(network, h, weights[f"{prefix}.norm2.weight"],
                         weights[f"{prefix}.norm2.bias"], groups, eps)
    h = g.add_silu(network, h)
    h = g.add_conv2d(network, h, weights[f"{prefix}.conv2.weight"],
                     weights[f"{prefix}.conv2.bias"], padding=(1, 1))
    if x.shape[1] != h.shape[1]:
        residual = g.add_conv2d(network, residual, weights[f"{prefix}.conv_shortcut.weight"],
                                weights.get(f"{prefix}.conv_shortcut.bias"))
    return g.add_sum(network, h, residual)


def _mid_attention(network, x, weights, prefix, groups, eps):
    """Single-head spatial self-attention over the feature map."""
    residual = x
    shape = tuple(int(v) for v in x.shape)
    channels, height, width = shape[1], shape[2], shape[3]
    tokens = height * width

    h = g.add_group_norm(network, x, weights[f"{prefix}.group_norm.weight"],
                         weights[f"{prefix}.group_norm.bias"], groups, eps)
    h = g.spatial_to_tokens(network, h)

    qw, qb = weights[f"{prefix}.query.weight"], weights[f"{prefix}.query.bias"]
    kw, kb = weights[f"{prefix}.key.weight"], weights[f"{prefix}.key.bias"]
    vw, vb = weights[f"{prefix}.value.weight"], weights[f"{prefix}.value.bias"]
    ow, ob = weights[f"{prefix}.proj_attn.weight"], weights[f"{prefix}.proj_attn.bias"]

    query = g.split_heads(network, g.add_linear(network, h, qw, qb), tokens, 1, channels)
    key = g.split_heads(network, g.add_linear(network, h, kw, kb), tokens, 1, channels)
    value = g.split_heads(network, g.add_linear(network, h, vw, vb), tokens, 1, channels)
    attended = g.merge_heads(
        network, g.add_attention(network, query, key, value, 1.0 / math.sqrt(channels)),
        tokens, channels)
    attended = g.add_linear(network, attended, ow, ob)
    return g.add_sum(network, g.tokens_to_spatial(network, attended, height, width), residual)


def _conv(network, x, weights, name, padding=(1, 1)):
    return g.add_conv2d(network, x, weights[f"{name}.weight"], weights[f"{name}.bias"], padding=padding)


def _mid_block(network, h, weights, prefix):
    h = _resnet(network, h, weights, f"{prefix}.mid_block.resnets.0", _GROUPS, _EPS)
    h = _mid_attention(network, h, weights, f"{prefix}.mid_block.attentions.0", _GROUPS, _EPS)
    return _resnet(network, h, weights, f"{prefix}.mid_block.resnets.1", _GROUPS, _EPS)


def _finish(network, h, weights, prefix):
    norm = f"{prefix}.conv_norm_out"
    h = g.add_group_norm(network, h, weights[f"{norm}.weight"], weights[f"{norm}.bias"], _GROUPS, _EPS)
    return _conv(network, g.add_silu(network, h), weights, f"{prefix}.conv_out")


def _to(network, tensor, target):
    return tensor if tensor.dtype == target else network.add_cast(tensor, target).get_output(0)


def encode(network, weights, height, width, work_type=trt.float32):
    image = network.add_input("image", trt.float32, (1, 3, height, width))
    h = _conv(network, _to(network, image, work_type), weights, "encoder.conv_in")
    for i in range(_BLOCKS):
        block = f"encoder.down_blocks.{i}"
        for j in range(2):
            h = _resnet(network, h, weights, f"{block}.resnets.{j}", _GROUPS, _EPS)
        if i < _BLOCKS - 1:
            # Diffusers pads the bottom and right only before this stride-2 convolution.
            name = f"{block}.downsamplers.0.conv"
            kernel = weights[f"{name}.weight"]
            bias = weights[f"{name}.bias"]
            h = g.add_conv2d(network, h, kernel, bias, stride=(2, 2), post_padding=(1, 1))
    h = _finish(network, _mid_block(network, h, weights, "encoder"), weights, "encoder")
    moments = _conv(network, h, weights, "quant_conv", padding=(0, 0))
    # DiagonalGaussianDistribution.mode() takes the mean half of the moments.
    mean = network.add_slice(moments, (0, 0, 0, 0), (1, 4, height // 8, width // 8), (1, 1, 1, 1))
    latent = _to(network, mean.get_output(0), trt.float32)
    latent.name = "latent"
    network.mark_output(latent)


def decode(network, weights, height, width, work_type=trt.float32):
    latent = network.add_input("latent", trt.float32, (1, 4, height // 8, width // 8))
    h = _conv(network, _to(network, latent, work_type), weights, "post_quant_conv", padding=(0, 0))
    h = _conv(network, h, weights, "decoder.conv_in")
    h = _mid_block(network, h, weights, "decoder")
    for i in range(_BLOCKS):
        block = f"decoder.up_blocks.{i}"
        for j in range(3):
            h = _resnet(network, h, weights, f"{block}.resnets.{j}", _GROUPS, _EPS)
        if i < _BLOCKS - 1:
            h = g.add_resize_nearest(network, h, (h.shape[2] * 2, h.shape[3] * 2))
            h = _conv(network, h, weights, f"{block}.upsamplers.0.conv")
    image = _to(network, _finish(network, h, weights, "decoder"), trt.float32)
    image.name = "image"
    network.mark_output(image)

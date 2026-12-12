# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The added-KV UNet and latent-conditioned MoVQ decoder."""

import tensorrt as trt

from .prior_builder import time_embedding


def _output(graph, tensor, name):
    tensor.name = name
    graph.net.mark_output(tensor)


def _resample(graph, x, direction):
    height, width = x.shape[-2:]
    if direction == "up":
        return graph.nearest(x, height * 2, width * 2)
    if direction == "down":
        pool = graph.net.add_pooling_nd(x, trt.PoolingType.AVERAGE, (2, 2))
        pool.stride_nd = (2, 2)
        return pool.get_output(0)
    return x


def _unet_resnet(graph, x, time, prefix, groups, eps, direction=None):
    y = graph.silu(graph.group_norm(x, f"{prefix}.norm1", groups, eps))
    y = graph.conv(_resample(graph, y, direction), f"{prefix}.conv1", padding=1)
    modulation = graph.linear(graph.silu(time), f"{prefix}.time_emb_proj")
    channels = y.shape[1]
    scale = graph.crop(modulation, 1, 0, channels)
    shift = graph.crop(modulation, 1, channels, channels)
    scale = graph.reshape(scale, (1, channels, 1, 1))
    shift = graph.reshape(shift, (1, channels, 1, 1))
    scale = graph.scalar(scale, 1.0, trt.ElementWiseOperation.SUM)
    y = graph.group_norm(y, f"{prefix}.norm2", groups, eps)
    y = graph.silu(graph.add(graph.mul(y, scale), shift))
    y = graph.conv(y, f"{prefix}.conv2", padding=1)
    residual = _resample(graph, x, direction)
    if f"{prefix}.conv_shortcut.weight" in graph.weights:
        residual = graph.conv(residual, f"{prefix}.conv_shortcut")
    return graph.add(residual, y)


def _spatial_attention(graph, x, normalized, prefix, heads, context=None):
    tokens = graph.to_tokens(normalized)
    q = graph.linear(tokens, f"{prefix}.to_q")
    k = graph.linear(tokens, f"{prefix}.to_k")
    v = graph.linear(tokens, f"{prefix}.to_v")
    if context is not None:
        k = graph.concatenate([graph.linear(context, f"{prefix}.add_k_proj"), k], 1)
        v = graph.concatenate([graph.linear(context, f"{prefix}.add_v_proj"), v], 1)
    y = graph.attention(q, k, v, heads)
    y = graph.linear(y, f"{prefix}.to_out.0")
    return graph.add(x, graph.to_image(y, *x.shape[-2:]))


def _unet_attention(graph, x, prefix, context, groups, head_dim):
    normalized = graph.group_norm(x, f"{prefix}.group_norm", groups, 1e-5)
    return _spatial_attention(graph, x, normalized, prefix, x.shape[1] // head_dim, context)


def _unet_condition(graph, cfg, text_length):
    enc = graph.net.add_input("hidden", trt.float32, (1, text_length, cfg["encoder_hid_dim"]))
    context_width = cfg["cross_attention_dim"]
    pooled = graph.net.add_input("pooled", trt.float32, (1, context_width))
    image = graph.net.add_input("image_embedding", trt.float32, (1, context_width))
    text_time = graph.norm(graph.linear(pooled, "add_embedding.text_proj"), "add_embedding.text_norm")
    image_time = graph.linear(image, "add_embedding.image_proj")
    image_tokens = graph.linear(image, "encoder_hid_proj.image_embeds")
    image_tokens = graph.reshape(image_tokens, (1, image_tokens.shape[-1] // context_width, context_width))
    text_tokens = graph.linear(enc, "encoder_hid_proj.text_proj")
    context = graph.concatenate([image_tokens, text_tokens], 1)
    return graph.add(text_time, image_time), context


def build_unet(graph, cfg, text_length, height, width):
    latent = graph.net.add_input("sample", trt.float32, (1, cfg["in_channels"], height, width))
    timestep = graph.net.add_input("timestep", trt.float32, (1, 1))
    aug_time, context = _unet_condition(graph, cfg, text_length)
    time = graph.add(time_embedding(graph, timestep, cfg["block_out_channels"][0]), aug_time)
    groups, eps = cfg["norm_num_groups"], cfg["norm_eps"]
    head_dim, layers = cfg["attention_head_dim"], cfg["layers_per_block"]

    x = graph.conv(latent, "conv_in", padding=1)
    skips = [x]
    for index, kind in enumerate(cfg["down_block_types"]):
        block = f"down_blocks.{index}"
        for layer in range(layers):
            x = _unet_resnet(graph, x, time, f"{block}.resnets.{layer}", groups, eps)
            if kind == "SimpleCrossAttnDownBlock2D":
                x = _unet_attention(graph, x, f"{block}.attentions.{layer}", context, groups, head_dim)
            skips.append(x)
        if index + 1 < len(cfg["down_block_types"]):
            x = _unet_resnet(graph, x, time, f"{block}.downsamplers.0", groups, eps, "down")
            skips.append(x)

    x = _unet_resnet(graph, x, time, "mid_block.resnets.0", groups, eps)
    x = _unet_attention(graph, x, "mid_block.attentions.0", context, groups, head_dim)
    x = _unet_resnet(graph, x, time, "mid_block.resnets.1", groups, eps)

    for index, kind in enumerate(cfg["up_block_types"]):
        block = f"up_blocks.{index}"
        for layer in range(layers + 1):
            x = graph.concatenate([x, skips.pop()], 1)
            x = _unet_resnet(graph, x, time, f"{block}.resnets.{layer}", groups, eps)
            if kind == "SimpleCrossAttnUpBlock2D":
                x = _unet_attention(graph, x, f"{block}.attentions.{layer}", context, groups, head_dim)
        if index + 1 < len(cfg["up_block_types"]):
            x = _unet_resnet(graph, x, time, f"{block}.upsamplers.0", groups, eps, "up")
    x = graph.silu(graph.group_norm(x, "conv_norm_out", groups, eps))
    _output(graph, graph.conv(x, "conv_out", padding=1), "prediction")


def _spatial_norm(graph, x, quant, prefix, groups):
    quant = graph.nearest(quant, *x.shape[-2:])
    y = graph.group_norm(x, f"{prefix}.norm_layer", groups, 1e-6)
    scale = graph.conv(quant, f"{prefix}.conv_y")
    shift = graph.conv(quant, f"{prefix}.conv_b")
    return graph.add(graph.mul(y, scale), shift)


def _movq_resnet(graph, x, quant, prefix, groups):
    y = graph.silu(_spatial_norm(graph, x, quant, f"{prefix}.norm1", groups))
    y = graph.conv(y, f"{prefix}.conv1", padding=1)
    y = graph.silu(_spatial_norm(graph, y, quant, f"{prefix}.norm2", groups))
    y = graph.conv(y, f"{prefix}.conv2", padding=1)
    if f"{prefix}.conv_shortcut.weight" in graph.weights:
        x = graph.conv(x, f"{prefix}.conv_shortcut")
    return graph.add(x, y)


def _movq_attention(graph, x, quant, prefix, groups):
    normalized = _spatial_norm(graph, x, quant, f"{prefix}.spatial_norm", groups)
    return _spatial_attention(graph, x, normalized, prefix, 1)


def build_movq(graph, config, height, width):
    quant = graph.net.add_input("sample", trt.float32, (1, config["vq_embed_dim"], height, width))
    groups = config["norm_num_groups"]
    x = graph.conv(quant, "post_quant_conv")
    x = graph.conv(x, "decoder.conv_in", padding=1)
    x = _movq_resnet(graph, x, quant, "decoder.mid_block.resnets.0", groups)
    x = _movq_attention(graph, x, quant, "decoder.mid_block.attentions.0", groups)
    x = _movq_resnet(graph, x, quant, "decoder.mid_block.resnets.1", groups)
    for index, kind in enumerate(config["up_block_types"]):
        block = f"decoder.up_blocks.{index}"
        for layer in range(config["layers_per_block"] + 1):
            x = _movq_resnet(graph, x, quant, f"{block}.resnets.{layer}", groups)
            if kind == "AttnUpDecoderBlock2D":
                x = _movq_attention(graph, x, quant, f"{block}.attentions.{layer}", groups)
        if index + 1 < len(config["up_block_types"]):
            x = graph.conv(_resample(graph, x, "up"), f"{block}.upsamplers.0.conv", padding=1)
    x = graph.silu(_spatial_norm(graph, x, quant, "decoder.conv_norm_out", groups))
    x = graph.conv(x, "decoder.conv_out", padding=1)
    x = graph.scalar(x, 0.5, trt.ElementWiseOperation.PROD)
    x = graph.scalar(x, 0.5, trt.ElementWiseOperation.SUM)
    _output(graph, x, "image")

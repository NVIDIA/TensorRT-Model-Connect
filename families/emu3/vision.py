# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Emu3 image VQ encoder, causal temporal stack and nearest-code quantizer."""

import numpy as np
import tensorrt as trt


def group_norm(g, x, p, eps=1e-6):
    b, c, height, width = x.shape
    y = g.reshape(x, (b, 32, c // 32, height, width))
    mean = g.n.add_reduce(y, trt.ReduceOperation.AVG, 28, True).get_output(0)
    y = g.sub(y, mean)
    var = g.n.add_reduce(g.mul(y, y), trt.ReduceOperation.AVG, 28, True).get_output(0)
    y = g.div(y, g.unary(g.add(var, eps), trt.UnaryOperation.SQRT))
    y = g.reshape(y, x.shape)
    return g.add(
        g.mul(y, g.constant(g.weight(p + ".weight")[None, :, None, None])),
        g.constant(g.weight(p + ".bias")[None, :, None, None]),
    )


def residual(g, x, p):
    y = g.conv(g.silu(group_norm(g, x, p + ".norm1")), p + ".conv1", padding=1)
    y = g.conv(g.silu(group_norm(g, y, p + ".norm2")), p + ".conv2", padding=1)
    if x.shape[1] != y.shape[1]:
        x = g.conv(x, p + ".nin_shortcut")
    return g.add(x, y)


def attention(g, x, p, norm, c):
    residual = x
    x = group_norm(g, x, norm)
    b, h, height, width = x.shape
    x = g.reshape(x, (b, h, height * width), (0, 2, 1))
    q, k, v = [g.linear(x, p + "." + name) for name in ("q_proj", "k_proj", "v_proj")]
    heads = c["num_attention_heads"]
    x = g.linear(g.attention(q, k, v, heads, heads, h // heads), p + ".out_proj")
    x = g.reshape(g.transpose(x, (0, 2, 1)), (b, h, height, width))
    return g.add(residual, x)


def conv3d(g, x, p, stride=1):
    w = g.weight(p + ".weight")
    layer = g.n.add_convolution_nd(x, w.shape[0], w.shape[2:], w, g.weight(p + ".bias"))
    layer.stride_nd = (stride, 1, 1)
    layer.pre_padding = (2, w.shape[3] // 2, w.shape[4] // 2)
    layer.post_padding = (0, w.shape[3] // 2, w.shape[4] // 2)
    return layer.get_output(0)


def batch_norm(g, x, p):
    scale = g.weight(p + ".weight") / np.sqrt(g.weight(p + ".running_var") + np.float32(1e-5))
    bias = g.weight(p + ".bias") - g.weight(p + ".running_mean") * scale
    return g.add(
        g.mul(x, g.constant(scale[None, :, None, None, None])),
        g.constant(bias[None, :, None, None, None]),
    )


def vision(g, c, size=512, debug=False):
    p = "model.vqmodel.encoder"
    x = g.n.add_input("pixel_values", trt.float32, (1, 3, size, size))
    x = g.conv(x, p + ".conv_in", padding=1)
    for level in range(len(c["channel_multiplier"])):
        for block in range(c["num_res_blocks"]):
            prefix = f"{p}.down_block.down.{level}"
            x = residual(g, x, f"{prefix}.block.{block}")
            if level in c["attn_resolutions"]:
                x = attention(g, x, f"{prefix}.attn.{block}", f"{prefix}.attn_norms.{block}", c)
            if debug:
                g.output(x, f"spatial_{level}_{block}")
        if level + 1 != len(c["channel_multiplier"]):
            w = g.weight(prefix + ".downsample.conv.weight")
            layer = g.n.add_convolution_nd(
                x, w.shape[0], w.shape[2:], w, g.weight(prefix + ".downsample.conv.bias")
            )
            layer.stride_nd = (2, 2)
            layer.pre_padding = (0, 0)
            layer.post_padding = (1, 1)
            x = layer.get_output(0)
    prefix = p + ".middle_block"
    x = residual(g, x, prefix + ".block_1")
    x = attention(g, x, prefix + ".attn_1", prefix + ".attn_norm", c)
    x = residual(g, x, prefix + ".block_2")
    x = g.conv(g.silu(group_norm(g, x, p + ".norm_out")), p + ".conv_out", padding=1)
    # The upstream image encoder repeats the same image four times before its
    # spatial path. Its spatial operations are independent of the frame index.
    b, channels, h, w = x.shape
    x = g.reshape(x, (b, channels, 1, h, w))
    x = g.cat([x] * c["temporal_downsample_factor"], 2)
    for i in range(int(np.log2(c["temporal_downsample_factor"]))):
        x = g.silu(conv3d(g, x, f"{p}.time_conv.{i}.conv.conv", 2))
        if debug:
            g.output(x, f"time_down_{i}")
    for i in range(c["num_res_blocks"]):
        prefix = f"{p}.time_res_stack.{i}"
        y = conv3d(g, g.silu(batch_norm(g, x, prefix + ".norm1")), prefix + ".conv1.conv")
        y = conv3d(g, g.silu(batch_norm(g, y, prefix + ".norm2")), prefix + ".conv2.conv")
        x = g.add(x, y)
        if debug:
            g.output(x, f"time_res_{i}")
    if debug:
        g.output(x, "encoded")
    x = conv3d(g, x, "model.vqmodel.quant_conv.conv")
    if debug:
        g.output(x, "quantized_hidden")
    x = g.reshape(g.transpose(x, (0, 2, 3, 4, 1)), (h * w, c["embed_dim"]))
    codebook = g.weight("model.vqmodel.quantize.embedding.weight")
    squared = g.n.add_reduce(g.mul(x, x), trt.ReduceOperation.SUM, 2, True).get_output(0)
    dot = g.n.add_matrix_multiply(
        x, trt.MatrixOperation.NONE, g.constant(codebook), trt.MatrixOperation.TRANSPOSE
    ).get_output(0)
    distance = g.sub(g.add(squared, g.constant(np.sum(codebook**2, axis=1)[None])), g.mul(dot, 2))
    indices = g.n.add_topk(distance, trt.TopKOperation.MIN, 1, 2).get_output(1)
    g.output(g.reshape(indices, (h, w)), "image_codes")

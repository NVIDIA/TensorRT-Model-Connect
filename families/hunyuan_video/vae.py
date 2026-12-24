# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Replicate-padded causal video decoder with frame-causal mid attention."""

import numpy as np
import tensorrt as trt


def group_norm(g, x, p, groups):
    b, c, t, h, w = x.shape
    y = g.reshape(x, (b, groups, c // groups, t, h, w))
    mean = g.n.add_reduce(y, trt.ReduceOperation.AVG, 60, True).get_output(0)
    centered = g.sub(y, mean)
    variance = g.n.add_reduce(
        g.mul(centered, centered), trt.ReduceOperation.AVG, 60, True
    ).get_output(0)
    y = g.reshape(
        g.div(centered, g.unary(g.add(variance, 1e-6), trt.UnaryOperation.SQRT)), (b, c, t, h, w)
    )
    shape = (1, c, 1, 1, 1)
    return g.add(
        g.mul(y, g.constant(g.weight(p + ".weight").reshape(shape))),
        g.constant(g.weight(p + ".bias").reshape(shape)),
    )


def conv(g, x, p, causal=True):
    bf16 = g.gemm == trt.bfloat16
    weight = g.weight(p + ".weight", keep=not bf16)
    bias = g.weight(p + ".bias", keep=not bf16)
    kt, kh, kw = weight.shape[2:]
    if causal and (kt > 1 or kh > 1 or kw > 1):
        b, c, t, h, w = x.shape
        pad = g.n.add_slice(
            x,
            (0, 0, -(kt - 1), -(kh // 2), -(kw // 2)),
            (b, c, t + kt - 1, h + kh - 1, w + kw - 1),
            (1,) * 5,
        )
        pad.mode = trt.SampleMode.CLAMP
        x = pad.get_output(0)
    # In bf16 builds the convolution runs in bf16; its result is fp32 again.
    y = g.n.add_convolution_nd(
        g.cast(x, g.gemm), weight.shape[0], weight.shape[2:], g.kernel(weight), g.kernel(bias)
    ).get_output(0)
    return g.cast(y, trt.float32)


def resnet(g, x, p, groups):
    y = conv(g, g.silu(group_norm(g, x, p + ".norm1", groups)), p + ".conv1.conv")
    y = conv(g, g.silu(group_norm(g, y, p + ".norm2", groups)), p + ".conv2.conv")
    if p + ".conv_shortcut.conv.weight" in g.w:
        x = conv(g, x, p + ".conv_shortcut.conv")
    return g.add(x, y)


def resize(g, x, t, h, w):
    layer = g.n.add_resize(x)
    layer.resize_mode = trt.InterpolationMode.NEAREST
    layer.coordinate_transformation = trt.ResizeCoordinateTransformation.ASYMMETRIC
    layer.nearest_rounding = trt.ResizeRoundMode.FLOOR
    layer.shape = (x.shape[0], x.shape[1], t, h, w)
    return layer.get_output(0)


def upsample(g, x, p, temporal):
    b, c, t, h, w = x.shape
    first = g.slice(x, (0, 0, 0, 0, 0), (b, c, 1, h, w))
    first = resize(g, first, 1, h * 2, w * 2)
    if t > 1:
        rest = g.slice(x, (0, 0, 1, 0, 0), (b, c, t - 1, h, w))
        rest = resize(g, rest, (t - 1) * temporal, h * 2, w * 2)
        first = g.cat([first, rest], 2)
    return conv(g, first, p + ".conv.conv")


def vae(g, c, height=8, frames=2, debug=False):
    x = g.n.add_input("latents", trt.float32, (1, c["latent_channels"], frames, height, height))
    x = conv(g, g.div(x, c["scaling_factor"]), "post_quant_conv", False)
    x = conv(g, x, "decoder.conv_in.conv")
    groups = c["norm_num_groups"]
    x = resnet(g, x, "decoder.mid_block.resnets.0", groups)
    p = "decoder.mid_block.attentions.0"
    b, channels, t, h, w = x.shape
    y = group_norm(g, x, p + ".group_norm", groups)
    y = g.transpose(g.reshape(y, (b, channels, t * h * w)), (0, 2, 1))
    q, k, v = [g.linear(y, p + "." + name) for name in ("to_q", "to_k", "to_v")]
    positions = np.arange(t * h * w) // (h * w)
    bias = np.where(positions[None, :] > positions[:, None], -1e30, 0).astype(np.float32)[
        None, None
    ]
    y = g.linear(g.attention(q, k, v, 1, 1, channels, g.constant(bias)), p + ".to_out.0")
    x = g.add(x, g.reshape(g.transpose(y, (0, 2, 1)), (b, channels, t, h, w)))
    x = resnet(g, x, "decoder.mid_block.resnets.1", groups)
    if debug:
        g.output(x, "vae_mid")
    count = len(c["block_out_channels"])
    for block in range(count):
        p = f"decoder.up_blocks.{block}"
        for i in range(c["layers_per_block"] + 1):
            x = resnet(g, x, p + f".resnets.{i}", groups)
        if block < count - 1:
            temporal = 2 if block >= count - 3 else 1
            x = upsample(g, x, p + ".upsamplers.0", temporal)
        if debug:
            g.output(x, f"vae_up_{block}")
    x = conv(g, g.silu(group_norm(g, x, "decoder.conv_norm_out", groups)), "decoder.conv_out.conv")
    g.output(x, "decoded")

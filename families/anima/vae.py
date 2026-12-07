# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FP32 Qwen-Image VAE decoding with the published fresh single-frame cache."""

import numpy as np
import tensorrt as trt


def conv(g, x, name, padding=0):
    weight = g.weight(name + ".weight")
    if weight.ndim == 5:
        # The single frame follows zero temporal history, leaving the final
        # causal kernel plane as the only nonzero contribution.
        weight = np.ascontiguousarray(weight[:, :, -1])
        g.storage.append(weight)
    layer = g.n.add_convolution_nd(
        x, weight.shape[0], weight.shape[-2:], weight, g.weight(name + ".bias")
    )
    layer.padding_nd = (padding, padding)
    return layer.get_output(0)


def norm(g, x, name):
    channels = x.shape[1]
    squared = g.n.add_reduce(g.mul(x, x), trt.ReduceOperation.SUM, 2, True).get_output(0)
    root = g.unary(squared, trt.UnaryOperation.SQRT)
    root = g.binary(root, 1e-12, trt.ElementWiseOperation.MAX)
    value = g.mul(g.div(x, root), channels**0.5)
    return g.mul(value, g.constant(g.weight(name + ".gamma").reshape(1, channels, 1, 1)))


def residual(g, x, name):
    skip = conv(g, x, name + ".conv_shortcut") if name + ".conv_shortcut.weight" in g.w else x
    y = conv(g, g.silu(norm(g, x, name + ".norm1")), name + ".conv1", 1)
    y = conv(g, g.silu(norm(g, y, name + ".norm2")), name + ".conv2", 1)
    return g.add(y, skip)


def attention(g, x, name):
    _, channels, h, w = x.shape
    value = conv(g, norm(g, x, name + ".norm"), name + ".to_qkv")
    value = g.transpose(g.reshape(value, (1, channels * 3, h * w)), (0, 2, 1))
    q, k, v = [g.slice(value, (0, 0, c * channels), (1, h * w, channels)) for c in range(3)]
    y = g.attention(q, k, v, 1, 1, channels)
    y = g.reshape(g.transpose(y, (0, 2, 1)), (1, channels, h, w))
    return g.add(x, conv(g, y, name + ".proj"))


def vae(g, c, latent_side=8, debug=False, apply_unnormalization=False):
    x = g.n.add_input("latent_input", trt.float32, (1, c["z_dim"], 1, latent_side, latent_side))
    x = g.reshape(x, (1, c["z_dim"], latent_side, latent_side))
    if apply_unnormalization:
        std = np.array(c["latents_std"], np.float32).reshape(1, c["z_dim"], 1, 1)
        mean = np.array(c["latents_mean"], np.float32).reshape(1, c["z_dim"], 1, 1)
        x = g.add(g.mul(x, g.constant(std)), g.constant(mean))
    x = conv(g, x, "post_quant_conv")
    x = conv(g, x, "decoder.conv_in", 1)
    if debug:
        g.output(x, "vae_embedding")
    x = residual(g, x, "decoder.mid_block.resnets.0")
    x = attention(g, x, "decoder.mid_block.attentions.0")
    x = residual(g, x, "decoder.mid_block.resnets.1")
    if debug:
        g.output(x, "vae_mid")
    for i in range(len(c["dim_mult"])):
        name = f"decoder.up_blocks.{i}"
        for j in range(c["num_res_blocks"] + 1):
            x = residual(g, x, name + f".resnets.{j}")
        if i != len(c["dim_mult"]) - 1:
            resize = g.n.add_resize(x)
            resize.resize_mode = trt.InterpolationMode.NEAREST
            resize.coordinate_transformation = trt.ResizeCoordinateTransformation.ASYMMETRIC
            resize.nearest_rounding = trt.ResizeRoundMode.FLOOR
            resize.scales = (1, 1, 2, 2)
            x = conv(g, resize.get_output(0), name + ".upsamplers.0.resample.1", 1)
        if debug:
            g.output(x, f"vae_up_{i}")
    x = conv(g, g.silu(norm(g, x, "decoder.norm_out")), "decoder.conv_out", 1)
    x = g.binary(g.binary(x, -1, trt.ElementWiseOperation.MAX), 1, trt.ElementWiseOperation.MIN)
    g.output(g.reshape(x, (1, c["input_channels"], 1, x.shape[2], x.shape[3])), "decoded")

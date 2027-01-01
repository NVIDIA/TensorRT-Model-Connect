# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Family-owned diffusion UNet, spectrogram decoder and HiFi-GAN graphs."""

import numpy as np
import tensorrt as trt
from .graph import numpy_type


def group_norm(g, x, name, groups, eps):
    b, c, h, w = x.shape
    if x.dtype != trt.float32:
        # 16-bit group reductions were up to 25 times slower on B300; the normalization layer
        # runs one fused kernel. Its scale and bias are per group, so the affine follows.
        layer = g.n.add_normalization(
            x, g.constant(np.ones((1, groups, 1, 1))), g.constant(np.zeros((1, groups, 1, 1))), 12
        )
        layer.num_groups = groups
        layer.epsilon = eps
        return g.add(
            g.mul(layer.get_output(0), g.constant(g.weight(name + ".weight").reshape(1, c, 1, 1))),
            g.constant(g.weight(name + ".bias").reshape(1, c, 1, 1)),
        )
    y = g.reshape(x, (b, groups, c // groups, h, w))
    mean = g.n.add_reduce(y, trt.ReduceOperation.AVG, 28, True).get_output(0)
    centered = g.sub(y, mean)
    variance = g.n.add_reduce(
        g.mul(centered, centered), trt.ReduceOperation.AVG, 28, True
    ).get_output(0)
    y = g.div(centered, g.unary(g.add(variance, eps), trt.UnaryOperation.SQRT))
    y = g.reshape(y, (b, c, h, w))
    return g.add(
        g.mul(y, g.constant(g.weight(name + ".weight").reshape(1, c, 1, 1))),
        g.constant(g.weight(name + ".bias").reshape(1, c, 1, 1)),
    )


def tokens(g, x):
    b, c, h, w = x.shape
    return g.transpose(g.reshape(x, (b, c, h * w)), (0, 2, 1))


def spatial(g, x, h, w):
    return g.reshape(g.transpose(x, (0, 2, 1)), (x.shape[0], x.shape[-1], h, w))


def upsample(g, x):
    layer = g.n.add_resize(x)
    layer.resize_mode = trt.InterpolationMode.NEAREST
    layer.coordinate_transformation = trt.ResizeCoordinateTransformation.ASYMMETRIC
    layer.nearest_rounding = trt.ResizeRoundMode.FLOOR
    layer.shape = (x.shape[0], x.shape[1], x.shape[2] * 2, x.shape[3] * 2)
    return layer.get_output(0)


def resnet(g, x, p, groups, eps, time=None):
    y = g.conv(g.silu(group_norm(g, x, p + ".norm1", groups, eps)), p + ".conv1", padding=1)
    if time is not None:
        term = g.linear(g.silu(time), p + ".time_emb_proj")
        y = g.add(y, g.reshape(term, (term.shape[0], term.shape[1], 1, 1)))
    y = g.conv(g.silu(group_norm(g, y, p + ".norm2", groups, eps)), p + ".conv2", padding=1)
    if p + ".conv_shortcut.weight" in g.w:
        x = g.conv(x, p + ".conv_shortcut")
    return g.add(x, y)


def attend(g, x, context, p, heads, mask=None, bias=False):
    query = g.linear(x, p + ".to_q", bias)
    key = g.linear(context, p + ".to_k", bias)
    value = g.linear(context, p + ".to_v", bias)
    result = g.attention(query, key, value, heads, heads, query.shape[-1] // heads, mask)
    return g.linear(result, p + ".to_out.0")


def transformer(g, x, context, mask, p, groups, heads, layers):
    h, w = x.shape[-2:]
    y = tokens(g, g.conv(group_norm(g, x, p + ".norm", groups, 1e-6), p + ".proj_in"))
    for layer in range(layers):
        q = p + f".transformer_blocks.{layer}"
        z = g.norm(y, q + ".norm1", 1e-5)
        y = g.add(y, attend(g, z, z, q + ".attn1", heads))
        z = g.norm(y, q + ".norm2", 1e-5)
        # The first member of every AudioLDM2 triple has double self-attention.
        y = g.add(
            y,
            attend(
                g,
                z,
                z if context is None else context,
                q + ".attn2",
                heads,
                None if context is None else mask,
            ),
        )
        z = g.linear(g.norm(y, q + ".norm3", 1e-5), q + ".ff.net.0.proj")
        half = z.shape[-1] // 2
        a = g.slice(z, (0, 0, 0), (z.shape[0], z.shape[1], half))
        b = g.slice(z, (0, 0, half), (z.shape[0], z.shape[1], half))
        y = g.add(y, g.linear(g.mul(a, g.gelu(b)), q + ".ff.net.2"))
    return g.add(x, g.conv(spatial(g, y, h, w), p + ".proj_out"))


def unet(g, c, height=64, width=16, capacity=64, batch=2, debug=False):
    x = g.input("sample", trt.float32, (batch, c["in_channels"], height, width))
    timestep = g.n.add_input("timestep", trt.float32, (batch, 1))
    language = g.input("language_hidden", trt.float32, (batch, 8, c["cross_attention_dim"][0][1]))
    text = g.input("text_hidden", trt.float32, (batch, capacity, c["cross_attention_dim"][0][2]))
    mask = g.mask(g.n.add_input("text_mask", trt.float32, (batch, 1, 1, capacity)))
    channels = c["block_out_channels"][0]
    half = channels // 2
    exponents = g.n.add_input("time_exponents", trt.float32, (1, half))
    frequencies = g.unary(exponents, trt.UnaryOperation.EXP)
    argument = g.mul(timestep, frequencies)
    # Timestep features stay FP32: FP16 cannot hold timestep * frequency precisely.
    time = g.cat(
        [g.unary(argument, trt.UnaryOperation.COS), g.unary(argument, trt.UnaryOperation.SIN)], 1
    )
    time = g.cast(time, g.dtype)
    if debug:
        g.output(time, "time_features")
    time = g.linear(g.silu(g.linear(time, "time_embedding.linear_1")), "time_embedding.linear_2")
    groups, eps = c["norm_num_groups"], c["norm_eps"]
    heads = c["num_attention_heads"] or c["attention_head_dim"]
    depth = c["transformer_layers_per_block"]

    def triple(y, prefix, i):
        for j, context in enumerate((None, language, text)):
            y = transformer(
                g,
                y,
                context,
                mask if j == 2 else None,
                prefix + f".attentions.{i * 3 + j}",
                groups,
                heads,
                depth,
            )
        return y

    x = g.conv(x, "conv_in", padding=1)
    skips = [x]
    for block, kind in enumerate(c["down_block_types"]):
        p = f"down_blocks.{block}"
        for i in range(c["layers_per_block"]):
            x = resnet(g, x, p + f".resnets.{i}", groups, eps, time)
            if kind == "CrossAttnDownBlock2D":
                x = triple(x, p, i)
            skips.append(x)
        if block != len(c["down_block_types"]) - 1:
            x = g.conv(x, p + ".downsamplers.0.conv", stride=2, padding=1)
            skips.append(x)
        if debug:
            g.output(x, f"down_{block}")
    x = resnet(g, x, "mid_block.resnets.0", groups, eps, time)
    x = triple(x, "mid_block", 0)
    x = resnet(g, x, "mid_block.resnets.1", groups, eps, time)
    if debug:
        g.output(x, "mid")
    for block, kind in enumerate(c["up_block_types"]):
        p = f"up_blocks.{block}"
        for i in range(c["layers_per_block"] + 1):
            x = resnet(g, g.cat([x, skips.pop()], 1), p + f".resnets.{i}", groups, eps, time)
            if kind == "CrossAttnUpBlock2D":
                x = triple(x, p, i)
        if block != len(c["up_block_types"]) - 1:
            x = g.conv(upsample(g, x), p + ".upsamplers.0.conv", padding=1)
        if debug:
            g.output(x, f"up_{block}")
    x = g.conv(g.silu(group_norm(g, x, "conv_norm_out", groups, eps)), "conv_out", padding=1)
    g.output(x, "noise_prediction")


def vae(g, c, height=64, width=16, debug=False):
    x = g.input("latents", trt.float32, (1, c["latent_channels"], height, width))
    x = g.conv(g.div(x, c["scaling_factor"]), "post_quant_conv")
    x = g.conv(x, "decoder.conv_in", padding=1)
    groups = c["norm_num_groups"]
    x = resnet(g, x, "decoder.mid_block.resnets.0", groups, 1e-6)
    p = "decoder.mid_block.attentions.0"
    y = tokens(g, group_norm(g, x, p + ".group_norm", groups, 1e-6))
    x = g.add(x, spatial(g, attend(g, y, y, p, 1, bias=True), height, width))
    x = resnet(g, x, "decoder.mid_block.resnets.1", groups, 1e-6)
    if debug:
        g.output(x, "vae_mid")
    for block in range(len(c["block_out_channels"])):
        p = f"decoder.up_blocks.{block}"
        for i in range(c["layers_per_block"] + 1):
            x = resnet(g, x, p + f".resnets.{i}", groups, 1e-6)
        if block != len(c["block_out_channels"]) - 1:
            x = g.conv(upsample(g, x), p + ".upsamplers.0.conv", padding=1)
        if debug:
            g.output(x, f"vae_up_{block}")
    x = g.conv(
        g.silu(group_norm(g, x, "decoder.conv_norm_out", groups, 1e-6)),
        "decoder.conv_out",
        padding=1,
    )
    g.output(x, "spectrogram")


def conv1d(g, x, p, stride=1, dilation=1, padding=0, deconv=False):
    kind = numpy_type(x.dtype)
    weight = np.ascontiguousarray(g.weight(p + ".weight")[:, :, :, None], dtype=kind)
    bias = g.weight(p + ".bias").astype(kind)
    create = g.n.add_deconvolution_nd if deconv else g.n.add_convolution_nd
    layer = create(
        x, weight.shape[1] if deconv else weight.shape[0], weight.shape[2:], weight, bias
    )
    g.storage += [weight, bias]
    layer.stride_nd = (stride, 1)
    layer.padding_nd = (padding, 0)
    layer.dilation_nd = (dilation, 1)
    return layer.get_output(0)


def leaky(g, x, slope):
    layer = g.n.add_activation(x, trt.ActivationType.LEAKY_RELU)
    layer.alpha = slope
    return layer.get_output(0)


def vocoder(g, c, frames=256, debug=False):
    x = g.input("spectrogram", trt.float32, (1, 1, frames, c["model_in_dim"]))
    x = g.transpose(x, (0, 3, 2, 1))
    x = conv1d(g, x, "conv_pre", padding=3)
    slope = c["leaky_relu_slope"]
    kernels = c["resblock_kernel_sizes"]
    for i, (rate, kernel) in enumerate(
        zip(c["upsample_rates"], c["upsample_kernel_sizes"], strict=True)
    ):
        x = conv1d(
            g,
            leaky(g, x, slope),
            f"upsampler.{i}",
            stride=rate,
            padding=(kernel - rate) // 2,
            deconv=True,
        )
        branches = []
        for j, k in enumerate(kernels):
            y = x
            for q, dilation in enumerate(c["resblock_dilation_sizes"][j]):
                p = f"resblocks.{i * len(kernels) + j}"
                z = conv1d(
                    g,
                    leaky(g, y, slope),
                    p + f".convs1.{q}",
                    dilation=dilation,
                    padding=(k * dilation - dilation) // 2,
                )
                z = conv1d(g, leaky(g, z, slope), p + f".convs2.{q}", padding=(k - 1) // 2)
                y = g.add(y, z)
            branches.append(y)
        x = branches[0]
        for branch in branches[1:]:
            x = g.add(x, branch)
        x = g.div(x, len(branches))
        if debug:
            g.output(x, f"vocoder_up_{i}")
    x = leaky(g, x, 0.01)
    if debug:
        g.output(x, "vocoder_post_input")
    x = g.activate(conv1d(g, x, "conv_post", padding=3), trt.ActivationType.TANH)
    g.output(g.reshape(x, (1, x.shape[2])), "waveform")


def ddim(g, height=64, width=16, channels=8):
    shape = (1, channels, height, width)
    latent = g.n.add_input("latents", trt.float32, shape)
    unconditional = g.n.add_input("unconditional", trt.float32, shape)
    conditional = g.n.add_input("conditional", trt.float32, shape)
    scalar = (1, 1, 1, 1)
    alpha = g.n.add_input("alpha", trt.float32, scalar)
    previous = g.n.add_input("previous_alpha", trt.float32, scalar)
    guidance = g.n.add_input("guidance", trt.float32, scalar)
    epsilon = g.add(unconditional, g.mul(guidance, g.sub(conditional, unconditional)))
    clean = g.div(
        g.sub(
            latent,
            g.mul(
                g.unary(g.sub(g.constant(np.ones(scalar)), alpha), trt.UnaryOperation.SQRT), epsilon
            ),
        ),
        g.unary(alpha, trt.UnaryOperation.SQRT),
    )
    result = g.add(
        g.mul(g.unary(previous, trt.UnaryOperation.SQRT), clean),
        g.mul(
            g.unary(g.sub(g.constant(np.ones(scalar)), previous), trt.UnaryOperation.SQRT), epsilon
        ),
    )
    g.output(result, "next_latents")

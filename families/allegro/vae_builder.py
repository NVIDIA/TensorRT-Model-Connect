# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Graph for one Allegro VAE decoder tile.

Engine input and output stay FP32; the decoder computes in the graph precision (BF16 in the
bundle) with FP32 normalization statistics, SiLU and mid-block attention.
"""

TILE_LATENT = (1, 4, 6, 40, 40)
CHANNELS = (512, 512, 256, 128)
GROUPS = 32


def vae_decoder_tensors():
    shapes = {}

    def affine(name, channels):
        shapes[f"{name}.weight"] = (channels,)
        shapes[f"{name}.bias"] = (channels,)

    def projection(name, out_channels, in_channels, *kernel):
        shapes[f"{name}.weight"] = (out_channels, in_channels, *kernel)
        shapes[f"{name}.bias"] = (out_channels,)

    def residual(name, in_channels, out_channels):
        affine(f"{name}.norm1", in_channels)
        affine(f"{name}.norm2", out_channels)
        projection(f"{name}.conv1", out_channels, in_channels, 3, 3)
        projection(f"{name}.conv2", out_channels, out_channels, 3, 3)
        if in_channels != out_channels:
            projection(f"{name}.conv_shortcut", out_channels, in_channels, 1, 1)

    def temporal(name, channels, upsample=False):
        side = 3 if upsample else 1
        for i, offset in enumerate((2, 3, 3, 2), start=1):
            layer = f"{name}.conv{i}"
            affine(f"{layer}.0", channels)
            expands = upsample and i == 1
            projection(
                f"{layer}.{offset}",
                channels * (2 if expands else 1),
                channels,
                1 if expands else 3,
                side,
                side,
            )

    projection("post_quant_conv", 4, 4, 1, 1)
    projection("decoder.conv_in", 512, 4, 3, 3)
    projection("decoder.temp_conv_in", 512, 512, 3, 1, 1)
    for i in range(2):
        residual(f"decoder.mid_block.resnets.{i}", 512, 512)
        temporal(f"decoder.mid_block.temp_convs.{i}", 512)
    prefix = "decoder.mid_block.attentions.0"
    affine(f"{prefix}.group_norm", 512)
    for component in ("to_q", "to_k", "to_v", "to_out.0"):
        projection(f"{prefix}.{component}", 512, 512)

    for index, channels in enumerate(CHANNELS):
        prefix = f"decoder.up_blocks.{index}"
        for i in range(3):
            inputs = CHANNELS[max(0, index - 1)] if i == 0 else channels
            residual(f"{prefix}.resnets.{i}", inputs, channels)
            temporal(f"{prefix}.temp_convs.{i}", channels)
        if index in (1, 2):
            temporal(f"{prefix}.temp_conv_up", channels, upsample=True)
        if index != 3:
            projection(f"{prefix}.upsamplers.0.conv", channels, channels, 3, 3)

    affine("decoder.conv_norm_out", 128)
    projection("decoder.temp_conv_out", 128, 128, 3, 1, 1)
    projection("decoder.conv_out", 3, 128, 3, 3)
    return shapes


def build_vae_decoder_network(graph, weights):
    import tensorrt as trt

    weights.require_tensors(vae_decoder_tensors())
    network = graph.network
    latent = network.add_input("latents", trt.float32, TILE_LATENT)

    def conv2d(x, name, padding=0):
        return graph.conv2d(x, weights[f"{name}.weight"], weights[f"{name}.bias"], padding=padding)

    def conv3d(x, name, padding=(0, 0, 0)):
        return graph.conv3d(x, weights[f"{name}.weight"], weights[f"{name}.bias"], padding=padding)

    def flatten_frames(x):
        _, channels, frames, height, width = x.shape
        return graph.reshape(graph.transpose(x, (0, 2, 1, 3, 4)), (frames, channels, height, width))

    def unflatten_frames(x):
        return graph.transpose(graph.reshape(x, (1, *x.shape)), (0, 2, 1, 3, 4))

    def norm(x, name, eps=1e-6):
        if len(x.shape) == 4:
            frames, channels, height, width = x.shape
            grouped = graph.reshape(x, (frames, channels, 1, height, width))
            output = norm(grouped, name, eps)
            return graph.reshape(output, tuple(x.shape))
        return graph.group_norm_3d(
            x, GROUPS, weights[f"{name}.weight"], weights[f"{name}.bias"], eps
        )

    def residual(x, name):
        h = conv2d(graph.silu(norm(x, f"{name}.norm1")), f"{name}.conv1", padding=1)
        h = conv2d(graph.silu(norm(h, f"{name}.norm2")), f"{name}.conv2", padding=1)
        if h.shape[1] != x.shape[1]:
            x = conv2d(x, f"{name}.conv_shortcut")
        return graph.add(x, h)

    def replicate_temporal_edges(x):
        _, channels, frames, height, width = x.shape
        edge_shape = (1, channels, 1, height, width)
        first = graph.slice(x, (0, 0, 0, 0, 0), edge_shape)
        last = graph.slice(x, (0, 0, frames - 1, 0, 0), edge_shape)
        return graph.concat([first, x, last], 2)

    def temporal(x, name, *, upsample=False):
        _, channels, frames, height, width = x.shape
        identity = x
        if upsample:
            identity = graph.resize_nearest_nd(x, (1, channels, frames * 2, height, width))
        for i, offset in enumerate((2, 3, 3, 2), start=1):
            prefix = f"{name}.conv{i}"
            expands = upsample and i == 1
            if not expands:
                x = replicate_temporal_edges(x)
            x = graph.silu(norm(x, f"{prefix}.0", eps=1e-5))
            side_padding = int(upsample)
            x = conv3d(x, f"{prefix}.{offset}", (0, side_padding, side_padding))
            if expands:
                x = graph.reshape(x, (1, 2, channels, frames, height, width))
                x = graph.transpose(x, (0, 2, 3, 1, 4, 5))
                x = graph.reshape(x, (1, channels, frames * 2, height, width))
        return graph.add(identity, x)

    def mid_attention(x):
        name = "decoder.mid_block.attentions.0"
        flat = flatten_frames(x)
        frames, channels, height, width = flat.shape
        h = graph.transpose(
            graph.reshape(norm(flat, f"{name}.group_norm"), (frames, channels, height * width)),
            (0, 2, 1),
        )
        q, k, v = (
            graph.linear(h, weights[f"{name}.to_{p}.weight"], weights[f"{name}.to_{p}.bias"])
            for p in ("q", "k", "v")
        )
        q, k, v = (graph.reshape(y, (frames, 1, height * width, channels)) for y in (q, k, v))
        q = graph.mul(q, graph.scalar(channels**-0.5, q))
        h = graph.reshape(graph.fp32_attention(q, k, v), (frames, height * width, channels))
        h = graph.linear(h, weights[f"{name}.to_out.0.weight"], weights[f"{name}.to_out.0.bias"])
        h = graph.reshape(graph.transpose(h, (0, 2, 1)), tuple(flat.shape))
        return unflatten_frames(graph.add(flat, h))

    x = conv2d(flatten_frames(graph.cast(latent, graph.dtype)), "post_quant_conv")
    x = unflatten_frames(conv2d(x, "decoder.conv_in", padding=1))
    x = graph.add(x, conv3d(x, "decoder.temp_conv_in", (1, 0, 0)))
    for i in range(2):
        if i == 1:
            x = mid_attention(x)
        x = unflatten_frames(residual(flatten_frames(x), f"decoder.mid_block.resnets.{i}"))
        x = temporal(x, f"decoder.mid_block.temp_convs.{i}")

    for index in range(4):
        name = f"decoder.up_blocks.{index}"
        for i in range(3):
            x = unflatten_frames(residual(flatten_frames(x), f"{name}.resnets.{i}"))
            x = temporal(x, f"{name}.temp_convs.{i}")
        if index in (1, 2):
            x = temporal(x, f"{name}.temp_conv_up", upsample=True)
        if index != 3:
            flat = flatten_frames(x)
            frames, channels, height, width = flat.shape
            flat = graph.resize_nearest_nd(flat, (frames, channels, 2 * height, 2 * width))
            x = unflatten_frames(conv2d(flat, f"{name}.upsamplers.0.conv", padding=1))

    x = unflatten_frames(graph.silu(norm(flatten_frames(x), "decoder.conv_norm_out")))
    x = graph.add(x, conv3d(x, "decoder.temp_conv_out", (1, 0, 0)))
    output = unflatten_frames(conv2d(flatten_frames(x), "decoder.conv_out", padding=1))
    output = graph.cast(output, trt.float32)
    output.name = "frames"
    network.mark_output(output)

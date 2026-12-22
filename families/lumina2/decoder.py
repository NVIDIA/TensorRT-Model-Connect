# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Lumina 2's AutoencoderKL image decoder."""



def _conv(g, weights, x, name):
    import tensorrt as trt

    kernel = weights[f"{name}.weight"]
    channels, _, height, width = kernel.shape
    x = g.cast(x, g.dtype)
    layer = g.net.add_convolution_nd(x, channels, (height, width), trt.Weights(), trt.Weights())
    layer.set_input(1, g.constant(kernel, g.dtype))
    layer.padding_nd = (height // 2, width // 2)
    bias = g.constant(weights[f"{name}.bias"].reshape(1, channels, 1, 1), g.dtype)
    return g.add(layer.get_output(0), bias)


def _norm(g, weights, x, groups, name):
    n, c, h, w = x.shape
    grouped = g.reshape(x, (n, groups, (c // groups) * h * w))
    normed = g.reshape(g.normalize(grouped, 1e-6, center=True), (n, c, h, w))
    scale = g.constant(weights[f"{name}.weight"].reshape(1, c, 1, 1))
    bias = g.constant(weights[f"{name}.bias"].reshape(1, c, 1, 1))
    return g.cast(g.add(g.mul(normed, scale), bias), x.dtype)


def _resnet(g, weights, x, channels, groups, name):
    h = _conv(g, weights, g.silu(_norm(g, weights, x, groups, f"{name}.norm1")), f"{name}.conv1")
    h = _conv(g, weights, g.silu(_norm(g, weights, h, groups, f"{name}.norm2")), f"{name}.conv2")
    if x.shape[1] != channels:
        x = _conv(g, weights, x, f"{name}.conv_shortcut")
    return g.add(x, h)


def _attention(g, weights, x, groups, name):
    _, channels, height, width = x.shape
    tokens = height * width
    h = _norm(g, weights, x, groups, f"{name}.group_norm")
    h = g.transpose(g.reshape(h, (1, channels, tokens)), (0, 2, 1))
    q, k, v = (
        g.reshape(g.linear(h, weights[f"{name}.to_{key}.weight"], weights[f"{name}.to_{key}.bias"]),
                  (1, 1, tokens, channels))
        for key in ("q", "k", "v")
    )
    h = g.reshape(g.attention(q, k, v, scale=channels**-0.5), (1, tokens, channels))
    h = g.linear(h, weights[f"{name}.to_out.0.weight"], weights[f"{name}.to_out.0.bias"])
    return g.add(x, g.reshape(g.transpose(h, (0, 2, 1)), (1, channels, height, width)))


def _upsample(g, x):
    import tensorrt as trt

    layer = g.net.add_resize(x)
    layer.resize_mode = trt.InterpolationMode.NEAREST
    layer.coordinate_transformation = trt.ResizeCoordinateTransformation.ASYMMETRIC
    layer.nearest_rounding = trt.ResizeRoundMode.FLOOR
    layer.scales = [1.0, 1.0, 2.0, 2.0]
    return layer.get_output(0)


def build_decoder(g, weights, height, width):
    import tensorrt as trt

    latent = g.net.add_input("latents", trt.float32, (1, 16, height, width))
    unscaled = g.mul(latent, g.scalar(1.0 / 0.3611, latent))
    x = _conv(g, weights, g.add(unscaled, g.scalar(0.1159, unscaled)), "decoder.conv_in")
    groups = 32
    mid_channels = 512
    x = _resnet(g, weights, x, mid_channels, groups, "decoder.mid_block.resnets.0")
    x = _attention(g, weights, x, groups, "decoder.mid_block.attentions.0")
    x = _resnet(g, weights, x, mid_channels, groups, "decoder.mid_block.resnets.1")
    blocks = 4
    for index, channels in enumerate((512, 512, 256, 128)):
        name = f"decoder.up_blocks.{index}"
        for block in range(3):
            x = _resnet(g, weights, x, channels, groups, f"{name}.resnets.{block}")
        if index + 1 < blocks:
            x = _conv(g, weights, _upsample(g, x), f"{name}.upsamplers.0.conv")
    x = g.silu(_norm(g, weights, x, groups, "decoder.conv_norm_out"))
    g.output(_conv(g, weights, x, "decoder.conv_out"), "image")


Shapes = dict[str, tuple[int, ...]]


def _linear(shapes: Shapes, prefix: str, output: int, width: int, *, bias: bool = False) -> None:
    shapes[f"{prefix}.weight"] = (output, width)
    if bias:
        shapes[f"{prefix}.bias"] = (output,)


def _convolution(shapes: Shapes, prefix: str, output: int, width: int, kernel: int) -> None:
    shapes[f"{prefix}.weight"] = (output, width, kernel, kernel)
    shapes[f"{prefix}.bias"] = (output,)


def _affine_shape(shapes: Shapes, prefix: str, width: int) -> None:
    shapes[f"{prefix}.weight"] = (width,)
    shapes[f"{prefix}.bias"] = (width,)


def _resnet_shapes(shapes: Shapes, name: str, input_channels: int, output_channels: int) -> None:
    _affine_shape(shapes, f"{name}.norm1", input_channels)
    _affine_shape(shapes, f"{name}.norm2", output_channels)
    _convolution(shapes, f"{name}.conv1", output_channels, input_channels, 3)
    _convolution(shapes, f"{name}.conv2", output_channels, output_channels, 3)
    if input_channels != output_channels:
        _convolution(shapes, f"{name}.conv_shortcut", output_channels, input_channels, 1)


def decoder_shapes() -> Shapes:
    channels = 512
    shapes: Shapes = {}
    _convolution(shapes, "decoder.conv_in", channels, 16, 3)
    _resnet_shapes(shapes, "decoder.mid_block.resnets.0", channels, channels)
    _resnet_shapes(shapes, "decoder.mid_block.resnets.1", channels, channels)
    attention = "decoder.mid_block.attentions.0"
    _affine_shape(shapes, f"{attention}.group_norm", channels)
    for suffix in ("to_q", "to_k", "to_v", "to_out.0"):
        _linear(shapes, f"{attention}.{suffix}", channels, channels, bias=True)
    for index, output_channels in enumerate((512, 512, 256, 128)):
        name = f"decoder.up_blocks.{index}"
        for layer in range(3):
            _resnet_shapes(shapes, f"{name}.resnets.{layer}", channels, output_channels)
            channels = output_channels
        if index + 1 < 4:
            _convolution(shapes, f"{name}.upsamplers.0.conv", channels, channels, 3)
    _affine_shape(shapes, "decoder.conv_norm_out", channels)
    _convolution(shapes, "decoder.conv_out", 3, channels, 3)
    return shapes

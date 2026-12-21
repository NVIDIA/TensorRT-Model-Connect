# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate the complete safetensors header for the supported detector topology."""

from .support import BACKBONE


def expected_shapes():
    shapes = {}

    def conv(key, out_channels, in_channels, kernel, *, bias=False, transpose=False):
        spatial = (kernel, kernel) if isinstance(kernel, int) else kernel
        channels = (in_channels, out_channels) if transpose else (out_channels, in_channels)
        shapes[key + ".weight"] = (*channels, *spatial)
        if bias:
            shapes[key + ".bias"] = (out_channels,)

    def with_norm(
        key, out_channels, in_channels, kernel, *, norm="normalization", bias=False, transpose=False
    ):
        conv(
            key + ".convolution", out_channels, in_channels, kernel, bias=bias, transpose=transpose
        )
        for name in ("weight", "bias", "running_mean", "running_var"):
            shapes[f"{key}.{norm}.{name}"] = (out_channels,)

    backbone = "model.backbone.encoder"
    for layer, output, source, size in (
        ("stem1", 64, 3, 3),
        ("stem2a", 32, 64, 2),
        ("stem2b", 64, 32, 2),
        ("stem3", 64, 128, 3),
        ("stem4", 128, 64, 1),
    ):
        with_norm(f"{backbone}.convolution.{layer}", output, source, size)

    neck = "model.neck"
    for index, stage in enumerate(BACKBONE["block_configs"]):
        for block, (kernel, source, output, stride, squeeze) in enumerate(stage):
            key = f"{backbone}.blocks.{index}.blocks.{block}"
            if source == output and stride == 1:
                conv(key + ".token_conv", source, 1, kernel, bias=True)
            else:
                with_norm(key + ".token_conv", source, 1, kernel)
            if squeeze:
                se = key + ".token_squeeze_excitation.convolutions"
                conv(se + ".0", source // 4, source, 1, bias=True)
                conv(se + ".2", source, source // 4, 1, bias=True)
            with_norm(key + ".channel_conv1", source * 2, source, 1)
            with_norm(key + ".channel_conv2", output, source * 2, 1)

        conv(f"{neck}.input_channel_adjustment_convolution.{index}", 256, stage[-1][2], 1)
        conv(f"{neck}.input_feature_projection_convolution.{index}", 64, 256, 9, bias=True)
        conv(f"{neck}.path_aggregation_lateral_convolution.{index}", 64, 64, 9, bias=True)
        if index:
            conv(f"{neck}.path_aggregation_head_convolution.{index - 1}", 64, 64, 3)
        block = f"{neck}.intraclass_blocks.{index}"
        conv(block + ".conv_reduce_channel", 32, 64, 1, bias=True)
        for ratio, size in (("long", 7), ("mid", 5), ("short", 3)):
            for name, shape in (
                ("vertical_long_to_small_conv", (size, 1)),
                ("horizontal_small_to_long_conv", (1, size)),
                ("symmetric_conv_long", (size, size)),
            ):
                conv(f"{block}.{name}_{ratio}ratio", 32, 32, shape, bias=True)
        with_norm(block + ".conv_final", 64, 32, 1, norm="norm", bias=True)

    with_norm("head.conv_down", 64, 256, 3, norm="norm")
    with_norm("head.conv_up", 64, 64, 2, norm="norm", bias=True, transpose=True)
    conv("head.conv_final", 1, 64, 2, bias=True, transpose=True)
    return shapes


def validate_weight_shapes(shapes):
    expected = expected_shapes()
    missing = sorted(expected.keys() - shapes.keys())
    unexpected = sorted(shapes.keys() - expected.keys())
    if missing or unexpected:
        raise ValueError(
            f"invalid PP-OCRv6 weight keys: missing={missing}, unexpected={unexpected}"
        )
    for key, shape in expected.items():
        if tuple(shapes[key]) != shape:
            raise ValueError(f"invalid PP-OCRv6 weight shape for {key}: expected {shape}")

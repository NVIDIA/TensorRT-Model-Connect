# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate the complete safetensors header for the supported detector topology."""

from .support import HGNET_STAGES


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

    backbone = "model.backbone"
    for layer, output, source, size in (
        ("stem1", 32, 3, 3),
        ("stem2a", 16, 32, 2),
        ("stem2b", 32, 16, 2),
        ("stem3", 32, 64, 3),
        ("stem4", 48, 32, 1),
    ):
        with_norm(f"{backbone}.embedder.{layer}", output, source, size)

    neck = "model.neck"
    for index, (source, middle, output, depth, kernel) in enumerate(HGNET_STAGES):
        stage = f"{backbone}.encoder.stages.{index}"
        if index:
            with_norm(stage + ".downsample", source, 1, 3)
        for block in range(depth):
            key = f"{stage}.blocks.{block}"
            block_input = output if block else source
            for layer in range(6):
                layer_input = middle if layer else block_input
                prefix = f"{key}.layers.{layer}"
                if index >= 2:
                    with_norm(prefix + ".conv1", middle, layer_input, 1)
                    with_norm(prefix + ".conv2", middle, 1, kernel)
                else:
                    with_norm(prefix, middle, layer_input, kernel)
            with_norm(key + ".aggregation.0", output // 2, block_input + 6 * middle, 1)
            with_norm(key + ".aggregation.1", output, output // 2, 1)

        conv(f"{neck}.input_channel_adjustment_convolution.{index}", 256, output, 1)
        conv(f"{neck}.input_feature_projection_convolution.{index}", 64, 256, 9)
        conv(f"{neck}.path_aggregation_lateral_convolution.{index}", 64, 64, 9)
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

    with_norm("head.binarize_head.conv_down", 64, 256, 3, norm="norm")
    with_norm("head.binarize_head.conv_up", 64, 64, 2, norm="norm", bias=True, transpose=True)
    conv("head.binarize_head.conv_final", 1, 64, 2, bias=True, transpose=True)
    with_norm("head.local_refinement_module.convolution_backbone", 64, 65, 3, norm="norm")
    conv("head.local_refinement_module.convolution_final", 1, 64, 1, bias=True)
    return shapes


def validate_weight_shapes(shapes):
    expected = expected_shapes()
    missing = sorted(expected.keys() - shapes.keys())
    unexpected = sorted(shapes.keys() - expected.keys())
    if missing or unexpected:
        raise ValueError(
            f"invalid PP-OCRv5 weight keys: missing={missing}, unexpected={unexpected}"
        )
    for key, shape in expected.items():
        if tuple(shapes[key]) != shape:
            raise ValueError(f"invalid PP-OCRv5 weight shape for {key}: expected {shape}")

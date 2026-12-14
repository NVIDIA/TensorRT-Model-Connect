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
        ("stem1", 16, 3, 3),
        ("stem2a", 8, 16, 2),
        ("stem2b", 16, 8, 2),
        ("stem3", 16, 32, 3),
        ("stem4", 32, 16, 1),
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

        insert = f"{neck}.insert_conv.{index}"
        conv(insert + ".in_conv", 64, stage[-1][2], 1)
        block = insert + ".squeeze_excitation_block"
        conv(block + ".conv1", 16, 64, 1, bias=True)
        conv(block + ".conv2", 64, 16, 1, bias=True)
        project = f"{neck}.input_conv.{index}"
        conv(project + ".depthwise_convolution", 64, 1, 5, bias=True)
        conv(project + ".pointwise_convolution", 16, 64, 1)
        excitation = project + ".squeeze_excitation_module"
        conv(excitation + ".conv1", 4, 16, 1, bias=True)
        conv(excitation + ".conv2", 16, 4, 1, bias=True)

    with_norm("head.conv_down", 16, 64, 3, norm="norm")
    with_norm("head.conv_up", 16, 16, 2, norm="norm", bias=True, transpose=True)
    conv("head.conv_final", 1, 16, 2, bias=True, transpose=True)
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


def fold_batch_norm(weight, bias, running_mean, running_var):
    import numpy as np

    # Compute before narrowing so the product in the shift can cancel safely.
    scale = weight.astype(np.float64) / np.sqrt(running_var.astype(np.float64) + 1e-5)
    shift = bias.astype(np.float64) - running_mean.astype(np.float64) * scale
    limit = np.finfo(np.float32).max
    if not all(np.all(np.isfinite(value) & (np.abs(value) <= limit)) for value in (scale, shift)):
        raise ValueError("batch-normalization coefficients exceed the finite FP32 range")
    return scale.astype(np.float32), shift.astype(np.float32)

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check checkpoint tensors against the supported tiny recognition graph."""

import numpy as np
from safetensors import safe_open

from .support import STAGES, VOCAB_SIZE

BACKBONE = "model.backbone.encoder"


def expected_shapes():
    shapes = {}

    def norm(key, channels):
        for field in ("weight", "bias", "running_mean", "running_var"):
            shapes[f"{key}.{field}"] = (channels,)

    def conv(key, output, inputs, spatial, *, bias=False, normalized=False):
        prefix = f"{key}.convolution" if normalized else key
        shapes[prefix + ".weight"] = (output, inputs, *spatial)
        if bias:
            shapes[prefix + ".bias"] = (output,)
        if normalized:
            norm(key + ".normalization", output)

    conv(f"{BACKBONE}.convolution.conv1", 24, 3, (3, 3), normalized=True)
    conv(f"{BACKBONE}.convolution.conv2", 48, 24, (3, 3), normalized=True)
    for stage, blocks in enumerate(STAGES):
        for block, (kernel, source, output, stride, use_se) in enumerate(blocks):
            key = f"{BACKBONE}.blocks.{stage}.blocks.{block}"
            residual = stride == 1 and source == output
            conv(
                key + ".token_conv",
                source,
                1,
                (kernel, kernel),
                bias=residual,
                normalized=not residual,
            )
            if use_se:
                se = key + ".token_squeeze_excitation.convolutions"
                conv(se + ".0", source // 4, source, (1, 1), bias=True)
                conv(se + ".2", source, source // 4, (1, 1), bias=True)
            conv(key + ".channel_conv1", source * 2, source, (1, 1), normalized=True)
            conv(key + ".channel_conv2", output, source * 2, (1, 1), normalized=True)

    conv("head.conv1", 160, 1, (5,))
    conv("head.conv2", 160, 160, (1,))
    norm("head.norm1", 160)
    norm("head.norm2", 160)
    conv("head.fc1", 80, 160, (), bias=True)
    conv("head.fc2", VOCAB_SIZE, 80, (), bias=True)
    return shapes


def load_weights(path):
    expected = expected_shapes()
    with safe_open(path, framework="numpy") as reader:
        present = set(reader.keys())
        if present != expected.keys():
            raise ValueError(
                f"invalid PP-OCRv6 weights: missing={sorted(expected.keys() - present)}, "
                f"unexpected={sorted(present - expected.keys())}"
            )
        weights = {}
        for key, shape in expected.items():
            tensor = reader.get_slice(key)
            if tuple(tensor.get_shape()) != shape or tensor.get_dtype() != "F32":
                raise ValueError(f"expected FP32 PP-OCRv6 weight {key} with shape {shape}")
            value = reader.get_tensor(key)
            if not np.isfinite(value).all():
                raise ValueError(f"nonfinite PP-OCRv6 weight {key}")
            weights[key] = value
    return weights

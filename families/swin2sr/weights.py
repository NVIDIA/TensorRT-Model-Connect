# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Safetensors contract for the classical ×2 checkpoint."""

import numpy as np

from .config import DEPTHS, HEADS, WIDTH


def _shapes():
    shapes = {}

    def affine(prefix, out, *dims, bias=True):
        shapes[f"{prefix}.weight"] = (out, *dims)
        if bias:
            shapes[f"{prefix}.bias"] = (out,)

    affine("swin2sr.first_convolution", WIDTH, 3, 3, 3)
    affine("swin2sr.conv_after_body", WIDTH, WIDTH, 3, 3)
    embed = "swin2sr.embeddings.patch_embeddings"
    affine(f"{embed}.projection", WIDTH, WIDTH, 1, 1)
    affine(f"{embed}.layernorm", WIDTH)
    affine("swin2sr.layernorm", WIDTH)
    for index, depth in enumerate(DEPTHS):
        stage = f"swin2sr.encoder.stages.{index}"
        affine(f"{stage}.conv", WIDTH, WIDTH, 3, 3)
        affine(f"{stage}.patch_embed.projection", WIDTH, WIDTH, 1, 1)
        for layer_index in range(depth):
            block = f"{stage}.layers.{layer_index}"
            attention = f"{block}.attention.self"
            for projection in ("query", "key", "value"):
                affine(f"{attention}.{projection}", WIDTH, WIDTH, bias=projection != "key")
            shapes[f"{attention}.logit_scale"] = (HEADS, 1, 1)
            cpb = f"{attention}.continuous_position_bias_mlp"
            affine(f"{cpb}.0", 512, 2)
            affine(f"{cpb}.2", HEADS, 512, bias=False)
            affine(f"{block}.attention.output.dense", WIDTH, WIDTH)
            affine(f"{block}.intermediate.dense", 2 * WIDTH, WIDTH)
            affine(f"{block}.output.dense", WIDTH, 2 * WIDTH)
            affine(f"{block}.layernorm_before", WIDTH)
            affine(f"{block}.layernorm_after", WIDTH)
    affine("upsample.conv_before_upsample", 64, WIDTH, 3, 3)
    affine("upsample.upsample.convolution_0", 256, 64, 3, 3)
    affine("upsample.final_convolution", 3, 64, 3, 3)
    return shapes


def validate_weights(weights):
    shapes = _shapes()
    missing = shapes.keys() - weights.keys()
    unexpected = weights.keys() - shapes.keys()
    if missing or unexpected:
        raise ValueError(
            f"swin2sr checkpoint tensors differ: missing {sorted(missing)}, unexpected {sorted(unexpected)}"
        )
    for name, shape in shapes.items():
        tensor = weights[name]
        if tensor.shape != shape or tensor.dtype != np.float32 or not np.isfinite(tensor).all():
            raise ValueError(f"swin2sr expects finite FP32 tensor {name!r} with shape {shape}")

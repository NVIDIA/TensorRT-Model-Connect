# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Feature pyramid and mask features for MaskFormer."""

from . import graph as g
from .config import NORM_EPS

PREFIX = "model.pixel_level_module.decoder"


def _conv_group_norm(network, tensor, weights, prefix, padding):
    convolved = g.conv2d(network, tensor, weights[f"{prefix}.0.weight"], padding=padding)
    return g.group_norm(
        network, convolved, weights[f"{prefix}.1.weight"], weights[f"{prefix}.1.bias"], 32, NORM_EPS
    )


def build_mask_features(network, features, weights):
    current = _conv_group_norm(network, features[-1], weights, f"{PREFIX}.fpn.stem", 1)
    current = g.relu(network, current)
    for index, feature in enumerate(reversed(features[:-1])):
        prefix = f"{PREFIX}.fpn.layers.{index}"
        lateral = _conv_group_norm(network, feature, weights, f"{prefix}.proj", 0)
        upsampled = g.upsample_nearest(network, current, *g.shape(lateral)[-2:])
        current = _conv_group_norm(
            network, g.add(network, upsampled, lateral), weights, f"{prefix}.block", 1
        )
        current = g.relu(network, current)
    return g.conv2d(
        network,
        current,
        weights[f"{PREFIX}.mask_projection.weight"],
        weights[f"{PREFIX}.mask_projection.bias"],
        padding=1,
    )

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Project the four Swin-L stages and one stride-two extension to detector width."""

from __future__ import annotations

import numpy as np

from . import graph as g

_GROUPS = 32
_NORM_EPS = 1e-5
PREFIX = "model.input_proj_vision"


def _project(network, x, weights, index, stride, padding, dtype):
    conv = g.add_conv2d(
        network, x,
        weights[f"{PREFIX}.{index}.0.weight"], weights[f"{PREFIX}.{index}.0.bias"],
        stride=stride, padding=padding, dtype=dtype)
    return g.add_group_norm(
        network, conv,
        weights[f"{PREFIX}.{index}.1.weight"], weights[f"{PREFIX}.{index}.1.bias"],
        _GROUPS, _NORM_EPS, dtype)


def build_projections(network, features, weights, dtype=np.float32):
    """Return the five 256-channel levels the encoder flattens."""
    if len(features) != 4:
        raise ValueError("mm_grounding_dino expects four Swin stages")
    levels = [
        _project(network, feature, weights, index, (1, 1), (0, 0), dtype)
        for index, feature in enumerate(features)
    ]
    # The extra level strides the raw stride-32 map, not the projected one.
    levels.append(_project(network, features[-1], weights, len(features), (2, 2), (1, 1), dtype))
    return levels

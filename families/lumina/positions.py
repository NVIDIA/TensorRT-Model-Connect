# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Position and masking tables for the fixed spatial profile."""

import numpy as np

from .checkpoint import TEXT_LENGTH

MASKED_SCORE = np.float32(-1e30)


def _angles(positions, width):
    power = np.arange(0, width, 2, dtype=np.float32) / np.float32(width)
    frequency = np.float32(1) / np.power(np.float32(10000), power)
    return positions[..., None] * frequency


def text_rotary():
    angles = _angles(np.arange(TEXT_LENGTH, dtype=np.float32), 256)
    return tuple(
        table.reshape(1, 1, TEXT_LENGTH, 128) for table in (np.cos(angles), np.sin(angles))
    )


def image_rotary(grid=64):
    h, w = np.indices((grid, grid), dtype=np.float32)
    # Lumina's complex frequencies alternate the height and width axes.
    angles = np.stack((_angles(h, 36), _angles(w, 36)), axis=-1).reshape(1, 1, grid**2, 36)
    return np.cos(angles), np.sin(angles)


def causal_bias():
    invalid = np.triu(np.ones((TEXT_LENGTH, TEXT_LENGTH), dtype=np.bool_), k=1)
    return np.where(invalid, MASKED_SCORE, np.float32(0))[None, None]

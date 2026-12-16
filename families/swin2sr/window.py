# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build-time relative position bias and shifted-window mask."""

import math

import numpy as np


def _relative_coords_table(window: int) -> np.ndarray:
    offsets = np.arange(1 - window, window, dtype=np.float32) * (8.0 / (window - 1))
    coords = np.stack(np.meshgrid(offsets, offsets, indexing="ij"), axis=-1).reshape(-1, 2)
    return np.sign(coords) * np.log2(np.abs(coords) + 1.0) / 3.0


def relative_position_index(window: int) -> np.ndarray:
    positions = np.arange(window**2)
    rows, cols = np.divmod(positions, window)
    row_offsets = rows[:, None] - rows[None, :] + window - 1
    col_offsets = cols[:, None] - cols[None, :] + window - 1
    return row_offsets * (2 * window - 1) + col_offsets


def position_bias(first_weight, first_bias, second_weight, window: int) -> np.ndarray:
    hidden = np.maximum(_relative_coords_table(window) @ first_weight.T + first_bias, 0.0)
    logits = (hidden @ second_weight.T)[relative_position_index(window)].transpose(2, 0, 1)
    # Compute sigmoid using a nonpositive exponent even for large checkpoint values.
    magnitude = np.exp(-np.abs(logits))
    return 16.0 * np.where(logits >= 0, 1.0, magnitude) / (1.0 + magnitude)


def shift_mask(height: int, width: int, window: int, shift: int) -> np.ndarray:
    region = np.zeros((height, width), dtype=np.uint8)
    ranges = (slice(0, -window), slice(-window, -shift), slice(-shift, None))
    for row, row_slice in enumerate(ranges):
        for column, col_slice in enumerate(ranges):
            region[row_slice, col_slice] = row * len(ranges) + column
    tiled = region.reshape(height // window, window, width // window, window)
    positions = tiled.transpose(0, 2, 1, 3).reshape(-1, window**2)
    # Transformers Swin2SR applies the -100 mask twice.
    return np.where(positions[:, None, :] != positions[:, :, None], np.float32(-200), np.float32(0))


def logit_scale(raw: np.ndarray) -> np.ndarray:
    return np.exp(np.minimum(raw.reshape(-1), np.float32(math.log(100.0))))

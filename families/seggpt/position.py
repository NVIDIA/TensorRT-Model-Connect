# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Static positional tables for the fixed attention grid."""

import numpy as np


def _cubic_weights(distance):
    x = np.abs(distance)
    a = -0.75
    near = ((a + 2) * x - (a + 3)) * x * x + 1
    far = ((a * x - 5 * a) * x + 8 * a) * x - 4 * a
    return np.where(x < 1, near, np.where(x < 2, far, 0)).astype(np.float32)


def _resize_axis(grid, size, axis):
    grid = np.moveaxis(grid, axis, 0)
    scale = grid.shape[0] / size
    coord = (np.arange(size) + 0.5) * scale - 0.5
    taps = np.floor(coord).astype(np.int64)[:, None] + np.arange(-1, 3)
    weights = _cubic_weights(coord[:, None] - taps)
    samples = grid[np.clip(taps, 0, grid.shape[0] - 1)]
    return np.moveaxis(np.einsum("nt,nt...->n...", weights, samples), 0, axis)


def position_embeddings(table, source_grid, height, width):
    # The first entry is the pretraining CLS position.
    grid = table[0, 1:].reshape(source_grid, source_grid, table.shape[-1])
    # Interpolate across columns first, as in the reference bicubic kernel.
    return _resize_axis(_resize_axis(grid, width, 1), height, 0)[None]


def relative_position(table, size):
    positions = np.arange(size)
    return table[positions[:, None] - positions[None, :] + size - 1]

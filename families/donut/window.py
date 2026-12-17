# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Geometry constants for rectangular shifted-window attention."""

import numpy as np


def relative_position_index(window: int) -> np.ndarray:
    rows, columns = np.indices((window, window)).reshape(2, -1)
    row_offset = rows[:, None] - rows[None, :] + window - 1
    column_offset = columns[:, None] - columns[None, :] + window - 1
    return row_offset * (2 * window - 1) + column_offset


def shift_mask(height: int, width: int, window: int, shift: int) -> tuple[np.ndarray, np.ndarray]:
    """Represent the mask using at most four templates and one index per window."""
    position = np.arange(window)
    region = position >= window - shift
    row_regions = np.broadcast_to(region[:, None], (window, window)).ravel()
    col_regions = np.broadcast_to(region[None, :], (window, window)).ravel()
    row_cut = (row_regions[:, None] != row_regions[None, :])
    col_cut = (col_regions[:, None] != col_regions[None, :])
    templates = np.stack([np.zeros_like(row_cut), col_cut, row_cut, row_cut | col_cut])
    indexes = np.zeros((height // window, width // window), dtype=np.int32)
    indexes[-1, :] += 2
    indexes[:, -1] += 1
    return np.where(templates, np.float32(-100), np.float32(0)), indexes.ravel()

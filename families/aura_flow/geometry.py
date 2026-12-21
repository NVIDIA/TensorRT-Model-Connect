# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Position indexing for the AuraFlow patch embedder and UMT5 encoder."""

import math

import numpy as np


def centered_position_indices(height: int, width: int, count: int) -> np.ndarray:
    """Return the row-major indices of the centered latent patch rectangle."""
    side = math.isqrt(count)
    if side * side != count or not (1 <= height <= side and 1 <= width <= side):
        raise ValueError("patch grid does not fit the AuraFlow position table")
    row_start = side // 2 - height // 2
    column_start = side // 2 - width // 2
    rows = np.arange(row_start, row_start + height)
    columns = np.arange(column_start, column_start + width)
    return (rows[:, None] * side + columns[None, :]).ravel()


def relative_position_buckets(length: int, num_buckets: int, max_distance: int) -> np.ndarray:
    """UMT5 bidirectional buckets indexed by query and key position."""
    exact = num_buckets // 4
    if length < 1 or exact < 1 or num_buckets % 4 or max_distance <= exact:
        raise ValueError("invalid UMT5 position bucket dimensions")

    positions = np.arange(length)
    relative = positions[None, :] - positions[:, None]
    half = num_buckets // 2
    direction = (relative > 0) * half
    distance = np.abs(relative)
    log_distance = np.log(np.maximum(distance, exact).astype(np.float32) / np.float32(exact))
    scaled = log_distance / np.float32(math.log(max_distance / exact)) * np.float32(half - exact)
    distant = np.minimum(exact + scaled.astype(np.int64), half - 1)
    return direction + np.where(distance < exact, distance, distant)

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Relative positions used by LongT5 local, global and causal attention."""

import numpy as np


def local_windows(block_count: int, block_size: int) -> tuple[np.ndarray, np.ndarray]:
    center = np.arange(block_count, dtype=np.int32) * block_size
    neighborhood = np.arange(-block_size, 2 * block_size, dtype=np.int32)
    return center[:, None] + neighborhood, neighborhood - np.arange(block_size)[:, None]


def relative_buckets(
    key_minus_query: np.ndarray, count: int, max_distance: int, *, bidirectional: bool
) -> np.ndarray:
    if bidirectional:
        count //= 2
        direction = (key_minus_query > 0) * count
        distance = np.abs(key_minus_query)
    else:
        direction = 0
        distance = np.maximum(-key_minus_query, 0)
    exact = count // 2
    clamped = np.clip(distance, exact, max_distance).astype(np.float32)
    fraction = np.log(clamped / exact) / np.log(np.float32(max_distance / exact))
    approximate = np.minimum(exact + (fraction * (count - exact)).astype(np.int32), count - 1)
    return np.asarray(direction + np.where(distance < exact, distance, approximate), dtype=np.int32)


def decoder_bucket_rows(capacity: int, count: int, max_distance: int) -> np.ndarray:
    positions = np.arange(capacity, dtype=np.int32)
    cache = relative_buckets(
        positions[None, :] - positions[:, None], count, max_distance, bidirectional=False
    )
    return np.pad(cache, ((0, 0), (0, 1)))

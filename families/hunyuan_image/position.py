# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Position frequencies and T5's bidirectional relative-position buckets."""

import numpy as np


def rotary_angles(positions: np.ndarray, width: int, theta: float) -> np.ndarray:
    """Return one angle per pair of channels."""
    frequencies = 1.0 / (theta ** (np.arange(0, width, 2, dtype=np.float32) / width))
    return positions.astype(np.float32)[..., None] * frequencies


def image_rotary_angles(height: int, width: int, axes: tuple[int, int], theta: float) -> np.ndarray:
    rows, columns = np.indices((height, width))
    return np.concatenate(
        [
            rotary_angles(rows.ravel(), axes[0], theta),
            rotary_angles(columns.ravel(), axes[1], theta),
        ],
        axis=-1,
    )


def relative_buckets(length: int, num_buckets: int, max_distance: int) -> np.ndarray:
    positions = np.arange(length, dtype=np.int32)
    relative = positions[None, :] - positions[:, None]
    per_direction = num_buckets // 2
    exact = per_direction // 2
    distance = np.abs(relative)
    bucket = exact + (
        np.log(np.maximum(distance, exact) / exact)
        / np.log(max_distance / exact)
        * (per_direction - exact)
    ).astype(np.int32)
    bucket = np.where(distance < exact, distance, np.minimum(bucket, per_direction - 1))
    return bucket + (relative > 0) * per_direction

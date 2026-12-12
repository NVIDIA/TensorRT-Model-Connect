# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""3D rotary position frequencies and T5 bidirectional relative-position buckets."""

from __future__ import annotations

import numpy as np


def rotary_angles(positions: np.ndarray, width: int, theta: float) -> np.ndarray:
    """Return one rotary angle per pair of channels."""
    if width <= 0 or width % 2:
        raise ValueError("rotary width must be a positive even integer")
    if not np.isfinite(theta) or theta <= 0.0 or theta > float(np.finfo(np.float32).max):
        raise ValueError(f"rope_theta={theta!r} must be positive and finite in FP32")
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        theta_f32 = np.float32(theta)
        frequencies = 1.0 / (theta_f32 ** (np.arange(0, width, 2, dtype=np.float32) / width))
        angles = positions.astype(np.float32)[..., None] * frequencies
        finite = (
            bool(theta_f32 > 0.0)
            and np.all(np.isfinite(frequencies))
            and np.all(frequencies > 0.0)
            and np.all(np.isfinite(angles))
            and np.all(np.isfinite(np.cos(angles)))
            and np.all(np.isfinite(np.sin(angles)))
        )
    if not finite:
        raise ValueError(f"rope_theta={theta!r} produces nonfinite rotary angles")
    return angles


def video_rotary_angles(
    frames: int,
    height: int,
    width: int,
    axes: tuple[int, int, int],
    theta: float,
) -> np.ndarray:
    """Return flattened ``(F * H * W, sum(axes) // 2)`` 3D RoPE angles in ``(F, H, W)`` order."""
    if min(frames, height, width) < 1:
        raise ValueError("video rotary dimensions must be positive")
    t_grid, h_grid, w_grid = np.indices((frames, height, width))
    return np.concatenate(
        [
            rotary_angles(t_grid.ravel(), axes[0], theta),
            rotary_angles(h_grid.ravel(), axes[1], theta),
            rotary_angles(w_grid.ravel(), axes[2], theta),
        ],
        axis=-1,
    )


def relative_buckets(length: int, num_buckets: int, max_distance: int) -> np.ndarray:
    """Compute bidirectional T5 relative-position bucket indices for ``length`` tokens."""
    if length < 1:
        raise ValueError("relative bucket length must be positive")
    if num_buckets < 4 or num_buckets % 2:
        raise ValueError("num_buckets must be even and at least four")
    per_direction = num_buckets // 2
    exact = per_direction // 2
    if max_distance <= exact:
        raise ValueError("max_distance must exceed num_buckets // 4")
    positions = np.arange(length, dtype=np.int32)
    relative = positions[None, :] - positions[:, None]
    distance = np.abs(relative)
    bucket = exact + (
        np.log(np.maximum(distance, exact) / exact)
        / np.log(max_distance / exact)
        * (per_direction - exact)
    ).astype(np.int32)
    bucket = np.where(distance < exact, distance, np.minimum(bucket, per_direction - 1))
    return bucket + (relative > 0) * per_direction

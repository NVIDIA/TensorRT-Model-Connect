# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Position and timestep frequencies for Cosmos Transfer2.5."""

import numpy as np

from .denoiser_layout import LatentLayout
from .denoiser_weights import HEAD_DIM, HIDDEN


def rotary_tables(layout: LatentLayout) -> tuple[np.ndarray, np.ndarray]:
    """Generate FPS-independent rotary factors in flattened T, H, W order."""
    spatial = 2 * (HEAD_DIM // 6)
    axis_widths = (HEAD_DIM - 2 * spatial, spatial, spatial)
    parts = []
    for axis, (size, width, stretch) in enumerate(
        zip(layout.patch_grid, axis_widths, (1, 3, 3), strict=True)
    ):
        theta = np.float32(10000 * stretch ** (width / (width - 2)))
        inverse = theta ** (-np.arange(0, width, 2, dtype=np.float32) / width)
        frequency = np.arange(size, dtype=np.float32)[:, None] * inverse[None, :]
        shape = [1, 1, 1, width // 2]
        shape[axis] = size
        parts.append(np.broadcast_to(frequency.reshape(shape), (*layout.patch_grid, width // 2)))

    angle = np.concatenate(parts + parts, axis=-1).reshape(1, 1, -1, HEAD_DIM)
    return np.cos(angle), np.sin(angle)


def timestep_frequencies() -> np.ndarray:
    half = HIDDEN // 2
    return np.exp(-np.log(10000) * np.arange(half, dtype=np.float64) / half).astype(np.float32)[
        None, :
    ]

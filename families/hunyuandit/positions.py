# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Position and timestep features for the fixed 1024-pixel profile."""

import numpy as np

from .checkpoint import LATENT_SIZE

GRID = LATENT_SIZE // 2
HEAD_DIM = 88


def image_rotary() -> tuple[np.ndarray, np.ndarray]:
    # The reference maps a square target onto its 512-pixel rotary grid.
    axis = np.arange(GRID, dtype=np.float32) * (32 / GRID)
    columns, rows = np.meshgrid(axis, axis, indexing="xy")
    half = HEAD_DIM // 2
    frequencies = np.float32(10000) ** (-np.arange(0, half, 2, dtype=np.float32) / half)
    grid = np.stack([columns.ravel(), rows.ravel()], axis=-1)
    angles = (grid[..., None] * frequencies).reshape(GRID * GRID, HEAD_DIM // 2)
    pairs = np.repeat(angles, 2, axis=-1)[None, None]
    return np.cos(pairs), np.sin(pairs)


def timestep_features(values: np.ndarray) -> np.ndarray:
    frequencies = np.exp(-np.log(np.float32(10000)) * np.arange(128, dtype=np.float32) / 128)
    angles = np.asarray(values, dtype=np.float32)[..., None] * frequencies
    return np.concatenate([np.cos(angles), np.sin(angles)], axis=-1)

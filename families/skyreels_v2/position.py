# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Position coefficients for SkyReels V2 latent patches."""

import numpy as np

from .profile import TEXT_LENGTH, Profile


def rotary_tables(profile: Profile) -> tuple[np.ndarray, np.ndarray]:
    _, _, frames, height, width = profile.latent_shape
    positions = np.indices((frames, height // 2, width // 2)).reshape(3, -1)
    # The reference divides 128 rotary channels into 44 temporal, 42
    # vertical and 42 horizontal channels. Each frequency rotates one pair.
    phases = np.concatenate(
        [
            axis[:, None] * np.power(10000.0, -np.arange(pairs, dtype=np.float64) / pairs)
            for axis, pairs in zip(positions, (22, 21, 21), strict=True)
        ],
        axis=1,
    )
    return np.cos(phases).astype(np.float32), np.sin(phases).astype(np.float32)


def umt5_buckets() -> np.ndarray:
    index = np.arange(TEXT_LENGTH)
    delta = index[None, :] - index[:, None]
    distance = np.abs(delta)
    large = 8 + (8 * np.log(np.maximum(distance, 8) / 8) / np.log(16)).astype(np.int32)
    return np.asarray(
        16 * (delta > 0) + np.where(distance < 8, distance, np.minimum(large, 15)),
        dtype=np.int32,
    )

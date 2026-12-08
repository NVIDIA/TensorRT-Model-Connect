# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Half-width tables for Olmo 3 rotate-half YaRN positions."""

from __future__ import annotations

import math

import numpy as np

from .config import ModelConfig


def rope_tables(cfg: ModelConfig, positions: int) -> tuple[np.ndarray, np.ndarray]:
    dim = cfg.head_dim
    index = np.arange(dim // 2, dtype=np.float32)
    wavelengths = np.power(np.float32(cfg.rope_theta), 2 * index / dim, dtype=np.float32)

    def correction_dim(beta: float) -> float:
        rotations = cfg.original_max_position_embeddings / (2 * math.pi * beta)
        return dim * math.log(rotations) / (2 * math.log(cfg.rope_theta))

    low = max(math.floor(correction_dim(cfg.beta_fast)), 0)
    high = min(math.ceil(correction_dim(cfg.beta_slow)), dim - 1)
    denominator = np.float32(high - low if low != high else 0.001)
    interpolation = np.clip((index - np.float32(low)) / denominator, 0.0, 1.0)
    inv_frequency = (1.0 - interpolation) / wavelengths + interpolation / (
        np.float32(cfg.rope_factor) * wavelengths
    )
    angles = np.arange(positions, dtype=np.float32)[:, None] * inv_frequency
    factor = np.float32(cfg.attention_factor)
    return np.cos(angles) * factor, np.sin(angles) * factor

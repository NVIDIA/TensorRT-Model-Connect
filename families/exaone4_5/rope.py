# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Rotary frequencies for the EXAONE 4.5 text decoder."""

import numpy as np

from .config import RopeConfig


def text_rope_tables(rope: RopeConfig, head_dim: int, context: int):
    """Half-width cosine and sine tables in the Llama 3 wavelength bands."""
    inverse = rope.theta ** (-np.arange(0, head_dim, 2, dtype=np.float64) / head_dim)
    wavelength = 2 * np.pi / inverse
    blend = np.clip(
        (rope.original_context / wavelength - rope.low_freq_factor)
        / (rope.high_freq_factor - rope.low_freq_factor),
        0.0,
        1.0,
    )
    inverse *= blend + (1.0 - blend) / rope.factor
    angles = np.arange(context, dtype=np.float64)[:, None] * inverse[None, :]
    return np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)

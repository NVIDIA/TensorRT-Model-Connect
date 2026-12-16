# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Position constants for T5Gemma attention."""

import numpy as np


def encoder_window(length, window):
    positions = np.arange(length)
    return np.abs(positions[:, None] - positions[None, :]) < window


def rotary_tables(length, head_dim, theta):
    frequencies = np.float32(1.0) / (
        np.float32(theta) ** (np.arange(0, head_dim, 2, dtype=np.float32) / head_dim)
    )
    angles = np.arange(length, dtype=np.float32)[:, None] * frequencies
    angles = np.concatenate((angles, angles), axis=-1)
    return np.cos(angles), np.sin(angles)

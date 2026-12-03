# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Indices and fixed coefficients for Autoformer's time-domain operations."""

import numpy as np


def correlation_indices(length: int) -> np.ndarray:
    time = np.arange(length, dtype=np.int32)
    delay = time[:, None]
    return time * length + (time - delay) % length


def moving_average_weights(length: int, window: int) -> np.ndarray:
    pos = np.arange(length)[:, None]
    offsets = np.arange(window) - window // 2
    indices = np.clip(pos + offsets, 0, length - 1)
    weights = np.zeros((length, length), dtype=np.float32)
    np.add.at(weights, (pos, indices), 1)
    return weights / window

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint arithmetic that must widen before multiplication or reduction."""

import numpy as np


def normalized_kernel(gain: np.ndarray, direction: np.ndarray) -> np.ndarray:
    weights = direction.astype(np.float32)
    norm = np.sqrt(np.sum(weights * weights, axis=(1, 2), keepdims=True))
    if not np.all(np.isfinite(norm) & (norm > 0)):
        raise ValueError("invalid Oobleck convolution norm")
    return weights * (gain.astype(np.float32) / norm)


def blocked_attention(length: int, *, causal: bool, window: int | None) -> np.ndarray:
    position = np.arange(length)
    offset = position[:, None] - position[None, :]
    if causal:
        return offset < 0
    if window is None:
        raise ValueError("window is required for noncausal masking")
    return np.abs(offset) > window

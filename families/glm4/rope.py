# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Default GLM4 rotary tables, with one angle per adjacent feature pair."""

import numpy as np

from .config import Glm4Config


def rope_tables(config: Glm4Config, length: int) -> tuple[np.ndarray, np.ndarray]:
    exponents = np.arange(0, config.rotary_dim, 2, dtype=np.float32) / config.rotary_dim
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            frequencies = np.reciprocal(np.power(np.float32(config.rope_theta), exponents))
            angles = np.arange(length, dtype=np.float32)[:, None] * frequencies[None, :]
    except FloatingPointError as error:
        raise ValueError("GLM4 RoPE angles must be finite in FP32") from error
    return np.cos(angles), np.sin(angles)

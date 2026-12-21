# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Default GLM-4 MoE rotary tables for non-interleaved partial RoPE."""

import numpy as np

from .config import Glm4MoeConfig


def rope_tables(config: Glm4MoeConfig, length: int) -> tuple[np.ndarray, np.ndarray]:
    if type(length) is not int or length < 1:
        raise ValueError("GLM-4 MoE RoPE table length must be a positive integer")
    exponents = np.arange(0, config.rotary_dim, 2, dtype=np.float32) / np.float32(config.rotary_dim)
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            frequencies = np.reciprocal(np.power(np.float32(config.rope_theta), exponents))
            angles = np.arange(length, dtype=np.float32)[:, None] * frequencies[None, :]
            cos = np.cos(angles)
            sin = np.sin(angles)
    except FloatingPointError as error:
        raise ValueError("GLM-4 MoE RoPE angles must be finite in FP32") from error
    if not (np.isfinite(cos).all() and np.isfinite(sin).all()):
        raise ValueError("GLM-4 MoE RoPE tables must be finite in FP32")
    return cos, sin

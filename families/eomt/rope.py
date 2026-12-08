# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fixed-resolution 2D rotary position tables for EoMT-DINOv3 inference."""

import numpy as np

from .config import EomtConfig


def rotary_tables(config: EomtConfig, prefix_tokens: int) -> tuple[np.ndarray, np.ndarray]:
    """Return broadcastable FP32 cosine and sine tables ordered as the input sequence."""
    if config.rope_theta is None:
        raise ValueError("rotary tables require an EoMT-DINOv3 configuration")
    head_dim = config.hidden_size // config.num_attention_heads
    centers_01 = (np.arange(config.grid_size, dtype=np.float32) + 0.5) / config.grid_size
    axis = 2 * centers_01 - 1
    centers = np.stack(np.meshgrid(axis, axis, indexing="ij"), axis=-1).reshape(-1, 2)
    exponent = np.arange(head_dim // 4, dtype=np.float32) * (4 / head_dim)
    inv_freq = 1 / np.power(np.float32(config.rope_theta), exponent)
    patch_angles = (np.float32(2 * np.pi) * centers[..., None]) * inv_freq
    angles = np.zeros((prefix_tokens + config.num_patches, head_dim), dtype=np.float32)
    angles[prefix_tokens:] = np.tile(patch_angles.reshape(config.num_patches, -1), (1, 2))
    return np.cos(angles)[None, None], np.sin(angles)[None, None]

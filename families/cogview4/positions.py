# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pure-NumPy rotary position tables for CogView4 (no TensorRT dependency)."""

from __future__ import annotations

import numpy as np


def compute_glm_rope_tables(
    max_seq_len: int, rotary_dim: int, theta: float
) -> tuple[np.ndarray, np.ndarray]:
    """Precompute interleaved FP32 ``(cos, signed_sin)`` of shape ``[1, 1, max_seq_len, rotary_dim]``."""
    inv_freq = (
        1.0 / (float(theta) ** (np.arange(0, rotary_dim, 2, dtype=np.float32) / float(rotary_dim)))
    ).astype(np.float32)
    positions = np.arange(max_seq_len, dtype=np.float32)
    angles = np.outer(positions, inv_freq).astype(np.float32)
    cos_inter = np.repeat(np.cos(angles), 2, axis=-1)[None, None, :, :]
    signs = np.tile(np.array([-1.0, 1.0], dtype=np.float32), rotary_dim // 2)[None, None, None, :]
    sin_inter = np.repeat(np.sin(angles), 2, axis=-1)[None, None, :, :] * signs
    return (
        np.ascontiguousarray(cos_inter, dtype=np.float32),
        np.ascontiguousarray(sin_inter, dtype=np.float32),
    )


def compute_2d_rope(
    patch_h: int,
    patch_w: int,
    head_dim: int,
    rope_axes_dim: tuple[int, int],
    theta: float = 10000.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact match for ``CogView4RotaryPosEmbed`` returning FP32 ``(cos, sin)`` of shape ``[1, L, 1, head_dim]``."""
    dim_h = head_dim // 2
    dim_w = head_dim // 2
    h_inv = (
        1.0 / (theta ** (np.arange(0, dim_h, 2, dtype=np.float32)[: dim_h // 2] / float(dim_h)))
    ).astype(np.float32)
    w_inv = (
        1.0 / (theta ** (np.arange(0, dim_w, 2, dtype=np.float32)[: dim_w // 2] / float(dim_w)))
    ).astype(np.float32)

    inner_h = ((np.arange(patch_h, dtype=np.int64) * int(rope_axes_dim[0])) // patch_h).astype(
        np.float32
    )
    inner_w = ((np.arange(patch_w, dtype=np.int64) * int(rope_axes_dim[1])) // patch_w).astype(
        np.float32
    )

    freqs_h = np.broadcast_to(np.outer(inner_h, h_inv)[:, None, :], (patch_h, patch_w, dim_h // 2))
    freqs_w = np.broadcast_to(np.outer(inner_w, w_inv)[None, :, :], (patch_h, patch_w, dim_w // 2))
    freqs = np.concatenate([freqs_h, freqs_w], axis=-1)
    freqs = np.concatenate([freqs, freqs], axis=-1).reshape(1, patch_h * patch_w, 1, head_dim)
    return (
        np.ascontiguousarray(np.cos(freqs), dtype=np.float32),
        np.ascontiguousarray(np.sin(freqs), dtype=np.float32),
    )

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""JoyImage rotary angles for adjacent hidden-state pairs."""

import numpy as np


def rotary_angles(
    frames: int, height: int, width: int, rotary_dims: tuple[int, int, int], theta: float
) -> np.ndarray:
    positions = np.indices((frames, height, width), dtype=np.float32).reshape(3, -1)
    axes = []
    for position, dim in zip(positions, rotary_dims, strict=True):
        frequency = np.float32(1) / np.float32(theta) ** (
            np.arange(0, dim, 2, dtype=np.float32) / dim
        )
        axes.append(position[:, None] * frequency[None, :])
    return np.concatenate(axes, axis=1)


def text_angles(sequence, image_start, height, width, head_dim, theta, sections):
    """Interleaved Qwen3-VL MRoPE with one merged image grid."""
    after_image = image_start + height * width
    positions = np.broadcast_to(np.arange(sequence, dtype=np.float32), (3, sequence)).copy()
    row, col = np.indices((height, width), dtype=np.float32).reshape(2, -1)
    positions[:, image_start:after_image] = image_start + np.stack((np.zeros_like(row), row, col))
    positions[:, after_image:] -= height * width - max(height, width)
    frequencies = np.float32(1) / np.float32(theta) ** (
        np.arange(0, head_dim, 2, dtype=np.float32) / head_dim
    )
    angles = positions.T[:, :, None] * frequencies[None, None, :]
    result = angles[:, 0, :].copy()
    result[:, 1 : sections[1] * 3 : 3] = angles[:, 1, 1 : sections[1] * 3 : 3]
    result[:, 2 : sections[2] * 3 : 3] = angles[:, 2, 2 : sections[2] * 3 : 3]
    return result

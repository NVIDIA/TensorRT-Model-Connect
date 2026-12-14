# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Positional and diffusion timestep phases for the Lumina 2 checkpoint."""

import numpy as np


def _axis(position, width):
    frequency = 10000.0 ** (-np.arange(0, width, 2, dtype=np.float64) / width)
    phase = np.asarray(position).reshape(-1, 1, 1) * frequency
    return np.cos(phase).astype(np.float32), np.sin(phase).astype(np.float32)


def caption_rope(length):
    axes = (_axis(np.arange(length), 32), _axis(np.zeros(length), 32), _axis(np.zeros(length), 32))
    return tuple(np.concatenate(parts, axis=-1)[None, ...] for parts in zip(*axes, strict=True))


def image_rope(rows, cols, caption_length):
    axes = (
        _axis(np.full(rows * cols, caption_length), 32),
        _axis(np.repeat(np.arange(rows), cols), 32),
        _axis(np.tile(np.arange(cols), rows), 32),
    )
    return tuple(np.concatenate(parts, axis=-1)[None, ...] for parts in zip(*axes, strict=True))


def gemma_rope(length):
    return tuple(part[None, ...] for part in _axis(np.arange(length), 256))


def timestep_basis():
    return (10000.0 ** (-np.arange(128, dtype=np.float32) / 128)).reshape(1, 1, 128)

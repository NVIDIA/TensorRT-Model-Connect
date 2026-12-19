# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Music Flamingo rotary time tables for the post-pool audio embeddings."""

import numpy as np

from .config import CHUNK_SECONDS, MAX_AUDIO_WINDOWS, MusicFlamingoConfig


def rotary_time_tables(config: MusicFlamingoConfig) -> tuple[np.ndarray, np.ndarray]:
    """Return FP32 cosine and sine for each (window, pooled frame, rotary channel)."""
    axis_width = config.audio_rotary_width // 2
    frames = config.audio_tokens_per_chunk
    offsets = np.arange(frames, dtype=np.float32) * np.float32(0.04)
    windows = np.arange(MAX_AUDIO_WINDOWS, dtype=np.float32)
    inverse = np.float32(config.audio_rope_theta) ** (
        -np.arange(0, axis_width, 2, dtype=np.float32) / axis_width
    )
    window_axis = windows / np.float32(1200)
    time_axis = np.arange(frames, dtype=np.float32) / np.float32(1200) * np.float32(2 * np.pi)
    timestamps = windows[:, None] * np.float32(CHUNK_SECONDS) + offsets[None, :]
    phase = timestamps * np.float32(-2 * np.pi)
    window_angles = (window_axis[:, None] * inverse)[..., None, :] * phase[..., None]
    time_angles = (time_axis[:, None] * inverse)[None, ...] * phase[..., None]
    angles = np.repeat(np.concatenate((window_angles, time_angles), axis=-1), 2, axis=-1)
    return np.cos(angles), np.sin(angles)

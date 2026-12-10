# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Adapted from Hugging Face Diffusers v0.39.0 (src/diffusers/models/embeddings.py),
# Copyright 2026 The HuggingFace Team, licensed under the Apache License, Version 2.0;
# see families/dit/NOTICE.

"""Sinusoidal 2D patch and timestep embeddings adapted from Hugging Face Diffusers."""

from __future__ import annotations

import math

import numpy as np


def _sincos_1d(embed_dim: int, positions: np.ndarray) -> np.ndarray:
    if embed_dim <= 0 or embed_dim % 2 != 0:
        raise ValueError(f"1D sincos embed_dim must be a positive even integer, got {embed_dim}")
    half = embed_dim // 2
    omega = np.arange(half, dtype=np.float64) / (embed_dim / 2.0)
    omega = 1.0 / (10000.0**omega)
    angles = np.outer(positions.astype(np.float64, copy=False).reshape(-1), omega)
    return np.concatenate([np.sin(angles), np.cos(angles)], axis=1)


def sincos_2d_pos_embed(
    embed_dim: int,
    grid_h: int,
    grid_w: int,
    base_size: int,
    interpolation_scale: float = 1.0,
) -> np.ndarray:
    """Return ``[1, grid_h * grid_w, embed_dim]`` float32 2D sincos embeddings.

    Matches ``diffusers.models.embeddings.get_2d_sincos_pos_embed`` with
    ``indexing="xy"`` (width coordinates in the first half, height coordinates
    in the second half, frequencies evaluated in float64 then cast to float32).
    """
    if embed_dim <= 0 or embed_dim % 4 != 0:
        raise ValueError(f"2D sincos embed_dim must be a positive multiple of 4, got {embed_dim}")
    if grid_h <= 0 or grid_w <= 0 or base_size <= 0:
        raise ValueError("grid_h, grid_w, and base_size must be positive")
    if not math.isfinite(interpolation_scale) or interpolation_scale <= 0.0:
        raise ValueError("interpolation_scale must be finite and positive")

    coords_h = (
        np.arange(grid_h, dtype=np.float32) / (grid_h / float(base_size)) / interpolation_scale
    )
    coords_w = (
        np.arange(grid_w, dtype=np.float32) / (grid_w / float(base_size)) / interpolation_scale
    )
    mesh_w, mesh_h = np.meshgrid(coords_w, coords_h, indexing="xy")
    emb_w = _sincos_1d(embed_dim // 2, mesh_w.reshape(-1))
    emb_h = _sincos_1d(embed_dim // 2, mesh_h.reshape(-1))
    emb = np.concatenate([emb_w, emb_h], axis=1).astype(np.float32)
    return np.ascontiguousarray(emb[None, :, :])


def timestep_frequencies(
    num_channels: int = 256,
    max_period: float = 10000.0,
) -> np.ndarray:
    """Return ``[1, num_channels // 2]`` float32 frequencies for ``Timesteps``.

    Matches ``CombinedTimestepLabelEmbeddings.time_proj`` in Diffusers:
    ``Timesteps(num_channels=256, flip_sin_to_cos=True, downscale_freq_shift=1)``.
    """
    if num_channels < 4 or num_channels % 2 != 0:
        raise ValueError("num_channels must be an even integer >= 4")
    if not math.isfinite(max_period) or max_period <= 1.0:
        raise ValueError("max_period must be finite and > 1")

    half = num_channels // 2
    exponent = -math.log(max_period) * np.arange(0, half, dtype=np.float32) / float(half - 1)
    freqs = np.exp(exponent).astype(np.float32, copy=False)
    return np.ascontiguousarray(freqs[None, :])


def timestep_embedding_table(
    num_train_timesteps: int,
    num_channels: int = 256,
    max_period: float = 10000.0,
) -> np.ndarray:
    """Return ``[num_train_timesteps, num_channels]`` float32 sinusoidal timestep features."""
    if num_train_timesteps <= 0:
        raise ValueError("num_train_timesteps must be positive")
    freqs = timestep_frequencies(num_channels=num_channels, max_period=max_period)
    steps = np.arange(num_train_timesteps, dtype=np.float32)[:, None]
    angles = steps * freqs
    # flip_sin_to_cos=True places cosine first and sine second.
    table = np.concatenate([np.cos(angles), np.sin(angles)], axis=-1).astype(np.float32, copy=False)
    return np.ascontiguousarray(table)

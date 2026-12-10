# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU parity tests for DiT 2D sincos positional and sinusoidal timestep embeddings."""

from __future__ import annotations

import math

import numpy as np
import pytest

from families.dit.embeddings import sincos_2d_pos_embed, timestep_embedding_table


def test_2d_sincos_pos_embed_places_width_half_before_height_half() -> None:
    emb = sincos_2d_pos_embed(embed_dim=8, grid_h=2, grid_w=3, base_size=2)
    assert emb.shape == (1, 6, 8)
    assert emb.dtype == np.float32

    # Row 0 has h=0 across w in [0, 1, 2]; the second half (height) must be [0, 0, 1, 1] at h=0.
    np.testing.assert_allclose(emb[0, 0, 4:], [0.0, 0.0, 1.0, 1.0], atol=1e-7)
    np.testing.assert_allclose(emb[0, 1, 4:], [0.0, 0.0, 1.0, 1.0], atol=1e-7)
    np.testing.assert_allclose(emb[0, 2, 4:], [0.0, 0.0, 1.0, 1.0], atol=1e-7)

    # Nonzero width column (w=1, h=0 -> index 1) carries (2 / 3) * omega in the first half.
    omega = np.array([1.0, 1.0 / (10000.0**0.5)], dtype=np.float64)
    expected_w1 = np.concatenate([np.sin((2.0 / 3.0) * omega), np.cos((2.0 / 3.0) * omega)]).astype(
        np.float32
    )
    np.testing.assert_allclose(emb[0, 1, :4], expected_w1, rtol=0, atol=1e-7)

    # Column 0 of row 1 has w=0, h=1: first half (width) is [0, 0, 1, 1], second half uses pos=1.
    np.testing.assert_allclose(emb[0, 3, :4], [0.0, 0.0, 1.0, 1.0], atol=1e-7)
    expected_h1 = np.concatenate([np.sin(omega), np.cos(omega)]).astype(np.float32)
    np.testing.assert_allclose(emb[0, 3, 4:], expected_h1, rtol=0, atol=1e-7)


def test_timestep_embedding_matches_downscale_shift_1_and_cos_before_sin() -> None:
    table = timestep_embedding_table(num_train_timesteps=1000, num_channels=256)
    assert table.shape == (1000, 256)
    assert table.dtype == np.float32

    # At t=0: cos(0)=1 in the first 128 channels, sin(0)=0 in the last 128 channels.
    np.testing.assert_array_equal(table[0, :128], np.ones(128, dtype=np.float32))
    np.testing.assert_array_equal(table[0, 128:], np.zeros(128, dtype=np.float32))

    # At t=960, last frequency uses exponent = -log(10000) * 127 / 127 = -log(10000) -> 1e-4.
    angle_last = np.float32(960.0) * np.exp(np.float32(-math.log(10000.0)))
    assert math.isclose(
        float(table[960, 127]), math.cos(float(angle_last)), rel_tol=1e-6, abs_tol=1e-6
    )
    assert math.isclose(
        float(table[960, 255]), math.sin(float(angle_last)), rel_tol=1e-6, abs_tol=1e-6
    )


def test_embedding_invalid_arguments_are_rejected() -> None:
    with pytest.raises(ValueError, match="multiple of 4"):
        sincos_2d_pos_embed(embed_dim=6, grid_h=2, grid_w=2, base_size=2)
    with pytest.raises(ValueError, match="positive"):
        sincos_2d_pos_embed(embed_dim=8, grid_h=0, grid_w=2, base_size=2)
    with pytest.raises(ValueError, match="even integer"):
        timestep_embedding_table(num_train_timesteps=10, num_channels=255)

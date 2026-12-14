# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from families.lumina2.geometry import caption_rope, image_rope, timestep_basis


def test_caption_positions_are_independent_of_image_size():
    cos, sin = caption_rope(5)
    assert cos.shape == sin.shape == (1, 5, 1, 48)
    np.testing.assert_allclose(cos[0, 3, 0, 0], np.cos(3), atol=1e-7)
    np.testing.assert_allclose(sin[0, 3, 0, 1], np.sin(3 * 10000 ** (-2 / 32)), atol=1e-7)
    np.testing.assert_array_equal(sin[..., 16:], 0)


def test_image_phases_use_caption_length_and_row_major_coordinates():
    cos, sin = image_rope(2, 3, 7)
    assert cos.shape == sin.shape == (1, 6, 1, 48)
    np.testing.assert_allclose(sin[0, :, 0, 0], np.sin(7), atol=1e-7)
    np.testing.assert_allclose(sin[0, :, 0, 16], np.sin([0, 0, 0, 1, 1, 1]), atol=1e-7)
    np.testing.assert_allclose(sin[0, :, 0, 32], np.sin([0, 1, 2, 0, 1, 2]), atol=1e-7)
    assert not np.array_equal(cos, image_rope(2, 3, 8)[0])


def test_timestep_embedding_uses_diffusers_frequency_order():
    basis = timestep_basis()
    assert basis.shape == (1, 1, 128)
    np.testing.assert_allclose(basis[0, 0, [0, 1, -1]], [1, 10000 ** (-1 / 128), 10000 ** (-127 / 128)])

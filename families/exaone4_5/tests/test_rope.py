# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from families.exaone4_5.config import RopeConfig
from families.exaone4_5.rope import text_rope_tables


def test_text_rope_scales_long_wavelengths_and_interpolates_the_transition():
    rope = RopeConfig(
        theta=10000.0, factor=16.0, high_freq_factor=4.0, low_freq_factor=1.0, original_context=8192
    )
    cos, sin = text_rope_tables(rope, head_dim=8, context=3)
    np.testing.assert_array_equal(cos[0], np.ones(4))
    np.testing.assert_array_equal(sin[0], np.zeros(4))
    inverse = np.array([1.0, 0.1, 0.01, 0.001])
    wave = 2 * np.pi / inverse[-1]
    interpolation = (8192 / wave - 1) / 3
    inverse[-1] *= interpolation + (1 - interpolation) / 16
    np.testing.assert_allclose(cos[2], np.cos(2 * inverse), rtol=1e-6)
    np.testing.assert_allclose(sin[2], np.sin(2 * inverse), rtol=1e-6)


def test_text_rope_scales_wavelengths_longer_than_the_original_context():
    rope = RopeConfig(
        theta=10000.0, factor=16.0, high_freq_factor=4.0, low_freq_factor=1.0, original_context=8192
    )
    _, sin = text_rope_tables(rope, head_dim=16, context=2)
    np.testing.assert_allclose(sin[1, -1], np.sin(10**-3.5 / 16), rtol=1e-6)

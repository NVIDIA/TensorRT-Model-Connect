# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from families.t5gemma.geometry import encoder_window, rotary_tables


def test_bidirectional_window_includes_both_sides_but_excludes_boundary():
    visible = encoder_window(7, 3)
    assert visible[3].tolist() == [False, True, True, True, True, True, False]
    np.testing.assert_array_equal(visible, visible.T)


def test_rotary_frequency_halves_match_reference_convention():
    cos, sin = rotary_tables(3, 4, 10000.0)
    expected = np.array([2.0, 0.02, 2.0, 0.02], dtype=np.float32)
    np.testing.assert_allclose(cos[2], np.cos(expected))
    np.testing.assert_allclose(sin[2], np.sin(expected))
    np.testing.assert_array_equal(cos[0], np.ones(4))
    np.testing.assert_array_equal(sin[0], np.zeros(4))

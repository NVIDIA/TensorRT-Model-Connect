# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math

import numpy as np

from families.allegro.transformer_builder import rotary_tables


def test_rotary_coordinates_follow_frame_row_column_order():
    cos, sin = rotary_tables(2, 2, 3)
    assert cos.shape == sin.shape == (1, 1, 12, 96)
    np.testing.assert_array_equal(cos[0, 0, 0], np.ones(96))
    np.testing.assert_allclose(sin[0, 0, 1, [0, 32, 64]], [0, 0, math.sin(0.5)])
    np.testing.assert_allclose(sin[0, 0, 3, [0, 32, 64]], [0, math.sin(0.5), 0])
    np.testing.assert_allclose(sin[0, 0, 6, [0, 32, 64]], [math.sin(1 / 2.2), 0, 0])
    np.testing.assert_array_equal(cos[..., :16], cos[..., 16:32])
    np.testing.assert_array_equal(sin[..., 64:80], sin[..., 80:96])

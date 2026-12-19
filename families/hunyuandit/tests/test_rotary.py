# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from families.hunyuandit.positions import image_rotary


def test_image_rotary_tracks_columns_then_rows_and_keeps_adjacent_pairs():
    cosine, sine = image_rotary()
    assert cosine.shape == sine.shape == (1, 1, 4096, 88)
    np.testing.assert_array_equal(cosine[0, 0, 0], 1)
    np.testing.assert_array_equal(sine[0, 0, 0], 0)
    np.testing.assert_allclose(sine[0, 0, 1, :2], np.sin(0.5), atol=1e-7)
    np.testing.assert_array_equal(sine[0, 0, 1, 44:], 0)
    np.testing.assert_array_equal(sine[0, 0, 64, :44], 0)
    np.testing.assert_allclose(sine[0, 0, 64, 44:46], np.sin(0.5), atol=1e-7)

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from families.donut.window import relative_position_index, shift_mask


def test_window_mask_handles_the_bottom_and_right_edges_independently():
    masks, indexes = shift_mask(60, 40, 10, 5)
    assert indexes.shape == (24,)
    windows = masks[indexes].reshape(6, 4, 100, 100)
    assert np.all(windows[0, 0] == 0)
    assert windows[0, -1, 0, 5] == -100
    assert windows[0, -1, 0, 50] == 0
    assert windows[-1, 0, 0, 50] == -100
    assert windows[-1, 0, 0, 5] == 0
    assert windows[-1, -1, 0, 55] == -100
    assert windows[-1, -1, 55, 99] == 0


def test_relative_position_index_is_directional_and_row_major():
    index = relative_position_index(10)
    assert index.shape == (100, 100)
    assert index[0, 99] == 0
    assert index[99, 0] == 360
    assert index[0, 10] == 161
    assert index[0, 1] == 179
    assert np.all(np.diag(index) == 180)

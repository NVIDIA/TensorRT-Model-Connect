# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from families.swin2sr.window import logit_scale, relative_position_index, shift_mask


def test_shift_mask_separates_wraparound_positions():
    mask = shift_mask(16, 24, 8, 4)
    assert mask.shape == (6, 64, 64)
    assert np.all(mask[0] == 0)
    assert mask[2, 0, 4] == -200
    assert mask[3, 0, 32] == -200
    assert mask[5, 0, 36] == -200
    assert mask[5, 0, 27] == 0
    assert np.all(np.diagonal(mask, axis1=1, axis2=2) == 0)


def test_relative_position_is_query_minus_key():
    index = relative_position_index(8)
    assert index[0, 0] == 112
    assert index[0, 8] == 97
    assert index[8, 0] == 127


def test_log_temperature_is_clamped_before_exponentiation():
    np.testing.assert_allclose(logit_scale(np.array([0.0, 1000.0])), [1.0, 100.0])

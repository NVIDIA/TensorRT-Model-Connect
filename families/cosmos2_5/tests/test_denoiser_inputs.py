# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math

import numpy as np

from families.cosmos2_5.denoiser_inputs import rotary_tables, timestep_frequencies
from families.cosmos2_5.denoiser_layout import LatentLayout


def test_video_rotary_tables_have_temporal_height_width_order_and_two_halves():
    cosine, sine = rotary_tables(LatentLayout(2, 4, 6))
    assert cosine.shape == sine.shape == (1, 1, 12, 128)
    assert cosine.dtype == sine.dtype == np.float32
    for axis, index, row in (("time", 0, 6), ("height", 22, 3), ("width", 43, 1)):
        np.testing.assert_allclose(cosine[0, 0, row, index], math.cos(1), err_msg=axis)
        np.testing.assert_allclose(sine[0, 0, row, index], math.sin(1), err_msg=axis)
    np.testing.assert_array_equal(cosine[..., :64], cosine[..., 64:])
    np.testing.assert_array_equal(sine[..., :64], sine[..., 64:])


def test_spatial_rope_keeps_small_ntk_frequencies_in_fp32():
    _, sine = rotary_tables(LatentLayout(1, 2, 4))
    theta = 10000 * 3 ** (42 / 40)
    expected = math.sin(theta ** (-40 / 42))
    np.testing.assert_allclose(sine[0, 0, 1, 63], expected, rtol=2e-6)


def test_timestep_fourier_frequencies_use_full_half_width_denominator():
    frequencies = timestep_frequencies()
    assert frequencies.shape == (1, 1024)
    assert frequencies.dtype == np.float32
    np.testing.assert_allclose(frequencies[0, [0, 512, -1]], [1.0, 0.01, 10000 ** (-1023 / 1024)])

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SkyReels V2 rotary frequencies follow frame-major patch order."""

import numpy as np

from families.skyreels_v2.position import rotary_tables
from families.skyreels_v2.profile import Profile


def test_rotary_axes_use_44_42_42_channels_in_frame_height_width_order():
    cosine, sine = rotary_tables(Profile(width=32, height=32, frames=5))
    np.testing.assert_equal(cosine.shape, (8, 64))
    np.testing.assert_equal(sine.shape, (8, 64))
    np.testing.assert_array_equal(cosine[0], np.ones(64, dtype=np.float32))
    np.testing.assert_array_equal(sine[0], np.zeros(64, dtype=np.float32))
    for patch, start, width in ((4, 0, 22), (2, 22, 21), (1, 43, 21)):
        expected = np.zeros(64, dtype=np.float32)
        expected[start : start + width] = np.sin(10000.0 ** (-np.arange(width) / width))
        np.testing.assert_allclose(sine[patch], expected, rtol=1e-6, atol=0.0)


def test_umt5_relative_buckets_distinguish_future_and_past():
    from families.skyreels_v2.position import umt5_buckets

    buckets = umt5_buckets()
    np.testing.assert_array_equal(buckets[0, :9], [0, 17, 18, 19, 20, 21, 22, 23, 24])
    np.testing.assert_array_equal(buckets[:9, 0], [0, 1, 2, 3, 4, 5, 6, 7, 8])
    assert buckets[0, 128] == 31
    assert buckets[128, 0] == 15

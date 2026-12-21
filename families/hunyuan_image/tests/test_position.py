# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from families.hunyuan_image.position import image_rotary_angles, relative_buckets


def test_image_rotary_uses_pixel_order_and_independent_axes():
    angles = image_rotary_angles(2, 3, (4, 4), 256.0)
    np.testing.assert_allclose(
        angles,
        [
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0625],
            [0.0, 0.0, 2.0, 0.125],
            [1.0, 0.0625, 0.0, 0.0],
            [1.0, 0.0625, 1.0, 0.0625],
            [1.0, 0.0625, 2.0, 0.125],
        ],
    )


def test_t5_relative_buckets_are_directional_and_saturate():
    buckets = relative_buckets(140, 32, 128)
    assert buckets[0, 0] == 0
    assert buckets[0, 7] == 23
    assert buckets[7, 0] == 7
    assert buckets[0, 8] == 24
    assert buckets[32, 0] == 12
    assert buckets[0, 32] == 28
    assert buckets[139, 0] == 15
    assert buckets[0, 139] == 31

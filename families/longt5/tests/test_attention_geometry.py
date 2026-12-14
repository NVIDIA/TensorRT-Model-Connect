# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from families.longt5.attention_geometry import decoder_bucket_rows, local_windows, relative_buckets


def test_local_windows_cross_block_edges_without_wrapping():
    indices, relative = local_windows(3, 4)
    np.testing.assert_array_equal(indices[:, ::4], [[-4, 0, 4], [0, 4, 8], [4, 8, 12]])
    np.testing.assert_array_equal(relative[0], range(-4, 8))
    np.testing.assert_array_equal(relative[3], range(-7, 5))
    np.testing.assert_array_equal(indices[1][np.abs(relative[0]) < 4], range(1, 8))


def test_relative_buckets_distinguish_direction_and_saturate():
    distances = np.array([-1024, -16, -8, -1, 0, 1, 8, 16, 1024])
    np.testing.assert_array_equal(
        relative_buckets(distances, 32, 128, bidirectional=True),
        [15, 10, 8, 1, 0, 17, 24, 26, 31],
    )
    np.testing.assert_array_equal(
        relative_buckets(distances, 32, 128, bidirectional=False),
        [31, 16, 8, 1, 0, 0, 0, 0, 0],
    )


def test_largest_source_and_decoder_positions_cover_the_declared_geometry():
    slots, block = 4096, 128
    indices, relative = local_windows(slots // block, block)
    assert indices.shape == (32, 384)
    np.testing.assert_array_equal(indices[-1, ::block], [3840, 3968, 4096])
    last_visible = indices[-1][(np.abs(relative[-1]) < block) & (indices[-1] < slots)]
    np.testing.assert_array_equal(last_visible, np.arange(3968, 4096))

    bias = decoder_bucket_rows(1024, 32, 128)
    assert bias.shape == (1024, 1025)
    np.testing.assert_array_equal(bias[-1, [0, 895, 1007, 1022, 1023, 1024]], [31, 31, 16, 1, 0, 0])

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math

import numpy as np
import pytest

from families.longcat_image.rotary import rotary_tables


def test_triplet_ids_distinguish_generated_and_source_pixels():
    # Two text rows followed by the generated grid and the source grid.
    # Axes are interleaved real/imaginary pairs within each of [16, 56, 56].
    cosine, sine = rotary_tables(2, 2, 3)
    assert cosine.shape == sine.shape == (1, 1, 14, 128)
    assert cosine.dtype == sine.dtype == np.float32
    assert cosine[0, 0, 0] == pytest.approx(np.ones(128))
    assert sine[0, 0, 0] == pytest.approx(np.zeros(128))
    for row, ids in ((1, (0, 1, 1)), (2, (1, 2, 2)), (7, (1, 3, 4)), (8, (2, 2, 2)), (13, (2, 3, 4))):
        for axis, offset, width in zip(ids, (0, 16, 72), (16, 56, 56), strict=True):
            angle = axis * 10_000 ** (-2 / width)
            assert cosine[0, 0, row, offset:offset + 4] == pytest.approx(
                [math.cos(axis)] * 2 + [math.cos(angle)] * 2
            )
            assert sine[0, 0, row, offset:offset + 4] == pytest.approx(
                [math.sin(axis)] * 2 + [math.sin(angle)] * 2
            )

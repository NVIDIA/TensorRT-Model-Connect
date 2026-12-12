# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import torch
from families.cosmos2_video.graphs import SpatialRepeat


def test_integer_spatial_upsampling_preserves_nearest_exact():
    values = torch.randn(2, 3, 7, 9)
    expected = torch.nn.functional.interpolate(values, scale_factor=(2, 2), mode="nearest-exact")
    assert torch.equal(SpatialRepeat()(values), expected)

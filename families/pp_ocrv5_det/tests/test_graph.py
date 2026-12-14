# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

torch = pytest.importorskip("torch")


@pytest.mark.parametrize("scale", [1, 2, 4, 8])
def test_integer_expansion_matches_asymmetric_nearest_neighbor_sampling(scale):
    from families.pp_ocrv5_det.graph import nearest_expand

    values = torch.arange(2 * 3 * 5 * 7, dtype=torch.float32).reshape(2, 3, 5, 7)
    expected = torch.nn.functional.interpolate(values, scale_factor=scale, mode="nearest")
    torch.testing.assert_close(nearest_expand(values, scale), expected, atol=0, rtol=0)

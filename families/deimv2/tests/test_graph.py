# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

torch = pytest.importorskip("torch")


def test_bilinear_gathers_match_zero_padded_half_pixel_grid_sampling():
    from families.deimv2.graph import bilinear_sample

    generator = torch.Generator().manual_seed(17)
    values = torch.randn(2, 3, 5, 7, generator=generator)
    grid = torch.rand(2, 4, 6, 2, generator=generator) * 4 - 2
    grid[0, 0] = torch.tensor([[-1, -1], [1, 1], [0, 0], [-1.1, 0], [1.1, 0], [0, -1.1]])
    expected = torch.nn.functional.grid_sample(values, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    torch.testing.assert_close(bilinear_sample(values, grid), expected, atol=2e-6, rtol=0)


def test_deformable_attention_matches_the_independent_reference_kernel():
    from families.deimv2.graph import deformable_attention
    module = pytest.importorskip("transformers.models.deimv2.modeling_deimv2")

    generator = torch.Generator().manual_seed(31)
    value = torch.randn(2, 51, 2, 4, generator=generator)
    locations = torch.rand(2, 5, 2, 12, 2, generator=generator) * 2 - 0.5
    weights = torch.randn(2, 5, 2, 12, generator=generator).softmax(-1)
    arguments = value, [(5, 7), (3, 4), (2, 2)], locations, weights, [3, 6, 3]
    expected = module.multi_scale_deformable_attention_v2(*arguments)
    torch.testing.assert_close(deformable_attention(*arguments), expected, atol=2e-6, rtol=0)

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the export representation against the native PyTorch operation."""

import pytest


@pytest.mark.parametrize("shape", [(1, 256, 2048), (1, 1280, 24, 128)])
def test_explicit_rms_matches_pytorch(shape):
    import torch
    from families.ovis_image.graph import RootMeanSquareNorm

    torch.manual_seed(35)
    original = torch.nn.RMSNorm(shape[-1], eps=1e-6).eval()
    with torch.no_grad():
        original.weight.uniform_(0.5, 1.5)
        inputs = torch.randn(shape)
        torch.testing.assert_close(
            RootMeanSquareNorm(original)(inputs), original(inputs), atol=2e-6, rtol=1e-5
        )

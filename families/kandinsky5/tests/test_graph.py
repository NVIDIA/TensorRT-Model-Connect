# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the affine and non-affine RMS export against PyTorch."""

import pytest


@pytest.mark.parametrize("affine", [False, True])
@pytest.mark.parametrize("epsilon", [None, 1e-6])
def test_explicit_rms_matches_pytorch(affine, epsilon):
    import torch
    from families.kandinsky5.graph import RootMeanSquareNorm

    torch.manual_seed(42)
    original = torch.nn.RMSNorm(128, eps=epsilon, elementwise_affine=affine)
    with torch.inference_mode():
        if affine:
            original.weight.uniform_(0.5, 1.5)
        values = torch.randn(1, 1024, 20, 128)
        torch.testing.assert_close(
            RootMeanSquareNorm(original)(values), original(values), atol=2e-6, rtol=1e-5
        )

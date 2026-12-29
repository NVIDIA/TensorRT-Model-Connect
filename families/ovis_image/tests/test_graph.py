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


def test_bf16_rms_takes_the_statistic_in_fp32():
    import torch
    from families.ovis_image.graph import RootMeanSquareNorm

    torch.manual_seed(36)
    original = torch.nn.RMSNorm(128, eps=1e-6).eval()
    with torch.no_grad():
        original.weight.uniform_(0.5, 1.5)
        inputs = torch.randn(1, 64, 128) * 300
        expected = original(inputs)
        original = original.to(torch.bfloat16)
        actual = RootMeanSquareNorm(original)(inputs.to(torch.bfloat16))
    assert actual.dtype == torch.bfloat16
    torch.testing.assert_close(actual.float(), expected, atol=0.02, rtol=0.01)


def test_precision_keeps_float32_inputs_and_outputs():
    import torch
    from families.ovis_image.graph import Precision

    class Probe(torch.nn.Module):
        def forward(self, values, ids):
            assert values.dtype == torch.bfloat16 and ids.dtype == torch.int32
            return values * 2

    outputs = Precision(Probe(), torch.bfloat16)(
        torch.ones(2, dtype=torch.float32), torch.ones(2, dtype=torch.int32)
    )
    assert outputs.dtype == torch.float32
    assert outputs.tolist() == [2.0, 2.0]

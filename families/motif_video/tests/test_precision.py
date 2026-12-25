# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from families.motif_video import graph


class _Probe(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(4))
        self.seen = None

    def forward(self, hidden, timestep, ids):
        self.seen = (hidden.dtype, timestep.dtype, ids.dtype)
        return hidden * self.weight + timestep


def test_precision_casts_inputs_and_returns_fp32():
    probe = _Probe()
    wrapped = graph.Precision(probe, torch.bfloat16, exact=(1,))
    out = wrapped(torch.ones(2, 4), torch.full((2, 1), 0.5), torch.arange(2))
    assert probe.weight.dtype == torch.bfloat16
    assert probe.seen == (torch.bfloat16, torch.float32, torch.int64)
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, torch.full((2, 4), 1.5))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_rms_norm_takes_fp32_statistics(dtype):
    norm = torch.nn.RMSNorm(8, eps=1e-6).to(dtype)
    lowered = graph.RootMeanSquareNorm(norm)
    hidden = (torch.randn(3, 8, generator=torch.Generator().manual_seed(0)) * 300).to(dtype)
    expected = hidden.float() * torch.rsqrt(hidden.float().square().mean(-1, keepdim=True) + 1e-6)
    out = lowered(hidden)
    assert out.dtype == dtype
    torch.testing.assert_close(out.float(), expected.to(dtype).float() * norm.weight.float())

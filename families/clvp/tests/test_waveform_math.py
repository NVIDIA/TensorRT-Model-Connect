# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math

import pytest
import torch

from families.clvp.diffusion import FP32GroupNorm, RelativePositionBias
from families.clvp.model import _schedule
from families.clvp.vocoder import fold_weight, local_convolution


@pytest.mark.parametrize("hop", [2, 8])
def test_frame_kernel_crosses_frame_boundaries(hop):
    generator = torch.Generator().manual_seed(0)
    x = torch.randn((2, 3, 4 * hop), generator=generator)
    kernel = torch.randn((2, 3, 6, 3, 4), generator=generator)
    bias = torch.randn((2, 6, 4), generator=generator)
    expected = []
    padded = torch.nn.functional.pad(x, (1, 1))
    for sample in range(x.shape[-1]):
        frame = sample // hop
        expected.append(
            torch.einsum("bik,biok->bo", padded[:, :, sample : sample + 3], kernel[..., frame])
            + bias[..., frame]
        )
    torch.testing.assert_close(
        local_convolution(x, kernel, bias, hop), torch.stack(expected, dim=-1)
    )


def test_bidirectional_relative_buckets_include_exact_and_saturated_distances():
    relative = RelativePositionBias(heads=1, scale=1)
    with torch.no_grad():
        relative.relative_attention_bias.weight.copy_(torch.arange(32).unsqueeze(1))
    offsets = relative(100)[0]
    for query in (0, 50, 99):
        for key in (0, 1, 7, 8, 10, 50, 99):
            distance = key - query
            magnitude = abs(distance)
            bucket = (
                magnitude
                if magnitude < 8
                else min(15, 8 + int(8 * math.log(magnitude / 8) / math.log(8)))
            )
            assert offsets[query, key].item() == bucket + (16 if distance > 0 else 0)


def test_ddim_schedule_matches_linear_training_schedule():
    import numpy as np

    schedule = _schedule()
    assert len(schedule) == 32
    assert schedule[0][0] == 3999 and schedule[-1][0] == 0
    training = np.linspace(0.000025, 0.005, 4000)
    for index, (step, alpha, previous) in enumerate(schedule):
        assert alpha == pytest.approx(math.prod(1 - float(beta) for beta in training[: step + 1]))
        assert previous == (schedule[index + 1][1] if index < 31 else 1.0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_weight_norm_scales_before_reducing_large_values(dtype):
    limit = torch.finfo(dtype).max
    weights = torch.tensor([[[limit, -limit, limit]]], dtype=dtype)
    gain = torch.tensor([[[2.0]]])
    expected = torch.tensor([[[1.0, -1.0, 1.0]]]) * (2 / math.sqrt(3))
    torch.testing.assert_close(fold_weight(gain, weights), expected)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_diffusion_group_norm_uses_fp32_reductions(dtype):
    module = FP32GroupNorm(2, 4)
    values = torch.tensor(
        [[[2048, -2048, 1024], [1, 0, -1], [-4096, 4096, 1], [1024, 1, 0]]], dtype=dtype
    )
    expected = torch.nn.functional.group_norm(
        values.float(), module.num_groups, module.weight, module.bias, module.eps
    ).to(dtype)
    actual = module(values)
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected)

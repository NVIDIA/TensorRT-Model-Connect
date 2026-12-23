# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import torch
from families.cosmos2_video.graphs import SpatialRepeat


def test_integer_spatial_upsampling_preserves_nearest_exact():
    values = torch.randn(2, 3, 7, 9)
    expected = torch.nn.functional.interpolate(values, scale_factor=(2, 2), mode="nearest-exact")
    assert torch.equal(SpatialRepeat()(values), expected)


def test_precision_keeps_float32_engine_inputs_and_outputs():
    from families.cosmos2_video.graphs import Precision

    seen = []

    class Probe(torch.nn.Module):
        def forward(self, values, ids):
            seen.extend((values.dtype, ids.dtype))
            return values * 2, values.sum(dim=-1)

    values = torch.tensor([[1.0, 2.0]])
    ids = torch.tensor([[3, 4]], dtype=torch.int32)
    doubled, total = Precision(Probe(), torch.bfloat16)(values, ids)
    assert seen == [torch.bfloat16, torch.int32]
    assert doubled.dtype == total.dtype == torch.float32
    assert doubled.tolist() == [[2.0, 4.0]] and total.tolist() == [3.0]


def test_build_accepts_bf16_and_fp32_only():
    from types import SimpleNamespace

    import pytest
    from families.cosmos2_video import model

    request = SimpleNamespace(
        dynamic_kv_cache=False,
        backend="trt",
        task="initial_image_text_to_video",
        precision="fp16",
    )
    with pytest.raises(NotImplementedError, match="bf16 \\(default\\) or fp32"):
        model.build(request, writer=None)

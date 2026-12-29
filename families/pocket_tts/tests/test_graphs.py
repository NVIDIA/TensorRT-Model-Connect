# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest


torch = pytest.importorskip("torch")


def test_variance_normalization_uses_fp32_centered_unbiased_reduction():
    from families.pocket_tts.graphs import timestep_normalize

    values = torch.tensor([[1024.0, 1025.0, 1026.0, 1027.0]], dtype=torch.float16)
    gains = torch.tensor([0.25, 0.5, 1.0, 2.0])
    expected = values.double() * gains.double() / (5.0 / 3.0 + 1e-5) ** 0.5
    result = timestep_normalize(values, gains)
    assert result.dtype == torch.float32
    assert torch.isfinite(result).all()
    torch.testing.assert_close(result.double(), expected, rtol=1e-6, atol=0)


def test_mimi_context_excludes_key_at_distance_250():
    from families.pocket_tts.graphs import causal_mask

    mask = causal_mask(torch.arange(251), 250)
    assert mask[0, 0, 250, 1] == 0
    assert mask[0, 0, 250, 0] == -1e9
    assert mask[0, 0, 0, 1] == -1e9


def test_mimi_feedforward_preserves_tanh_gelu_and_layer_scale():
    from torch.nn import functional as F
    from families.pocket_tts.graphs import _Graph

    x = torch.tensor([[[1.0, 2.0, -1.0, -2.0]]])
    prefix = "decoder.layers.0"
    weights = {
        f"{prefix}.norm1.weight": torch.ones(4),
        f"{prefix}.norm1.bias": torch.zeros(4),
        f"{prefix}.norm2.weight": torch.ones(4),
        f"{prefix}.norm2.bias": torch.zeros(4),
        f"{prefix}.self_attn.in_proj.weight": torch.cat((torch.zeros(8, 4), torch.eye(4))),
        f"{prefix}.self_attn.out_proj.weight": torch.eye(4),
        f"{prefix}.gating.linear1.weight": 2 * torch.eye(4),
        f"{prefix}.gating.linear2.weight": torch.eye(4),
        f"{prefix}.layer_scale_1.scale": torch.full((4,), 0.01),
        f"{prefix}.layer_scale_2.scale": torch.full((4,), 0.01),
    }
    attention = F.layer_norm(x, (4,))
    residual = x + 0.01 * attention
    projected = 2 * F.layer_norm(residual, (4,))
    activated = F.gelu(projected, approximate="tanh")
    expected = residual + 0.01 * activated
    actual = _Graph(weights).transformer(x, "decoder", 4, 1, 1, context=250, mimi=True)
    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-7)

    unscaled_attention = x + attention
    unscaled_projection = 2 * F.layer_norm(unscaled_attention, (4,))
    without_attention_scale = unscaled_attention + 0.01 * F.gelu(
        unscaled_projection, approximate="tanh"
    )
    assert (actual - without_attention_scale).abs().max().item() > 0.01
    assert (actual - (residual + activated)).abs().max().item() > 0.01
    assert (actual - (residual + 0.01 * F.gelu(projected))).abs().max().item() > 1e-6


def test_fp16_work_type_keeps_float32_interface_and_tracks_fp32():
    from families.pocket_tts.graphs import Codec, _Graph

    generator = torch.Generator().manual_seed(0)
    prefix = "decoder.layers.0"
    weights = {
        f"{prefix}.norm1.weight": torch.ones(8),
        f"{prefix}.norm1.bias": torch.zeros(8),
        f"{prefix}.norm2.weight": torch.ones(8),
        f"{prefix}.norm2.bias": torch.zeros(8),
        f"{prefix}.self_attn.in_proj.weight": torch.randn(24, 8, generator=generator) * 0.3,
        f"{prefix}.self_attn.out_proj.weight": torch.randn(8, 8, generator=generator) * 0.3,
        f"{prefix}.linear1.weight": torch.randn(32, 8, generator=generator) * 0.3,
        f"{prefix}.linear2.weight": torch.randn(8, 32, generator=generator) * 0.3,
    }
    x = torch.randn(1, 5, 8, generator=generator)
    half = _Graph(weights, torch.float16)
    assert half.work_dtype == torch.float16
    assert all(buffer.dtype == torch.float16 for buffer in half.buffers())
    expected = _Graph(weights).transformer(x, "decoder", 8, 1, 2)
    actual = half.transformer(x.half(), "decoder", 8, 1, 2)
    assert actual.dtype == torch.float16
    torch.testing.assert_close(actual.float(), expected, rtol=0, atol=2e-2)

    codec = Codec({"flow_lm.emb_std": torch.ones(32)}, torch.float16)
    assert codec.weight("flow_lm.emb_std").dtype == torch.float16

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Static normalization axes preserve the official adaptive block exactly."""
import pytest


def test_global_adaptive_block_matches_official_math():
    torch = pytest.importorskip("torch")
    pytest.importorskip("diffusers")
    from diffusers.models.transformers.transformer_longcat_audio_dit import AudioDiTBlock
    from families.longcat_audio_dit.graph import AudioBlockGraph
    torch.manual_seed(17)
    block = AudioDiTBlock(dim=1536, cond_dim=1536, heads=24, dim_head=64,
        qk_norm=True, cross_attn=True, cross_attn_norm=True, adaln_type="global").eval()
    data = dict(hidden_states=torch.randn(1, 3, 1536), timestep_embed=torch.randn(1, 1536),
        cond=torch.randn(1, 5, 1536), mask=torch.ones((1, 3), dtype=torch.bool),
        cond_mask=torch.ones((1, 5), dtype=torch.bool), rope=None, cond_rope=None,
        adaln_global_out=torch.randn(1, 6 * 1536))
    with torch.inference_mode():
        expected = block(**data)
        actual = AudioBlockGraph(block)(**data)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=0)


def test_fp16_block_keeps_a_float32_stream_beyond_the_fp16_range():
    torch = pytest.importorskip("torch")
    pytest.importorskip("diffusers")
    if not torch.cuda.is_available():
        pytest.skip("fp16 attention runs on the GPU")
    import copy
    from diffusers.models.transformers.transformer_longcat_audio_dit import AudioDiTBlock
    from families.longcat_audio_dit.graph import AudioBlockGraph, CastLinear
    torch.manual_seed(17)
    block = AudioDiTBlock(dim=1536, cond_dim=1536, heads=24, dim_head=64,
        qk_norm=True, cross_attn=True, cross_attn_norm=False, adaln_type="global").eval().cuda()
    query = copy.deepcopy(block.cross_attn.to_q)
    half = copy.deepcopy(block).half()
    half.cross_attn.to_q = CastLinear(query, torch.float16)
    # The published stream reaches about 4e4; these values pass the fp16 limit (65504).
    hidden = torch.randn(1, 3, 1536, device="cuda") * 2e4
    data = dict(timestep_embed=torch.randn(1, 1536, device="cuda"),
        cond=torch.randn(1, 5, 1536, device="cuda"), mask=torch.ones((1, 3), dtype=torch.bool, device="cuda"),
        cond_mask=torch.ones((1, 5), dtype=torch.bool, device="cuda"), rope=None, cond_rope=None,
        adaln_global_out=torch.randn(1, 6 * 1536, device="cuda"))
    assert hidden.abs().max() > 65504
    with torch.inference_mode():
        expected = AudioBlockGraph(block)(hidden_states=hidden, **data)
        actual = AudioBlockGraph(half)(hidden_states=hidden, **{key: value.half()
            if torch.is_tensor(value) and value.is_floating_point() else value for key, value in data.items()})
    assert actual.dtype == torch.float32 and torch.isfinite(actual).all()
    change = (actual - hidden).double().norm() / (expected - hidden).double().norm()
    assert abs(change - 1) < 0.01
    torch.testing.assert_close(actual - hidden, expected - hidden,
        atol=2e-2 * float((expected - hidden).abs().max()), rtol=0)

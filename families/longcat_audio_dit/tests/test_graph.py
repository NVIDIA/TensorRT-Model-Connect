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

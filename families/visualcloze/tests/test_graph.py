# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy
import pytest


def test_two_row_rotary_and_guidance_match_the_original_transformer():
    import torch
    from diffusers import FluxTransformer2DModel
    from families.visualcloze.graph import DenoisingGraph

    torch.manual_seed(633)
    original = FluxTransformer2DModel(
        in_channels=384,
        out_channels=64,
        num_layers=1,
        num_single_layers=1,
        attention_head_dim=16,
        num_attention_heads=2,
        joint_attention_dim=24,
        pooled_projection_dim=12,
        guidance_embeds=True,
        axes_dims_rope=(4, 6, 6),
    ).eval()
    graph = DenoisingGraph(copy.deepcopy(original), resolution=32, text_tokens=7)
    sample, text, pooled = torch.randn(1, 16, 384), torch.randn(1, 7, 24), torch.randn(1, 12)
    time, guidance = torch.tensor([2 / 3]), torch.tensor([30.0])
    with torch.inference_mode():
        expected = original(
            sample,
            text,
            pooled,
            time,
            graph.image_ids,
            graph.text_ids,
            guidance=guidance,
            return_dict=False,
        )[0]
        actual = graph(sample, text, pooled, time, guidance)
    torch.testing.assert_close(actual, expected, atol=3e-6, rtol=2e-5)
    assert graph.image_ids[:, 0].tolist() == [1.0] * 8 + [2.0] * 8


def test_encoder_exports_the_published_sampled_posterior_parameters():
    import torch
    from diffusers import AutoencoderKL
    from families.visualcloze.graph import EncodeGraph, DecodeGraph

    torch.manual_seed(634)
    vae = AutoencoderKL(
        in_channels=3,
        out_channels=3,
        down_block_types=("DownEncoderBlock2D",) * 2,
        up_block_types=("UpDecoderBlock2D",) * 2,
        block_out_channels=(8, 16),
        layers_per_block=1,
        latent_channels=16,
        norm_num_groups=4,
        scaling_factor=0.3611,
        shift_factor=0.1159,
    ).eval()
    image = torch.randn(1, 3, 32, 64)
    with torch.inference_mode():
        posterior = vae.encode(image).latent_dist
        torch.testing.assert_close(
            EncodeGraph(vae)(image), torch.cat((posterior.mean, posterior.std), 1)
        )
        z = torch.randn_like(posterior.mean)
        expected = vae.decode(z / 0.3611 + 0.1159).sample
        expected = (expected / 2 + 0.5).clamp(0, 1).permute(0, 2, 3, 1)
        torch.testing.assert_close(DecodeGraph(vae)(z), expected)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_frequency_constants_retain_the_reference_values(device):
    import torch
    from diffusers.models.embeddings import Timesteps
    from families.visualcloze.graph import FixedTimesteps

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA requires a GPU")
    original = Timesteps(256, flip_sin_to_cos=True, downscale_freq_shift=0)
    times = torch.tensor([1000.0, 2 / 3 * 1000, 30000.0, 7000.0], device=device)
    fixed = FixedTimesteps(original, torch.device(device)).cpu()
    torch.testing.assert_close(fixed(times.cpu()), original(times).cpu(), atol=1.3e-7, rtol=1e-6)


def test_precision_edge_keeps_fp32_inputs_and_outputs():
    import torch
    from families.visualcloze.graph import Precision

    class Probe(torch.nn.Module):
        def forward(self, hidden, ids):
            assert hidden.dtype == torch.bfloat16 and ids.dtype == torch.int32
            return hidden * 2

    hidden = torch.tensor([[1.0, -3.0]])
    result = Precision(Probe(), torch.bfloat16)(hidden, torch.ones(1, dtype=torch.int32))
    assert result.dtype == torch.float32
    torch.testing.assert_close(result, hidden * 2)


def test_bf16_rms_norm_reduces_in_fp32():
    import torch
    from families.visualcloze.graph import RootMeanSquareNorm

    norm = torch.nn.RMSNorm(4, eps=1e-6).to(torch.bfloat16)
    hidden = torch.tensor([[300.0, -200.0, 100.0, 50.0]], dtype=torch.bfloat16)
    actual = RootMeanSquareNorm(norm)(hidden)
    exact = hidden.float() * torch.rsqrt(hidden.float().square().mean(-1, keepdim=True) + 1e-6)
    assert actual.dtype == torch.bfloat16
    torch.testing.assert_close(actual.float(), exact.to(torch.bfloat16).float())

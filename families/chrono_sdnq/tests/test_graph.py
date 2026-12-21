# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy


def test_complete_conditioned_transformer_matches_upstream():
    import torch
    from diffusers import ChronoEditTransformer3DModel
    from families.chrono_sdnq.graph import DenoisingGraph

    torch.manual_seed(635)
    model = ChronoEditTransformer3DModel(
        in_channels=36,
        out_channels=16,
        num_layers=2,
        num_attention_heads=2,
        attention_head_dim=12,
        text_dim=24,
        image_dim=12,
        added_kv_proj_dim=24,
        freq_dim=16,
        ffn_dim=64,
    ).eval()
    graph = DenoisingGraph(copy.deepcopy(model), latent_side=4)
    sample, condition = torch.randn(1, 16, 2, 4, 4), torch.randn(1, 20, 2, 4, 4)
    text, image, time = torch.randn(1, 9, 24), torch.randn(1, 257, 12), torch.tensor([831.0])
    with torch.inference_mode():
        expected = model(torch.cat((sample, condition), 1), time, text, image, return_dict=False)[0]
        actual = graph(sample, condition, text, image, time)
    torch.testing.assert_close(actual, expected, atol=3e-6, rtol=2e-5)


def test_causal_condition_encoding_and_last_frame_decoding_match_upstream():
    import torch
    from diffusers import AutoencoderKLWan
    from families.chrono_sdnq.graph import EncodeGraph, DecodeGraph

    torch.manual_seed(636)
    model = AutoencoderKLWan(
        base_dim=8,
        z_dim=16,
        dim_mult=[1, 2, 2, 2],
        num_res_blocks=1,
        temperal_downsample=[False, True, True],
        latents_mean=[0.1] * 16,
        latents_std=[0.8] * 16,
    ).eval()
    image = torch.randn(1, 3, 32, 32)
    encoder = EncodeGraph(copy.deepcopy(model))
    decoder = DecodeGraph(copy.deepcopy(model))
    with torch.inference_mode():
        video = torch.cat((image[:, :, None], torch.zeros(1, 3, 4, 32, 32)), 2)
        expected = (model.encode(video).latent_dist.mode() - 0.1) * 1.25
        torch.testing.assert_close(encoder(image), expected, atol=3e-6, rtol=2e-5)
        traced = torch.jit.trace(encoder, (image,), check_trace=False)
        different = image * 0.3
        expected = (
            model.encode(
                torch.cat((different[:, :, None], torch.zeros(1, 3, 4, 32, 32)), 2)
            ).latent_dist.mode()
            - 0.1
        ) * 1.25
        torch.testing.assert_close(traced(different), expected, atol=3e-6, rtol=2e-5)
        latent = torch.randn(1, 16, 2, 4, 4)
        original = model.decode(latent / 1.25 + 0.1).sample[:, :, -1]
        original = (original / 2 + 0.5).clamp(0, 1).permute(0, 2, 3, 1)
        torch.testing.assert_close(decoder(latent), original, atol=3e-6, rtol=2e-5)

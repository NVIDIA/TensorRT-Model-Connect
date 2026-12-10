# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest


def test_wan_spatial_attention_matches_fp32_reference():
    torch = pytest.importorskip("torch")
    wan = pytest.importorskip("diffusers.models.autoencoders.autoencoder_kl_wan")
    from families.helios.graphs import SpatialAttention

    torch.manual_seed(91)
    source = wan.WanAttentionBlock(32).eval()
    video = torch.randn(1, 32, 2, 3, 5) * 30.0
    with torch.inference_mode():
        actual = SpatialAttention(source)(video)
        expected = source(video)
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


@pytest.mark.trt
def test_wan_encoder_and_decoder_compile_fp32_spatial_attention(tmp_path):
    import torch
    from diffusers import AutoencoderKLWan

    from tensorrt_model_connect.bundle_writer import BundleWriter

    from families.helios.graphs import VideoDecoderGraph, VideoEncoderGraph
    from families.helios.model import _compile

    vae = AutoencoderKLWan(base_dim=8, dim_mult=[1, 2, 4, 4])
    path = tmp_path / "vae.bundle"
    writer = BundleWriter(path)
    writer.set_header(family="helios", task="video_text_to_future_video", backend="trt")
    _compile(
        VideoEncoderGraph(vae),
        (torch.zeros(1, 3, 5, 32, 32),),
        ["pixels"],
        ["mean", "std"],
        "video_encoder.plan",
        tmp_path,
        False,
        writer,
    )
    _compile(
        VideoDecoderGraph(vae),
        (torch.zeros(1, 16, 2, 4, 4),),
        ["latents"],
        ["video"],
        "video_decoder.plan",
        tmp_path,
        False,
        writer,
    )
    writer.finish()
    assert path.is_file()

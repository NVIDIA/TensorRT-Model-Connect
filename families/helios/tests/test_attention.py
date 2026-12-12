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

    torch.manual_seed(37)
    vae = AutoencoderKLWan(base_dim=8, dim_mult=[1, 2, 4, 4]).eval()
    pixels = torch.randn(1, 3, 5, 32, 32)
    latents = torch.randn(1, 16, 2, 4, 4)
    with torch.inference_mode():
        posterior = vae.encode(pixels, return_dict=False)[0]
        expected = {
            "mean": posterior.mean,
            "std": posterior.std,
            "video": vae.decode(latents, return_dict=False)[0],
        }

    plans = {}

    class CapturingWriter(BundleWriter):
        def add_bytes(self, name, data):
            plans[name] = bytes(data)
            super().add_bytes(name, data)

    path = tmp_path / "vae.bundle"
    writer = CapturingWriter(path)
    writer.set_header(family="helios", task="video_text_to_future_video", backend="trt")
    _compile(
        VideoEncoderGraph(vae),
        (pixels,),
        ["pixels"],
        ["mean", "std"],
        "video_encoder.plan",
        tmp_path,
        False,
        writer,
    )
    _compile(
        VideoDecoderGraph(vae),
        (latents,),
        ["latents"],
        ["video"],
        "video_decoder.plan",
        tmp_path,
        False,
        writer,
    )
    writer.finish()
    assert path.is_file()
    outputs = _execute(plans["video_encoder.plan"], {"pixels": pixels}, ("mean", "std"))
    outputs.update(_execute(plans["video_decoder.plan"], {"latents": latents}, ("video",)))
    for name, value in outputs.items():
        torch.testing.assert_close(value, expected[name], atol=2e-4, rtol=2e-4)


def _execute(plan, inputs, output_names):
    import tensorrt as trt
    import torch

    logger = trt.Logger(trt.Logger.ERROR)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    assert engine is not None
    context = engine.create_execution_context()
    assert context is not None
    buffers = {name: value.to("cuda") for name, value in inputs.items()}
    for name in output_names:
        assert engine.get_tensor_dtype(name) == trt.float32
        buffers[name] = torch.empty(tuple(engine.get_tensor_shape(name)), device="cuda")
    for name, value in buffers.items():
        assert context.set_tensor_address(name, value.data_ptr())
    stream = torch.cuda.current_stream()
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    return {name: buffers[name].cpu() for name in output_names}

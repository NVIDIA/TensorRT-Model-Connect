# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy
import pytest
import torch
from diffusers import LTX2VideoTransformer3DModel
from diffusers.pipelines.ltx2.vocoder import UpSample1d, DownSample1d
from diffusers.pipelines.ltx2.connectors import LTX2TextConnectors
from families.joy_echo.graph import (
    ConnectorGraph,
    DenoisingGraph,
    FusedRootMeanSquareNorm,
    StaticAudioFilter,
    export_plan,
    split_rotary,
)


def test_exported_rotary_preserves_both_source_products(tmp_path):
    import numpy as np
    from onnx.reference import ReferenceEvaluator
    from diffusers.models.transformers.transformer_ltx2 import apply_split_rotary_emb

    class Rotary(torch.nn.Module):
        def forward(self, hidden, cos, sin):
            return split_rotary(hidden, (cos, sin))

    torch.manual_seed(628)
    hidden = torch.randn(1, 9, 128)
    cos, sin = torch.randn(1, 2, 9, 32), torch.randn(1, 2, 9, 32)
    expected = apply_split_rotary_emb(hidden, (cos, sin)).numpy()
    target = tmp_path / "rotary.onnx"
    torch.onnx.export(
        Rotary(),
        (hidden, cos, sin),
        str(target),
        input_names=["hidden", "cos", "sin"],
        output_names=["rotated"],
        opset_version=17,
        dynamo=False,
    )
    actual = ReferenceEvaluator(str(target)).run(
        None, {"hidden": hidden.numpy(), "cos": cos.numpy(), "sin": sin.numpy()}
    )[0]
    np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("up", [True, False])
@pytest.mark.parametrize("channels", [2, 5])
def test_static_sinc_filter_preserves_original_edges_and_depthwise_groups(up, channels):
    torch.manual_seed(625)
    original = UpSample1d(ratio=2) if up else DownSample1d(ratio=2)
    graph = StaticAudioFilter(copy.deepcopy(original), up)
    samples = torch.randn(1, channels, 17)
    samples[:, :, 0] = 2
    samples[:, :, 16] = -3
    torch.testing.assert_close(graph(samples), original(samples), atol=0, rtol=0)


@pytest.mark.gpu
def test_left_padding_shift_preserves_source_stable_register_placement():
    torch.manual_seed(627)
    container = LTX2TextConnectors(
        caption_channels=64,
        text_proj_in_factor=3,
        video_hidden_dim=256,
        audio_hidden_dim=128,
        video_connector_num_attention_heads=2,
        video_connector_attention_head_dim=128,
        video_connector_num_layers=1,
        audio_connector_num_attention_heads=2,
        audio_connector_attention_head_dim=64,
        audio_connector_num_layers=1,
        per_modality_projections=True,
        rope_type="split",
        rope_double_precision=True,
    ).eval()
    original = container.video_connector.cuda()
    graph = ConnectorGraph(copy.deepcopy(original).cpu()).cuda().eval()
    hidden = torch.randn(1, 1024, 256, device="cuda")
    for count in (1, 13, 1024):
        mask = torch.full((1, 1, 1, 1024), torch.finfo(torch.float32).min, device="cuda")
        mask[:, :, :, -count:] = 0
        with torch.inference_mode():
            expected, expected_mask = original(hidden, mask)
            actual, actual_mask = graph(hidden, mask)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        assert torch.equal(actual_mask, expected_mask)


def _joint_transformer(num_layers):
    return LTX2VideoTransformer3DModel(
        in_channels=128,
        out_channels=128,
        audio_in_channels=128,
        audio_out_channels=128,
        num_attention_heads=2,
        attention_head_dim=128,
        audio_num_attention_heads=2,
        audio_attention_head_dim=64,
        num_layers=num_layers,
        cross_attention_dim=256,
        audio_cross_attention_dim=128,
        gated_attn=True,
        audio_gated_attn=True,
        cross_attn_mod=True,
        audio_cross_attn_mod=True,
        rope_type="split",
        rope_double_precision=True,
        use_prompt_embeddings=False,
    ).eval()


@pytest.mark.gpu
def test_frozen_rotary_and_time_graph_preserves_complete_joint_block():
    torch.manual_seed(626)
    original = _joint_transformer(num_layers=1)
    graph = DenoisingGraph(copy.deepcopy(original)).cuda().eval()
    original.cuda()
    video = torch.randn(1, 2, 128, 8, 8, device="cuda")
    audio = torch.randn(1, 9, 128, device="cuda")
    video_context = torch.randn(1, 1024, 256, device="cuda")
    audio_context = torch.randn(1, 1024, 128, device="cuda")
    mask = torch.zeros(1, 1024, dtype=torch.int32, device="cuda")
    mask[:, 1000:] = 1
    for value in (1.0, 0.975, 0.421875):
        sigma = torch.tensor([value], device="cuda")
        time = sigma.reshape(1, 1) * 1000
        with torch.inference_mode():
            expected = original(
                hidden_states=video.permute(0, 1, 3, 4, 2).reshape(1, 128, 128),
                audio_hidden_states=audio,
                encoder_hidden_states=video_context,
                audio_encoder_hidden_states=audio_context,
                timestep=time.expand(1, 128),
                audio_timestep=time.expand(1, 9),
                sigma=time,
                audio_sigma=time,
                encoder_attention_mask=mask,
                audio_encoder_attention_mask=mask,
                num_frames=2,
                height=8,
                width=8,
                fps=24.0,
                audio_num_frames=9,
                use_cross_timestep=True,
                return_dict=False,
            )
            actual = graph(video, audio, video_context, audio_context, mask, sigma)
        assert len(actual) == len(expected) == 2
        for observed, gold in zip(actual, expected, strict=True):
            torch.testing.assert_close(observed, gold, atol=1e-5, rtol=1e-5)


@pytest.mark.gpu
def test_publisher_precision_denoiser_exports_two_joint_blocks(tmp_path):
    torch.manual_seed(626)
    # The second block receives a hidden state produced by the native plugins.
    graph = DenoisingGraph(_joint_transformer(num_layers=2), publisher_precision=True)
    plan = export_plan(
        graph,
        (
            torch.zeros(1, 2, 128, 8, 8),
            torch.zeros(1, 9, 128),
            torch.zeros(1, 1024, 256),
            torch.zeros(1, 1024, 128),
            torch.ones(1, 1024, dtype=torch.int32),
            torch.ones(1),
        ),
        ("video", "audio", "video_context", "audio_context", "attention_mask", "sigma"),
        ("velocity", "audio_velocity"),
        tmp_path,
        publisher_precision=True,
    )
    assert plan


@pytest.mark.gpu
@pytest.mark.parametrize("tokens", [128, 1024])
@pytest.mark.parametrize("width,affine", [(2048, False), (4096, True)])
def test_fused_rms_norm_preserves_published_fp32_rounding(tmp_path, tokens, width, affine):
    import tensorrt as trt

    generator = torch.Generator(device="cuda").manual_seed(626)
    hidden = torch.randn((1, tokens, width), generator=generator, device="cuda")
    hidden *= torch.logspace(-2, 2, width, device="cuda")
    original = torch.nn.RMSNorm(width, eps=1e-6, elementwise_affine=affine).cuda()
    with torch.inference_mode():
        if affine:
            original.weight.copy_(torch.rand(width, generator=generator, device="cuda"))
        expected = original(hidden)
    lowered = FusedRootMeanSquareNorm(original.cpu())
    plan = export_plan(lowered, (hidden.cpu(),), ("hidden",), ("normalized",), tmp_path)
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    engine = runtime.deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    actual = torch.empty_like(hidden)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    assert context.set_tensor_address("hidden", hidden.data_ptr())
    assert context.set_tensor_address("normalized", actual.data_ptr())
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)

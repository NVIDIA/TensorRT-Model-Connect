# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GPU TensorRT parity of a tiny Kandinsky 2.2 UNet and MoVQ decoder in both precisions."""

import numpy as np
import pytest

from families.kandinsky22 import graph, quantization
from tools.variant_coverage import covers_variant

pytestmark = [pytest.mark.gpu, pytest.mark.trt]


def _tiny_unet():
    import torch
    from diffusers import UNet2DConditionModel

    torch.manual_seed(3)
    return UNet2DConditionModel(
        sample_size=16,
        in_channels=4,
        out_channels=8,
        block_out_channels=(32, 64),
        layers_per_block=1,
        down_block_types=("ResnetDownsampleBlock2D", "SimpleCrossAttnDownBlock2D"),
        up_block_types=("SimpleCrossAttnUpBlock2D", "ResnetUpsampleBlock2D"),
        mid_block_type="UNetMidBlock2DSimpleCrossAttn",
        attention_head_dim=16,
        cross_attention_dim=32,
        encoder_hid_dim=48,
        encoder_hid_dim_type="image_proj",
        addition_embed_type="image",
        addition_embed_type_num_heads=16,
        resnet_time_scale_shift="scale_shift",
        norm_num_groups=8,
    ).eval()


def _tiny_movq():
    import torch
    from diffusers import VQModel

    torch.manual_seed(4)
    return VQModel(
        in_channels=3,
        out_channels=3,
        down_block_types=("DownEncoderBlock2D", "AttnDownEncoderBlock2D"),
        up_block_types=("AttnUpDecoderBlock2D", "UpDecoderBlock2D"),
        block_out_channels=(32, 64),
        layers_per_block=1,
        latent_channels=4,
        norm_num_groups=8,
        vq_embed_dim=4,
        num_vq_embeddings=16,
        norm_type="spatial",
    ).eval()


def _run(plan, tensors, output, shape):
    import tensorrt as trt
    import torch

    engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    result = torch.empty(shape, dtype=torch.float32, device="cuda")
    for name, value in tensors.items():
        context.set_tensor_address(name, value.data_ptr())
    context.set_tensor_address(output, result.data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    return result.cpu().numpy()


def _fp8_context(unet, inputs):
    """FP8 context of the tiny UNet with max-calibrated scales of one denoiser call."""
    import torch

    weights = quantization.quantized_weights(unet)
    modules = dict(unet.named_modules())
    amax = {}
    hooks = [
        modules[name].register_forward_pre_hook(
            lambda _module, args, name=name: amax.__setitem__(name, float(args[0].abs().max()))
        )
        for name in weights
    ]
    try:
        with torch.inference_mode():
            graph.DenoisingGraph(unet)(*inputs)
    finally:
        for hook in hooks:
            hook.remove()
    return quantization.QuantContext(
        weights, {name: value / quantization.FP8_E4M3_MAX for name, value in amax.items()}
    )


def _max_errors(precision, tmp_path, quantized=False):
    """Largest absolute UNet-prediction and image errors of the engines against PyTorch FP32."""
    import torch

    saved = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    dtype = torch.float16 if precision == "fp16" else torch.float32
    try:
        rng = np.random.default_rng(5)
        sample = torch.from_numpy(rng.standard_normal((1, 4, 16, 16), dtype=np.float32))
        timestep = torch.tensor([321.0])
        embedding = torch.from_numpy(rng.standard_normal((1, 48), dtype=np.float32))
        latents = torch.from_numpy(rng.standard_normal((1, 4, 16, 16), dtype=np.float32))
        with torch.inference_mode():
            expected_prediction = graph.DenoisingGraph(_tiny_unet())(sample, timestep, embedding)
            expected_image = graph.DecodeGraph(_tiny_movq())(latents)
        unet = _tiny_unet()
        quant = _fp8_context(unet, (sample, timestep, embedding)) if quantized else None
        denoiser = graph.export_plan(
            graph.DenoisingGraph(unet, dtype),
            (sample, timestep, embedding),
            ("sample", "timestep", "embedding"),
            "prediction",
            tmp_path / "denoiser",
            quant=quant,
        )
        if quantized:
            import tensorrt as trt

            engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(denoiser)
            information = engine.create_engine_inspector().get_engine_information(
                trt.LayerInformationFormat.JSON
            )
            assert "FP8" in information
        decoder = graph.export_plan(
            graph.DecodeGraph(_tiny_movq(), dtype),
            (latents,),
            ("latents",),
            "image",
            tmp_path / "decoder",
        )
        prediction = _run(
            denoiser,
            {"sample": sample.cuda(), "timestep": timestep.cuda(), "embedding": embedding.cuda()},
            "prediction",
            tuple(expected_prediction.shape),
        )
        image = _run(decoder, {"latents": latents.cuda()}, "image", tuple(expected_image.shape))
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = saved
    assert np.isfinite(prediction).all() and np.isfinite(image).all()
    return (
        float(np.abs(prediction - expected_prediction.numpy()).max()),
        float(np.abs(image - expected_image.numpy()).max()),
    )


@covers_variant(precision="fp32")
def test_tiny_decoder_matches_diffusers_fp32(tmp_path):
    prediction, image = _max_errors("fp32", tmp_path)
    assert prediction < 1e-3 and image < 1e-4


@covers_variant(precision="fp16")
def test_tiny_decoder_matches_diffusers_fp16(tmp_path):
    prediction, image = _max_errors("fp16", tmp_path)
    assert prediction < 2e-2 and image < 1e-2


@covers_variant(precision="fp16", quantization="fp8")
def test_tiny_decoder_fp8_stays_close_to_diffusers(tmp_path):
    prediction, image = _max_errors("fp16", tmp_path, quantized=True)
    assert prediction < 0.15 and image < 1e-2

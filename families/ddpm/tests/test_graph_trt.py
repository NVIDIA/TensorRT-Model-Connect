# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GPU TensorRT parity of a tiny DDPM UNet in both precisions against Diffusers FP32."""

import numpy as np
import pytest

from families.ddpm import calibrate_fp8_scales, model, quantization
from tools.variant_coverage import covers_variant

pytestmark = [pytest.mark.gpu, pytest.mark.trt]

# Diffusers renamed the attention projections; the published checkpoint keeps the old names.
_ATTENTION_NAMES = {
    ".to_q.": ".query.",
    ".to_k.": ".key.",
    ".to_v.": ".value.",
    ".to_out.0.": ".proj_attn.",
}


def _tiny_unet(offset):
    import torch
    from diffusers import UNet2DModel

    torch.manual_seed(5)
    unet = UNet2DModel(
        sample_size=8,
        in_channels=3,
        out_channels=3,
        layers_per_block=1,
        block_out_channels=(32, 64),
        norm_num_groups=8,
        norm_eps=1e-6,
        down_block_types=("DownBlock2D", "AttnDownBlock2D"),
        up_block_types=("AttnUpBlock2D", "UpBlock2D"),
        attention_head_dim=None,
        downsample_padding=0,
        flip_sin_to_cos=False,
        freq_shift=1,
    ).eval()
    with torch.no_grad():
        # Raises the residual stream so the GroupNorm squares exceed the fp16 range.
        unet.conv_in.bias[0] += offset
    weights = {}
    for name, value in unet.state_dict().items():
        for new, old in _ATTENTION_NAMES.items():
            name = name.replace(new, old)
        weights[name] = value.numpy().astype(np.float32)
    return unet, {"_class_name": "UNet2DModel", **dict(unet.config)}, weights


def _max_error(precision, offset=0.0, quantized=False):
    import tensorrt as trt
    import torch

    saved = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    try:
        unet, config, weights = _tiny_unet(offset)
        quant = None
        if quantized:
            from diffusers import DDPMScheduler

            names = quantization.quantized_names(weights)
            scales = calibrate_fp8_scales.calibrate(
                unet.cuda(), DDPMScheduler, names, seeds=2, steps=10
            )
            unet.cpu()
            quant = quantization.QuantContext(scales)
        plan = model.compile_engine(
            model.validate_config(config), weights, 1000, precision=precision, quant=quant
        )
        if quantized:
            inspector = (
                trt.Runtime(trt.Logger(trt.Logger.ERROR))
                .deserialize_cuda_engine(plan)
                .create_engine_inspector()
            )
            layers = inspector.get_engine_information(trt.LayerInformationFormat.JSON)
            assert "FP8" in layers
        engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(plan)
        context = engine.create_execution_context()
        sample = torch.from_numpy(
            np.random.default_rng(3).standard_normal((1, 3, 8, 8), dtype=np.float32)
        )
        errors = []
        for step in (0, 500, 999):
            with torch.inference_mode():
                expected = unet(sample, step).sample.numpy()
            inputs = {
                "sample": sample.cuda(),
                "timestep": torch.tensor([step], dtype=torch.int32).cuda(),
                "noise": torch.empty((1, 3, 8, 8), device="cuda"),
            }
            for name, tensor in inputs.items():
                assert context.set_tensor_address(name, tensor.data_ptr())
            assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
            torch.cuda.synchronize()
            actual = inputs["noise"].cpu().numpy()
            assert np.isfinite(actual).all()
            errors.append(float(np.abs(actual - expected).max()))
        return max(errors)
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = saved


@covers_variant(precision="fp32")
def test_tiny_unet_matches_diffusers_fp32():
    assert _max_error("fp32") < 1e-4


@covers_variant(precision="fp16")
@pytest.mark.parametrize("offset", [0.0, 400.0], ids=["plain", "large_norm_input"])
def test_tiny_unet_matches_diffusers_fp16(offset):
    assert _max_error("fp16", offset) < 2e-2


@covers_variant(precision="fp16", quantization="fp8")
def test_tiny_unet_fp8_stays_close_to_diffusers():
    assert _max_error("fp16", quantized=True) < 0.25

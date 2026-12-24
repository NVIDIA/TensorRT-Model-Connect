# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GPU TensorRT parity of a tiny one-step consistency graph in both precisions."""

import numpy as np
import pytest

from families.consistency_model import graph
from tools.variant_coverage import covers_variant

pytestmark = [pytest.mark.gpu, pytest.mark.trt]


def _tiny_generation(dtype):
    import torch
    from diffusers import CMStochasticIterativeScheduler, UNet2DModel

    torch.manual_seed(11)
    unet = UNet2DModel(
        sample_size=64,
        block_out_channels=(32, 64),
        layers_per_block=1,
        down_block_types=("ResnetDownsampleBlock2D", "AttnDownBlock2D"),
        up_block_types=("AttnUpBlock2D", "ResnetUpsampleBlock2D"),
        attention_head_dim=16,
        norm_num_groups=8,
        attn_norm_num_groups=8,
        num_class_embeds=1000,
        resnet_time_scale_shift="scale_shift",
        downsample_type="resnet",
        upsample_type="resnet",
        flip_sin_to_cos=True,
        freq_shift=0,
    ).eval()
    scheduler = CMStochasticIterativeScheduler(
        num_train_timesteps=40, sigma_min=0.002, sigma_max=80.0, sigma_data=0.5, rho=7.0
    )
    return graph.GenerationGraph(unet, scheduler, dtype)


def _max_error(precision, tmp_path):
    import tensorrt as trt
    import torch

    saved = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    try:
        reference = _tiny_generation(torch.float32)
        noise = torch.from_numpy(
            np.random.default_rng(5).standard_normal((1, 3, 64, 64), dtype=np.float32)
        )
        class_id = torch.tensor([321], dtype=torch.int32)
        with torch.inference_mode():
            expected = reference(noise, class_id).numpy()
        dtype = torch.float16 if precision == "fp16" else torch.float32
        plan = graph.export_plan(_tiny_generation(dtype), tmp_path)
        engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(plan)
        context = engine.create_execution_context()
        tensors = {
            "initial_latents": noise.cuda(),
            "class_id": class_id.cuda(),
            "image": torch.empty((1, 64, 64, 3), device="cuda"),
        }
        for name, tensor in tensors.items():
            assert context.set_tensor_address(name, tensor.data_ptr())
        assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        actual = tensors["image"].cpu().numpy()
        assert np.isfinite(actual).all()
        return float(np.abs(actual - expected).max())
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = saved


@covers_variant(precision="fp32")
def test_tiny_generation_matches_diffusers_fp32(tmp_path):
    assert _max_error("fp32", tmp_path) < 1e-4


@covers_variant(precision="fp16")
def test_tiny_generation_matches_diffusers_fp16(tmp_path):
    assert _max_error("fp16", tmp_path) < 1e-2

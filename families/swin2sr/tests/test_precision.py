# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GPU parity of small fp16 and FP32 Swin2SR engines against Transformers."""

from __future__ import annotations

import math

import numpy as np
import pytest

from families.swin2sr.config import DEPTHS, HEADS, WINDOW, WIDTH, Geometry
from families.swin2sr.weights import _shapes
from tools.variant_coverage import covers_variant

pytestmark = [pytest.mark.gpu, pytest.mark.trt]

# Added to one channel of the first stage's patch-embedding bias: the residual stream
# then holds 7e4, above the fp16 maximum (65504), as on real images.
_LARGE_RESIDUAL = 7.0e4


def _model(offset: float):
    import torch
    from transformers import Swin2SRConfig, Swin2SRForImageSuperResolution

    torch.manual_seed(3)
    config = Swin2SRConfig(
        image_size=64,
        patch_size=1,
        num_channels=3,
        embed_dim=WIDTH,
        depths=list(DEPTHS),
        num_heads=[HEADS] * len(DEPTHS),
        window_size=WINDOW,
        mlp_ratio=2.0,
        upscale=2,
        img_range=1.0,
        resi_connection="1conv",
        upsampler="pixelshuffle",
    )
    model = Swin2SRForImageSuperResolution(config).eval().float()
    weights = {}
    with torch.no_grad():
        model.state_dict()["swin2sr.encoder.stages.0.patch_embed.projection.bias"][0] += offset
        for name, value in model.state_dict().items():
            if name in _shapes():
                weights[name] = value.detach().cpu().numpy().astype(np.float32)
    return model, weights


def _run(plan: bytes, pixels: np.ndarray) -> np.ndarray:
    import tensorrt as trt
    import torch

    engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(plan)
    assert engine is not None
    context = engine.create_execution_context()
    source = torch.from_numpy(pixels).cuda()
    output = torch.empty(tuple(engine.get_tensor_shape("reconstruction")), device="cuda")
    context.set_tensor_address("pixel_values", source.data_ptr())
    context.set_tensor_address("reconstruction", output.data_ptr())
    stream = torch.cuda.current_stream()
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    return output.cpu().numpy()


def _error(precision: str, offset: float) -> float:
    """Largest output error of an 8x8-pixel engine against Transformers FP32."""
    import torch

    from families.swin2sr.model import build_engine

    saved = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    try:
        model, weights = _model(offset)
        geometry = Geometry(8, 8)
        height, width = geometry.padded
        pixels = np.random.default_rng(5).random((1, 3, height, width), dtype=np.float32)
        with torch.inference_mode():
            expected = model(pixel_values=torch.from_numpy(pixels)).reconstruction.numpy()
        actual = _run(build_engine(weights, geometry, precision=precision), pixels)
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = saved
    assert actual.shape == expected.shape == (1, 3, 2 * height, 2 * width)
    assert np.isfinite(expected).all()
    assert np.isfinite(actual).all()
    return float(np.max(np.abs(actual - expected)))


@covers_variant(precision="fp32")
def test_fp32_engine_matches_transformers():
    error = _error("fp32", 0.0)
    assert error < 1e-4, error


@covers_variant(precision="fp16")
@pytest.mark.parametrize("offset", [0.0, _LARGE_RESIDUAL], ids=["plain", "large_residual"])
def test_fp16_engine_matches_transformers(offset):
    error = _error("fp16", offset)
    assert math.isfinite(error) and error < 2e-2, error

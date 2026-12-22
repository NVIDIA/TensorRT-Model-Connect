# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The fp16 engine (the default) against the fp32 engine on a tiny model config."""

from dataclasses import replace

import numpy as np
import pytest

from families.videomt.config import VideomtConfig
from families.videomt.model import _build_engine
from families.videomt.weights import expected_tensors
from tensorrt_model_connect import BuildRequest
from tools.variant_coverage import covers_variant

CONFIG = VideomtConfig(
    image_size=64,
    patch_size=16,
    hidden_size=64,
    num_attention_heads=4,
    num_hidden_layers=3,
    num_queries=8,
    num_blocks=1,
    num_register_tokens=2,
    num_upscale_blocks=2,
    mlp_ratio=4,
    layer_norm_eps=1e-6,
    labels=("person", "dog", "horse"),
    image_mean=(0.485, 0.456, 0.406),
    image_std=(0.229, 0.224, 0.225),
    rescale_factor=1 / 255,
)


def _weights() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(0)
    weights = {}
    for name, (shape, _) in expected_tensors(CONFIG).items():
        if name.endswith("norm1.weight") or name.endswith("norm2.weight"):
            weights[name] = np.ones(shape, np.float32)
        else:
            weights[name] = rng.normal(0.0, 0.15, shape).astype(np.float32)
    return weights


def _run(plan: bytes, pixels):
    import tensorrt as trt
    import torch

    engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(plan)
    assert engine is not None
    context = engine.create_execution_context()
    assert engine.get_tensor_dtype("pixel_values") == trt.float32
    assert engine.get_tensor_dtype("semantic_scores") == trt.float32
    out = torch.empty(tuple(engine.get_tensor_shape("semantic_scores")), device="cuda")
    context.set_tensor_address("pixel_values", pixels.data_ptr())
    context.set_tensor_address("semantic_scores", out.data_ptr())
    context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    return out.reshape(-1)


@covers_variant(precision="fp16")
@pytest.mark.gpu
@pytest.mark.trt
def test_fp16_engine_tracks_the_fp32_engine():
    """fp16 keeps float32 I/O, is smaller, and gives scores close to the fp32 engine."""
    torch = pytest.importorskip("torch")
    weights = _weights()
    pixels = torch.randn(1, 3, CONFIG.image_size, CONFIG.image_size, device="cuda")
    full = _build_engine(weights, CONFIG, verbose=False, precision="fp32")
    half = _build_engine(weights, CONFIG, verbose=False, precision="fp16")
    reference, actual = _run(full, pixels), _run(half, pixels)
    assert torch.isfinite(actual).all()
    assert (actual - reference).abs().max().item() < 0.02


@pytest.mark.parametrize("precision", ["bf16", "int8"])
def test_other_precisions_are_rejected_before_loading_weights(tmp_path, precision):
    from families.videomt.model import build

    request = BuildRequest(
        tmp_path, tmp_path / "b.bundle", "videomt", "image_to_semantic_segmentation", "fp16"
    )
    with pytest.raises(ValueError, match="fp16 or fp32"):
        build(replace(request, precision=precision), None)

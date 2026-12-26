# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tiny FP32 and FP16 engines against the PyTorch model."""

import numpy as np
import pytest

from tools.variant_coverage import covers_variant


def run_tiny(precision, seed=7, **build):
    """Features of a tiny engine and of the PyTorch model for one random clip."""
    import torch
    import tensorrt as trt
    from families.pe_audio.model import compile_engine
    from families.pe_audio.tests.math_check import tiny_model

    config, model, weights = tiny_model()
    torch.manual_seed(seed)
    audio = torch.randn(1, 1, 160, device="cuda") * 0.15
    mask = torch.ones(1, 160, device="cuda", dtype=torch.int64)
    with torch.inference_mode():
        expected = model.get_audio_embeds(audio, padding_mask=mask)[0].cpu().numpy()
    plan = compile_engine(config.to_dict(), weights, samples=160, precision=precision, **build)
    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    source = audio[..., None].contiguous()
    output = torch.empty(tuple(engine.get_tensor_shape("features")), device="cuda")
    assert engine.get_tensor_dtype("input_values") == trt.float32
    assert engine.get_tensor_dtype("features") == trt.float32
    context.set_tensor_address("input_values", source.data_ptr())
    context.set_tensor_address("features", output.data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    return engine, output[0].cpu().numpy(), expected


def cosine(a, b):
    return (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1))


@pytest.mark.gpu
@covers_variant(precision="fp32")
def test_tiny_fp32_stages():
    from families.pe_audio.tests.math_check import check_stages

    check_stages()


@pytest.mark.gpu
@covers_variant(precision="fp16")
def test_tiny_fp16_engine():
    _, features, expected = run_tiny("fp16")
    assert np.isfinite(features).all()
    assert cosine(features, expected).min() > 0.999
    assert not np.array_equal(features, expected)

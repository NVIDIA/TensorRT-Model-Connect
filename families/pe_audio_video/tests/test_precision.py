# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tiny FP32 and FP16 engines against the PyTorch model."""

import numpy as np
import pytest

from tools.variant_coverage import covers_variant


def run_engine(plan, inputs, output):
    """Run one engine on CUDA tensors and return ``output`` on the CPU."""
    import torch
    import tensorrt as trt

    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(plan)
    assert engine is not None
    context = engine.create_execution_context()
    values = {name: value.cuda().contiguous() for name, value in inputs.items()}
    for name in values:
        assert engine.get_tensor_dtype(name) in (trt.float32, trt.int32)
    assert engine.get_tensor_dtype(output) == trt.float32
    values[output] = torch.empty(tuple(engine.get_tensor_shape(output)), device="cuda")
    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        if name not in values:
            shape = tuple(engine.get_tensor_shape(name))
            values[name] = torch.empty(shape, device="cuda")
        assert context.set_tensor_address(name, values[name].data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    return values[output].cpu().numpy()


def cosine(a, b):
    a, b = a.reshape(-1, a.shape[-1]), b.reshape(-1, b.shape[-1])
    return (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1))


@pytest.mark.gpu
@covers_variant(precision="fp32")
def test_tiny_fp32_stages():
    from families.pe_audio_video.tests.math_check import check_stages

    check_stages()


@pytest.mark.gpu
@covers_variant(precision="fp16")
def test_tiny_fp16_engines():
    import torch
    from families.pe_audio_video.model import compile_engine
    from families.pe_audio_video.tests.math_check import tiny_model

    c, model, weights = tiny_model()
    config = c.to_dict()
    model = model.cuda()
    torch.manual_seed(11)
    pixels = torch.randn(2, 3, 28, 28, device="cuda")
    audio = torch.randn(1, 1, 320, device="cuda") * 0.2
    ids = torch.randint(3, 64, (1, 16), device="cuda")
    mask = torch.zeros(1, 16, device="cuda")
    mask[:, :9] = 1
    with torch.inference_mode():
        audio_hidden = model.audio_model.audio_encoder(audio).last_hidden_state
        logits = model.video_model.video_encoder.embedder.vision_model(pixels).logits
        video = model.video_model.video_encoder(pixel_values_videos=pixels[None])
        fused = model.audio_video_encoder(input_values=audio, pixel_values_videos=pixels[None])
        expected = {
            "audio": audio_hidden,
            "vision": logits,
            "video": video.last_hidden_state,
            "fusion": model.audio_video_head(fused.pooler_output),
            "text": model.get_text_audio_video_embeds(ids, mask),
        }
    cases = {
        "audio": (dict(input_values=audio.reshape(1, 1, 320, 1)), "audio_hidden"),
        "vision": (dict(pixel_values=pixels), "vision_logits"),
        "video": (dict(vision_logits=logits[None]), "video_hidden"),
        "fusion": (
            dict(audio_hidden=audio_hidden, video_hidden=video.last_hidden_state),
            "embedding",
        ),
        "text": (dict(input_ids=ids.int(), attention_mask=mask), "embedding"),
    }
    for mode, (inputs, output) in cases.items():
        plan = compile_engine(
            weights, config, mode, samples=320, frames=2, capacity=16, precision="fp16"
        )
        actual = run_engine(plan, inputs, output)
        wanted = expected[mode].cpu().numpy().reshape(actual.shape)
        assert np.isfinite(actual).all(), mode
        assert cosine(actual, wanted).min() > 0.999, mode
        assert not np.array_equal(actual, wanted), mode

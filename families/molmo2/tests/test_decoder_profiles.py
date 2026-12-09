# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The decoder engine's prompt and one-row decode profiles compute the same step."""

import pytest

from families.molmo2.tests.test_quantization import TINY, _TinyWeights


def _step(trt, torch, engine, profile, past, rows):
    context = engine.create_execution_context()
    stream = torch.cuda.current_stream().cuda_stream
    assert context.set_optimization_profile_async(profile, stream)
    generator = torch.Generator().manual_seed(2)
    mask = torch.zeros(1, rows, past + 1 + rows)
    mask[..., 0] = -1e30
    tensors = {
        "embeddings": torch.randn(rows, 64, generator=generator).cuda(),
        "positions": torch.arange(past, past + rows, dtype=torch.int32).cuda(),
        "attention_mask": mask.cuda(),
        "logits": torch.empty(1, 128, device="cuda"),
    }
    for layer in range(2):
        for kind in ("k", "v"):
            cache = torch.randn(past + 1, 32, generator=generator).to(torch.bfloat16)
            tensors[f"past_{kind}_{layer}"] = cache.cuda()
            tensors[f"new_{kind}_{layer}"] = torch.empty(
                rows, 32, dtype=torch.bfloat16, device="cuda"
            )
    for name, tensor in tensors.items():
        if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
            assert context.set_input_shape(name, tuple(tensor.shape))
        context.set_tensor_address(name, tensor.data_ptr())
    assert context.execute_async_v3(stream)
    torch.cuda.synchronize()
    return tensors["logits"][0].clone(), tensors["new_k_1"].clone()


def test_decode_profile_matches_prompt_profile():
    torch = pytest.importorskip("torch")
    trt = pytest.importorskip("tensorrt")
    if not torch.cuda.is_available():
        pytest.skip("TensorRT build requires CUDA")
    from families.molmo2.model import build_decoder

    maximum = 16
    plan = build_decoder({"text_config": TINY}, _TinyWeights(), "bf16", maximum)
    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(plan)
    assert engine.num_optimization_profiles == 2
    # Profile 1 is tuned for one new row and accepts any cache length up to the limit.
    assert [tuple(s) for s in engine.get_tensor_profile_shape("embeddings", 1)[:2]] == [(1, 64)] * 2
    assert tuple(engine.get_tensor_profile_shape("past_k_0", 1)[2]) == (maximum, 32)
    assert tuple(engine.get_tensor_profile_shape("embeddings", 0)[2]) == (maximum, 64)
    # The native runtime sizes each context's outputs at its profile's maximum
    # input shapes, so those shapes must be consistent with each other.
    for profile in (0, 1):
        context = engine.create_execution_context()
        assert context.set_optimization_profile_async(
            profile, torch.cuda.current_stream().cuda_stream
        )
        for index in range(engine.num_io_tensors):
            name = engine.get_tensor_name(index)
            if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                assert context.set_input_shape(
                    name, engine.get_tensor_profile_shape(name, profile)[2]
                )
        for name in ("logits", "new_k_0"):
            assert min(context.get_tensor_shape(name)) > 0, (profile, name)
    for past in (1, 7, maximum - 1):
        prompt_logits, prompt_k = _step(trt, torch, engine, 0, past, 1)
        decode_logits, decode_k = _step(trt, torch, engine, 1, past, 1)
        assert torch.isfinite(decode_logits).all()
        assert torch.equal(prompt_k, decode_k)
        torch.testing.assert_close(decode_logits, prompt_logits, rtol=2e-2, atol=2e-2)

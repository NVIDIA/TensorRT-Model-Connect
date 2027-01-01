# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Packed E4M3 expert engines (FP32 expansion and FP8 GEMMs) against an independent Torch oracle."""

import pytest
import torch

from families.minimax_m2.model import engine

SHAPES = {"gate": (1536, 3072), "up": (1536, 3072), "down": (3072, 1536)}


def expand(packed, scales):
    rows, columns = packed.shape
    blocks = scales.repeat_interleave(128, 0).repeat_interleave(128, 1)[:rows, :columns]
    return packed.float() * blocks


def group_fp8(x):
    # Dynamic E4M3 activations per token and 128-wide K group, as the checkpoint declares.
    groups = x.view(x.shape[0], -1, 128)
    scale = (groups.abs().amax(-1, keepdim=True) / 448.0).clamp_min(1e-12)
    return ((groups / scale).to(torch.float8_e4m3fn).float() * scale).view(x.shape)


def run_expert(compute):
    import tensorrt as trt

    generator = torch.Generator().manual_seed(7)
    weights = {}
    for name, shape in SHAPES.items():
        packed = (torch.randn(shape, generator=generator) * 64).to(torch.float8_e4m3fn)
        scales = torch.rand((shape[0] // 128, shape[1] // 128), generator=generator) * 1e-3 + 1e-4
        weights[name] = (packed.cuda(), scales.cuda())
    hidden = torch.randn((5, 3072), generator=generator).cuda()
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    plan = runtime.deserialize_cuda_engine(engine("expert", 8, compute=compute))
    context = plan.create_execution_context()
    feeds = {"hidden": hidden}
    for name, (packed, scales) in weights.items():
        feeds[name], feeds[name + "_scale"] = packed, scales
    for name, value in feeds.items():
        context.set_input_shape(name, tuple(value.shape))
        context.set_tensor_address(name, value.data_ptr())
    result = torch.empty((5, 3072), device="cuda")
    context.set_tensor_address("result", result.data_ptr())
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    return hidden, {name: expand(*value) for name, value in weights.items()}, result


@pytest.fixture
def exact_matmul():
    previous = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    yield
    torch.backends.cuda.matmul.allow_tf32 = previous


@pytest.mark.gpu
@pytest.mark.parametrize("compute", ["fp32", "fp8"])
def test_packed_expert_engine_matches_oracle(compute, exact_matmul):
    if not torch.cuda.is_available():
        pytest.skip("requires a CUDA device")
    hidden, w, result = run_expert(compute)
    act = group_fp8 if compute == "fp8" else (lambda x: x)
    with torch.no_grad():
        x = act(hidden)
        expected = act(torch.nn.functional.silu(x @ w["gate"].T) * (x @ w["up"].T)) @ w["down"].T
    assert torch.isfinite(result).all()
    if compute == "fp32":
        torch.testing.assert_close(result, expected, rtol=1e-4, atol=1e-4)
    else:
        # A last-bit FP32 difference can move one E4M3 rounding; bound the total instead.
        assert ((result - expected).norm() / expected.norm()).item() < 1e-3

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TensorRT expands packed E4M3 expert weights exactly, against an independent Torch oracle."""

import pytest
import torch

from families.minimax_m2.model import engine

SHAPES = {"gate": (1536, 3072), "up": (1536, 3072), "down": (3072, 1536)}


def expand(packed, scales):
    rows, columns = packed.shape
    blocks = scales.repeat_interleave(128, 0).repeat_interleave(128, 1)[:rows, :columns]
    return packed.float() * blocks


@pytest.fixture
def exact_matmul():
    previous = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    yield
    torch.backends.cuda.matmul.allow_tf32 = previous


@pytest.mark.gpu
def test_packed_expert_engine_matches_expanded_weights(exact_matmul):
    import tensorrt as trt

    if not torch.cuda.is_available():
        pytest.skip("requires a CUDA device")
    generator = torch.Generator().manual_seed(7)
    weights = {}
    for name, shape in SHAPES.items():
        packed = (torch.randn(shape, generator=generator) * 64).to(torch.float8_e4m3fn)
        scales = torch.rand((shape[0] // 128, shape[1] // 128), generator=generator) * 1e-3 + 1e-4
        weights[name] = (packed.cuda(), scales.cuda())
    hidden = torch.randn((5, 3072), generator=generator).cuda()
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    plan = runtime.deserialize_cuda_engine(engine("expert", 8))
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
    gate, up, down = (expand(*weights[name]) for name in SHAPES)
    with torch.no_grad():
        expected = (torch.nn.functional.silu(hidden @ gate.T) * (hidden @ up.T)) @ down.T
    assert torch.isfinite(result).all()
    torch.testing.assert_close(result, expected, rtol=1e-4, atol=1e-4)

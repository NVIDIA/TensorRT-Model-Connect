# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math

import numpy as np
import pytest


@pytest.mark.trt
def test_rms_norm_stays_finite_when_bf16_input_would_overflow_fp32_squares():
    import tensorrt as trt
    import torch

    from families.glm4.graph import _Network
    from families.glm4.weights import BF16

    assert torch.cuda.is_available()
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    config = builder.create_builder_config()
    source = network.add_input("input", trt.bfloat16, (2, 4))
    graph = _Network(network)
    result = graph.rms_norm(source, np.ones(4, dtype=BF16), 1e-5, axis=1)
    result.name = "output"
    network.mark_output(result)
    plan = builder.build_serialized_network(network, config)
    assert plan is not None
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    assert engine is not None
    context = engine.create_execution_context()
    x = torch.tensor(
        [[0.5, -1.0, 2.0, -0.25], [1e20, -2e20, 3e20, -4e20]],
        device="cuda",
        dtype=torch.bfloat16,
    )
    y = torch.empty_like(x)
    assert context.set_tensor_address("input", x.data_ptr())
    assert context.set_tensor_address("output", y.data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()

    values = x.double()
    expected = (values * torch.rsqrt(values.square().mean(dim=-1, keepdim=True) + 1e-5)).to(
        torch.bfloat16
    )
    widened = x.float()
    old = widened * torch.rsqrt(widened.square().mean(dim=-1, keepdim=True) + 1e-5)
    assert torch.count_nonzero(old[1]).item() == 0
    assert torch.equal(y, expected)


@pytest.mark.trt
@pytest.mark.parametrize(
    "head_dim,magnitude,query_rows",
    [(16, 8e18, 1), (8, 8e18, 1), (128, 4e18, 1), (128, 4e18, 64)],
)
def test_attention_scales_large_queries_before_fp32_accumulation(head_dim, magnitude, query_rows):
    import tensorrt as trt
    import torch

    from families.glm4.graph import _Network, _attention_scores

    assert torch.cuda.is_available()
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    config = builder.create_builder_config()
    config.clear_flag(trt.BuilderFlag.TF32)
    query = network.add_input("query", trt.bfloat16, (1, 1, 1, query_rows, head_dim))
    keys = network.add_input("keys", trt.bfloat16, (1, 1, 1, 2 * query_rows, head_dim))
    graph = _Network(network)
    result = _attention_scores(graph, query, keys, head_dim)
    result.name = "scores"
    network.mark_output(result)
    plan = builder.build_serialized_network(network, config)
    assert plan is not None
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    assert engine is not None
    context = engine.create_execution_context()

    x = torch.full((1, 1, 1, query_rows, head_dim), magnitude, dtype=torch.bfloat16, device="cuda")
    k = torch.cat((x, -x), dim=-2).contiguous()
    scale = 1.0 / math.sqrt(head_dim)
    old = (x.float() @ k.float().transpose(-1, -2)) * scale
    expected = ((x.double() * scale) @ k.double().transpose(-1, -2)).float()
    y = torch.empty_like(expected)
    assert context.set_tensor_address("query", x.data_ptr())
    assert context.set_tensor_address("keys", k.data_ptr())
    assert context.set_tensor_address("scores", y.data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    assert torch.isinf(old).all().item()
    assert torch.isfinite(y).all().item()
    torch.testing.assert_close(y, expected, rtol=1e-6, atol=0)

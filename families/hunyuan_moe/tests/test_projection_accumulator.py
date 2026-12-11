# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""K/V retain their FP32 accumulator before returning to BF16 activations."""

import tensorrt as trt
import torch
from torch.nn import functional as F

from families.hunyuan_moe.graph import Graph
from families.hunyuan_moe.tests.math_check import execute, numpy


def test_kv_projection_retains_float32_accumulator():
    torch.manual_seed(347)
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    weight = (torch.randn(1024, 4096) / 32).bfloat16()
    name = "model.layers.0.self_attn.k_proj"
    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    graph = Graph(network, {name + ".weight": numpy(weight)})
    original_matmul = graph.matmul

    def observed_matmul(x, y, transpose=False):
        value = original_matmul(x, y, transpose)
        graph.output(value, "projection_accumulator")
        return value

    graph.matmul = observed_matmul
    inputs = network.add_input("hidden", trt.bfloat16, (1, -1, 4096))
    graph.output(graph.linear(inputs, name), "projected")
    profile = builder.create_optimization_profile()
    profile.set_shape("hidden", (1, 1, 4096), (1, 11, 4096), (1, 16, 4096))
    options = builder.create_builder_config()
    options.clear_flag(trt.BuilderFlag.TF32)
    options.add_optimization_profile(profile)
    plan = builder.build_serialized_network(network, options)
    assert plan is not None
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    assert engine
    context = engine.create_execution_context()
    for length in (1, 11, 3, 1):
        hidden = torch.randn(1, length, 4096).bfloat16()
        arguments = dict(hidden=hidden)
        if any(engine.get_tensor_name(i) == "projection_unit" for i in range(engine.num_io_tensors)):
            arguments["projection_unit"] = torch.ones((1, 1, 1), dtype=torch.float32)
        actual = execute(engine, context, arguments)
        expected = F.linear(hidden.cuda().float(), weight.cuda().float()).cpu()
        torch.testing.assert_close(
            actual["projection_accumulator"].float(), expected, atol=5e-5, rtol=5e-5
        )
        torch.testing.assert_close(
            actual["projected"].float(), expected.bfloat16().float(), atol=0.015625, rtol=0.015625
        )

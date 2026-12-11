# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Convolutions round before bias; biased linear projections retain fused bias."""

import pytest

pytestmark = [pytest.mark.gpu, pytest.mark.trt]


def test_convolution_and_linear_bias_have_distinct_bf16_boundaries():
    trt = pytest.importorskip("tensorrt")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    from torch.nn import functional as F

    from families.glm4v_moe.graph import Graph
    from families.glm4v_moe.tests.math_check import execute, numpy

    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    weight = torch.tensor([[1.0, 1 / 256]], device="cuda", dtype=torch.bfloat16)
    bias = torch.tensor([1 / 256], device="cuda", dtype=torch.bfloat16)
    weights = {"linear.weight": numpy(weight), "linear.bias": numpy(bias)}
    inputs, expected = {}, {}
    for dimensions in (2, 3):
        name = f"conv{dimensions}"
        shape = (16, 1) + (1,) * (dimensions - 1) + (2,)
        kernel = (1,) * (dimensions - 1) + (2,)
        inputs[name] = torch.ones(shape, dtype=torch.bfloat16)
        w = weight.reshape(1, 1, *kernel)
        weights[name + ".weight"], weights[name + ".bias"] = numpy(w), numpy(bias)
        expected[name] = getattr(F, name + "d")(inputs[name].cuda(), w, bias, stride=kernel).cpu()
        assert torch.equal(expected[name], torch.ones_like(expected[name]))
    inputs["linear"] = torch.ones((1, 16, 2), dtype=torch.bfloat16)
    expected["linear"] = F.linear(inputs["linear"].cuda(), weight, bias).cpu()
    assert torch.equal(expected["linear"], torch.full_like(expected["linear"], 1 + 1 / 128))
    graph = Graph(network, weights)
    for name, value in inputs.items():
        tensor = network.add_input(name, trt.bfloat16, tuple(value.shape))
        if name == "linear":
            result = graph.linear(tensor, name, bias=True)
        else:
            result = graph.conv(tensor, name, tuple(weights[name + ".weight"].shape[2:]))
        graph.output(result, name + "_output")
    plan = builder.build_serialized_network(network, builder.create_builder_config())
    assert plan is not None
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    assert engine
    actual = execute(engine, engine.create_execution_context(), inputs)
    for name, value in expected.items():
        torch.testing.assert_close(actual[name + "_output"], value, atol=0, rtol=0)

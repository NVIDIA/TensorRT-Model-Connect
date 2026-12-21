# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GPU regressions for FP32 reductions and attention accumulation."""

import numpy as np
import pytest

from ..model import EncoderConfig

pytestmark = pytest.mark.trt


def _run_graph(graph_step, values, weights):
    import tensorrt as trt
    import torch

    from ..network import EncoderGraph

    config = EncoderConfig(4, 1, 1, 8, 2, 8, 2, 0, 1e-12)
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 1
    options.clear_flag(trt.BuilderFlag.TF32)
    graph = EncoderGraph(network, config, weights, values.shape[0])
    input_tensor = network.add_input("input", trt.float32, values.shape)
    output = graph_step(graph, input_tensor)
    output.name = "output"
    network.mark_output(output)
    plan = builder.build_serialized_network(network, options)
    assert plan is not None
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    assert engine is not None
    context = engine.create_execution_context()
    source = values.cuda()
    result = torch.empty_like(source)
    assert context.set_tensor_address("input", source.data_ptr())
    assert context.set_tensor_address("output", result.data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    return result.cpu().numpy()


def test_layer_norm_preserves_epsilon_and_wide_variance():
    """Half-precision epsilon would flush to zero, and squared inputs would overflow."""
    import torch

    values = torch.tensor([[0.0, 0.0, 0.0, 0.0], [900.0, -900.0, 300.0, -300.0]])
    gamma, beta = torch.ones(4), torch.tensor([0.25, 0.5, -0.125, 1.0])
    reference = torch.nn.functional.layer_norm(values, (4,), gamma, beta, 1e-12).numpy()
    actual = _run_graph(
        lambda graph, tensor: graph.norm(tensor, "norm"),
        values,
        {"norm.weight": gamma, "norm.bias": beta},
    )
    np.testing.assert_allclose(actual, reference, atol=1e-6)


def test_attention_preserves_large_query_key_dot_products():
    """A BF16 score tie or FP16 score overflow would move the first token's output."""
    import torch

    values = torch.tensor([[256.0, 256.0, 0.0, 0.0], [255.984375, 256.0, 0.0, 4.0]])
    identity = torch.eye(4)
    qk = identity.clone()
    qk[3, 3] = 0.0
    weights = {
        "attention.self.query.weight": qk,
        "attention.self.query.bias": torch.zeros(4),
        "attention.self.key.weight": qk,
        "attention.self.key.bias": torch.zeros(4),
        "attention.self.value.weight": identity,
        "attention.self.value.bias": torch.zeros(4),
        "attention.output.dense.weight": identity,
        "attention.output.dense.bias": torch.zeros(4),
    }
    query = values @ qk
    reference = (torch.softmax((query @ query.T) / 2.0, dim=-1) @ values).numpy()
    actual = _run_graph(
        lambda graph, tensor: graph.attention(tensor, "attention", graph.constant([[[0.0, 0.0]]])),
        values,
        weights,
    )
    np.testing.assert_allclose(actual, reference, atol=1e-6, rtol=1e-5)

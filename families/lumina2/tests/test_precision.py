# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest


@pytest.mark.trt
@pytest.mark.parametrize(("keys", "width", "masked"), [(16384, 512, False), (4352, 96, True)])
def test_attention_keeps_fp32_logits_and_softmax(keys, width, masked):
    import tensorrt as trt
    import torch

    from families.lumina2.graph import Graph

    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    graph = Graph(network)
    query = network.add_input("query", trt.float32, (1, 1, 1, width))
    key = network.add_input("key", trt.float32, (1, 1, keys, width))
    value = network.add_input("value", trt.float32, (1, 1, keys, width))
    mask = network.add_input("mask", trt.float32, (1, 1, 1, keys)) if masked else None
    graph.output(graph.attention(query, key, value, scale=width ** -0.5, mask=mask), "output")

    layers = [network.get_layer(index) for index in range(network.num_layers)]
    assert sum(layer.type == trt.LayerType.MATRIX_MULTIPLY for layer in layers) == 2
    assert sum(layer.type == trt.LayerType.SOFTMAX for layer in layers) == 1
    assert all(layer.get_output(0).dtype == trt.float32 for layer in layers)

    config = builder.create_builder_config()
    config.clear_flag(trt.BuilderFlag.TF32)
    plan = builder.build_serialized_network(network, config)
    assert plan is not None
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    assert engine is not None
    context = engine.create_execution_context()
    assert context is not None

    q = torch.full((1, 1, 1, width), 256.0, dtype=torch.float32, device="cuda")
    k = torch.zeros((1, 1, keys, width), dtype=q.dtype, device=q.device)
    k[..., -1, :] = 512.0
    v = torch.zeros_like(k)
    v[..., -1, :] = 3.5
    output = torch.empty_like(q)
    bindings = {"query": q, "key": k, "value": v, "output": output}
    if masked:
        bias = torch.zeros((1, 1, 1, keys), dtype=q.dtype, device=q.device)
        bias[..., -1] = -torch.inf
        k[..., -2, :] = 256.0
        v[..., -2, :] = 3.5
        v[..., -1, :] = 100.0
        bindings["mask"] = bias
    for name, tensor in bindings.items():
        assert context.set_tensor_address(name, tensor.data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.testing.assert_close(output, torch.full_like(output, 3.5))


@pytest.mark.trt
def test_bf16_graph_runs_products_in_bf16_and_statistics_in_fp32():
    import numpy as np
    import tensorrt as trt

    from families.lumina2.graph import Graph

    builder = trt.Builder(trt.Logger(trt.Logger.ERROR))
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    graph = Graph(network, "bf16")
    x = network.add_input("x", trt.float32, (1, 4, 2, 8))
    h = graph.linear(graph.reshape(x, (1, 4, 16)), np.ones((16, 16), np.float32))
    assert h.dtype == trt.bfloat16
    h = graph.rms(graph.reshape(h, (1, 4, 2, 8)), np.ones(8, np.float32), 1e-5)
    h = graph.rope(h, *(graph.constant(np.ones((1, 4, 1, 4), np.float32)) for _ in range(2)), interleaved=True)
    assert h.dtype == trt.bfloat16
    graph.output(graph.attention(h, h, h, scale=0.5), "y")

    layers = [network.get_layer(index) for index in range(network.num_layers)]
    products = [layer for layer in layers if layer.type == trt.LayerType.MATRIX_MULTIPLY]
    reductions = [layer for layer in layers if layer.type == trt.LayerType.REDUCE]
    assert len(products) == 3 and all(layer.get_output(0).dtype == trt.bfloat16 for layer in products)
    assert reductions and all(layer.get_output(0).dtype == trt.float32 for layer in reductions)
    assert network.get_output(0).dtype == trt.float32


def test_graph_rejects_unknown_precision():
    import tensorrt as trt

    from families.lumina2.graph import Graph

    builder = trt.Builder(trt.Logger(trt.Logger.ERROR))
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    with pytest.raises(ValueError, match="precision"):
        Graph(network, "fp16")

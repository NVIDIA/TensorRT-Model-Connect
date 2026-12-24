# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regression stimuli for the family graph's FP32 arithmetic."""

import pytest


def _run(values, make_output):
    import numpy as np
    import tensorrt as trt
    import torch

    from families.cohere_compass.graph import Graph

    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    flags = 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    network = builder.create_network(flags)
    graph = Graph(network, lambda _: np.ones((4,), dtype=np.float32))
    inputs = {
        name: network.add_input(name, trt.bfloat16, data.shape) for name, data in values.items()
    }
    graph.output("result", graph.fp32(make_output(graph, inputs)))
    options = builder.create_builder_config()
    options.clear_flag(trt.BuilderFlag.TF32)
    serialized = builder.build_serialized_network(network, options)
    assert serialized is not None
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(serialized)
    assert engine is not None
    context = engine.create_execution_context()
    assert context is not None
    for name, data in values.items():
        assert context.set_tensor_address(name, data.data_ptr())
    out = torch.empty(tuple(engine.get_tensor_shape("result")), device="cuda")
    assert context.set_tensor_address("result", out.data_ptr())
    stream = torch.cuda.current_stream()
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    return out


@pytest.mark.gpu
@pytest.mark.trt
def test_layer_norm_handles_square_overflow_and_constant_rows():
    import torch

    from families.cohere_compass.graph import layer_norm

    data = torch.tensor(
        [[1e20, -1e20, 1e20, -1e20], [1e20] * 4, [300, -300, 300, -300]],
        dtype=torch.bfloat16,
        device="cuda",
    )
    actual = _run(
        {"x": data}, lambda g, inputs: layer_norm(g, inputs["x"], "norm", 1e-5, bias=False)
    )
    expected = torch.nn.functional.layer_norm(data.double(), (4,)).bfloat16().float()
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=0)
    assert torch.isinf(data.float()[0].square()).all()
    assert torch.isinf(data.half()[2].square()).all()


@pytest.mark.gpu
@pytest.mark.trt
def test_attention_scores_do_not_overflow_fp16_before_softmax():
    import torch

    from families.cohere_compass.graph import attention

    query = torch.full((2, 1, 2), 300.0, dtype=torch.bfloat16, device="cuda")
    key = torch.tensor([[[300, 300]], [[-300, -300]]], dtype=query.dtype, device="cuda")
    value = torch.tensor([[[7, -2]], [[-1, 4]]], dtype=query.dtype, device="cuda")
    actual = _run(
        {"q": query, "k": key, "v": value},
        lambda g, x: attention(g, x["q"], x["k"], x["v"], 2),
    )
    torch.testing.assert_close(actual, value[0].float().expand_as(actual), atol=0, rtol=0)
    assert torch.isinf(query.half().transpose(0, 1) @ key.half().permute(1, 2, 0)).all()


@pytest.mark.gpu
@pytest.mark.trt
def test_projections_and_attention_products_run_bf16_gemms():
    import numpy as np
    import tensorrt as trt

    from families.cohere_compass.checkpoint import BF16
    from families.cohere_compass.graph import Graph, attention

    builder = trt.Builder(trt.Logger(trt.Logger.ERROR))
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    graph = Graph(network, lambda name: np.ones((4, 4) if name.endswith("weight") else 4, BF16))
    x = network.add_input("x", trt.bfloat16, (3, 4))
    heads = graph.reshape(graph.linear(x, "proj"), (0, 2, 2))
    graph.output("result", graph.fp32(attention(graph, heads, heads, heads, 2)))
    products = [
        network.get_layer(index)
        for index in range(network.num_layers)
        if network.get_layer(index).type == trt.LayerType.MATRIX_MULTIPLY
    ]
    assert len(products) == 3
    for layer in products:
        assert [layer.get_input(i).dtype for i in range(2)] == [trt.bfloat16] * 2

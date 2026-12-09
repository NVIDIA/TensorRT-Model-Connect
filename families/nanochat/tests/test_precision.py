# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest


@pytest.mark.gpu
@pytest.mark.trt
@pytest.mark.parametrize(
    ("operation", "values", "expected"),
    [
        ("rms", [[2e19, -2e19]], [[1.0, -1.0]]),
        ("mlp", [[2e19, -2e19]], [[4e28]]),
    ],
)
def test_large_inputs_do_not_overflow_during_squaring(operation, values, expected):
    import tensorrt as trt
    import torch
    from families.nanochat.graph import Graph

    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    graph = Graph(network)
    source = network.add_input("source", trt.float32, (1, 2))
    if operation == "rms":
        output = graph.rms_norm(source)
    else:
        output = graph.squared_relu_projection(source, graph.constant([[1e-10, 5e-10]]))
    output.name = "output"
    network.mark_output(output)
    settings = builder.create_builder_config()
    settings.builder_optimization_level = 3
    settings.clear_flag(trt.BuilderFlag.TF32)
    serialized = builder.build_serialized_network(network, settings)
    assert serialized is not None
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(serialized)
    context = engine.create_execution_context()
    vector = torch.tensor(values, dtype=torch.float32, device="cuda")
    destination = torch.empty((1, len(expected[0])), dtype=torch.float32, device="cuda")
    stream = torch.cuda.current_stream()
    assert context.set_tensor_address("source", vector.data_ptr())
    assert context.set_tensor_address("output", destination.data_ptr())
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    np.testing.assert_allclose(destination.cpu().numpy(), expected, rtol=1e-6)

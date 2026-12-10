# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest


@pytest.mark.gpu
@pytest.mark.trt
@pytest.mark.parametrize(
    ("operation", "dtype", "matrix", "values", "expected"),
    [
        pytest.param("rms", "float32", None, [[2e19, -2e19]], [[1.0, -1.0]], id="rms-overflow"),
        pytest.param(
            "mlp", "float32", [[1e-10, 5e-10]], [[2e19, -2e19]], [[4e28]], id="mlp-overflow"
        ),
        # The first square rounds to 1.2109375 in BF16 before the FP32 dot.
        pytest.param(
            "mlp", "bfloat16", [[1.0, -1.2109375]], [[1.1015625, 1.0]], [[0.0]], id="bf16-rounding"
        ),
        # The FP32 dot 1 + 2**-8 is halfway between 1.0 and 1.0078125.
        # The projection rounds to even before the residual addition.
        pytest.param(
            "mlp",
            "bfloat16",
            [[1.0, 0.00390625]],
            [[1.0, 1.0]],
            [[1.0]],
            id="bf16-projection-rounding",
        ),
        # Non-binary scaling changes BF16 square rounding above the guard threshold.
        pytest.param(
            "mlp",
            "bfloat16",
            [[1.0, 3.0]],
            [[2**29, 9 * 2**27]],
            [[130 * 2**55]],
            id="bf16-scale-rounding",
        ),
    ],
)
def test_squaring_and_projection_precision(operation, dtype, matrix, values, expected):
    import tensorrt as trt
    import torch
    from families.nanochat.graph import Graph

    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    graph = Graph(network)
    source = network.add_input("source", getattr(trt, dtype), (1, 2))
    if operation == "rms":
        output = graph.rms_norm(source)
    else:
        output = graph.squared_relu_projection(source, graph.constant(matrix))
    output = graph.fp32(output)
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
    vector = torch.tensor(values, dtype=getattr(torch, dtype), device="cuda")
    destination = torch.empty((1, len(expected[0])), dtype=torch.float32, device="cuda")
    stream = torch.cuda.current_stream()
    assert context.set_tensor_address("source", vector.data_ptr())
    assert context.set_tensor_address("output", destination.data_ptr())
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    np.testing.assert_allclose(destination.cpu().numpy(), expected, rtol=1e-6)

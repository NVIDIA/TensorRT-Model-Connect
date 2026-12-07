# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import ml_dtypes
import numpy as np
import pytest

pytestmark = pytest.mark.trt


def _execute(values, build):
    import tensorrt as trt
    import torch

    from families.ernie4_5_vl_moe.graph import Graph

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    graph = Graph(network)
    options = builder.create_builder_config()
    options.clear_flag(trt.BuilderFlag.TF32)
    tensor = network.add_input("source", trt.bfloat16, values.shape)
    result = build(graph, tensor)
    graph.output(result, "result")
    plan = builder.build_serialized_network(network, options)
    assert plan is not None
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    assert engine is not None
    context = engine.create_execution_context()
    assert context is not None
    source = torch.tensor(values, dtype=torch.bfloat16, device="cuda")
    output = torch.empty(
        tuple(result.shape),
        device="cuda",
        dtype=torch.float32 if result.dtype == trt.float32 else torch.bfloat16,
    )
    assert context.set_tensor_address("source", source.data_ptr())
    assert context.set_tensor_address("result", output.data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    return output.float().cpu().numpy()


def test_rms_norm_keeps_large_finite_bf16_values():
    values = np.array([[1e30, -1e30]], dtype=np.float32)
    gain = np.ones(2, dtype=ml_dtypes.bfloat16)
    actual = _execute(values, lambda graph, value: graph.rms_norm(value, gain, 1e-5))
    np.testing.assert_array_equal(actual, [[1.0, -1.0]])


def test_layer_norm_scales_before_centered_square():
    values = np.array([[1e30, -1e30], [1e30, 1e30]], dtype=np.float32)
    gain = np.ones(2, dtype=ml_dtypes.bfloat16)
    bias = np.zeros(2, dtype=ml_dtypes.bfloat16)
    actual = _execute(values, lambda graph, value: graph.layer_norm(value, gain, bias, 1e-6))
    np.testing.assert_array_equal(actual, [[1.0, -1.0], [0.0, 0.0]])


def test_projection_retains_fp32_accumulation():
    values = np.array([[256, 1]], dtype=np.float32)
    weight = np.ones((1, 2), dtype=ml_dtypes.bfloat16)
    actual = _execute(
        values,
        lambda graph, value: graph.projection(value, graph.constant(weight), transpose_rhs=True),
    )
    np.testing.assert_array_equal(actual, [[257.0]])

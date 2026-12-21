# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Probe the production FP32 precision boundaries with sensitive inputs."""

import numpy as np
import pytest


def execute_graph(inputs, expression, weights):
    import tensorrt as trt
    import torch

    from families.glpn.network import EncoderGraph

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    config = builder.create_builder_config()
    config.builder_optimization_level = 3
    config.clear_flag(trt.BuilderFlag.TF32)
    graph = EncoderGraph(network, weights)
    device_inputs = [torch.as_tensor(value, device="cuda", dtype=torch.float32) for value in inputs]
    tensors = [network.add_input(f"x{index}", trt.float32, tuple(value.shape))
               for index, value in enumerate(device_inputs)]
    result = expression(graph, *tensors)
    assert result.dtype == trt.float32
    result.name = "result"
    network.mark_output(result)
    plan = builder.build_serialized_network(network, config)
    assert plan is not None
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    assert engine is not None
    context = engine.create_execution_context()
    assert context is not None
    output = torch.empty(tuple(result.shape), dtype=torch.float32, device="cuda")
    for index, value in enumerate(device_inputs):
        assert context.set_tensor_address(f"x{index}", value.data_ptr())
    assert context.set_tensor_address("result", output.data_ptr())
    stream = torch.cuda.current_stream()
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    return output.cpu().numpy()


@pytest.mark.trt
def test_attention_score_product_exceeds_fp16_range():
    query = np.full((1, 1, 2, 64), 400.0, dtype=np.float32)
    key = np.zeros_like(query)
    key[:, :, 0, :] = 400
    value = np.broadcast_to(np.array([2, 9], dtype=np.float32).reshape(1, 1, 2, 1), query.shape).copy()
    actual = execute_graph(
        (query, key, value), lambda graph, q, k, v: graph.attention_context(q, k, v, 64), {}
    )
    # Applying the scale after a half-precision dot product leaves an infinite logit.
    assert (query.astype(np.float64) @ key.astype(np.float64).swapaxes(-2, -1)).max() > 65504
    np.testing.assert_array_equal(actual, np.full_like(query, 2))


@pytest.mark.trt
def test_attention_retains_sub_bf16_logit_difference():
    query = np.zeros((1, 1, 1, 64), dtype=np.float32)
    query[..., :2] = 1
    key = np.repeat(query, 2, axis=2)
    key[..., 1, 1] += 2 ** -7
    value = np.zeros_like(key)
    value[..., 1, :] = 100
    actual = execute_graph(
        (query, key, value), lambda graph, q, k, v: graph.attention_context(q, k, v, 64), {}
    )
    expected = np.full_like(query, 100 / (1 + np.exp(-2 ** -10)))
    np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=0)


@pytest.mark.trt
def test_layer_normalization_keeps_fp32_variance_and_reference_epsilon():
    source = np.array([[[640, 0, 0, 0], [0, 0.001, 0.002, 0.003]]], dtype=np.float32)
    weights = {"norm.weight": np.ones(4, dtype=np.float32), "norm.bias": np.zeros(4, dtype=np.float32)}
    actual = execute_graph((source,), lambda graph, x: graph.normalization(x, "norm"), weights)
    centered = source.astype(np.float64) - source.astype(np.float64).mean(axis=-1, keepdims=True)
    expected = centered / np.sqrt((centered * centered).mean(axis=-1, keepdims=True) + 1e-5)
    np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=0)

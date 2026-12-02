# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest


pytestmark = [pytest.mark.trt, pytest.mark.gpu]


def _run(graph_fn, values):
    import tensorrt as trt
    import torch

    from families.joyimage import trt_ops as ops

    graph = ops.create_graph(verbose=False, workspace_bytes=64 << 20, optimization_level=3)
    tensor = graph.network.add_input("x", ops.FP32, values.shape)
    tensor = ops.cast(graph, tensor, ops.BF16)
    result = ops.cast(graph, graph_fn(ops, graph, tensor), ops.FP32)
    result.name = "y"
    graph.network.mark_output(result)
    plan = ops.serialize(graph, "precision regression")
    logger = trt.Logger(trt.Logger.ERROR)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    assert engine is not None
    context = engine.create_execution_context()
    x = torch.from_numpy(values).cuda()
    y = torch.empty(tuple(engine.get_tensor_shape("y")), dtype=torch.float32, device="cuda")
    assert context.set_tensor_address("x", x.data_ptr())
    assert context.set_tensor_address("y", y.data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    return y.cpu().numpy()


def test_linear_retains_small_bias_residual():
    def graph_fn(ops, graph, x):
        weight = np.ones((1, 2), dtype=np.float32)
        return ops.linear(graph, x, weight, np.array([-256.0], dtype=np.float32))

    # Narrowing the GEMM output before its bias converts 257 to 256 and returns 0.
    actual = _run(graph_fn, np.array([[256.0, 1.0]], dtype=np.float32))
    np.testing.assert_array_equal(actual, [[1.0]])


def test_convolution_retains_small_bias_residual():
    def graph_fn(ops, graph, x):
        weight = np.ones((1, 2, 1, 1), dtype=np.float32)
        return ops.conv2d(graph, x, weight, np.array([-256.0], dtype=np.float32))

    actual = _run(graph_fn, np.array([[[[256.0]], [[1.0]]]], dtype=np.float32))
    np.testing.assert_array_equal(actual, [[[[1.0]]]])


def test_activations_round_only_after_the_function():
    import torch
    from torch.nn import functional as fn

    x = np.array([[-3, -2.5, -2, -1.5, -0.24, 0.8, 1.75, 4]], dtype=np.float32)
    bf16 = torch.from_numpy(x).bfloat16()
    for op, reference in (
        ("gelu_tanh", fn.gelu(bf16, approximate="tanh")),
        ("silu", fn.silu(bf16)),
    ):
        actual = _run(lambda ops, graph, t: getattr(ops, op)(graph, t), x)
        np.testing.assert_array_equal(actual, reference.float().numpy())


def test_rms_norm_bounds_the_square_before_reduction():
    actual = _run(
        lambda ops, graph, x: ops.rms_norm(graph, x, np.ones(2, dtype=np.float32), 1e-6),
        np.array([[1e20, -1e20], [0, 0]], dtype=np.float32),
    )
    np.testing.assert_array_equal(actual, [[1, -1], [0, 0]])


def test_layer_norm_bounds_the_variance_before_reduction():
    actual = _run(
        lambda ops, graph, x: ops.layer_norm(graph, x, 1e-6),
        np.array([[1e20, -1e20], [0, 0]], dtype=np.float32),
    )
    np.testing.assert_array_equal(actual, [[1, -1], [0, 0]])


def test_wan_channel_norm_bounds_large_bf16_values():
    from families.joyimage.vae import _norm

    actual = _run(
        lambda _, graph, x: _norm(graph, x, {"norm.gamma": np.ones(2, dtype=np.float32)}, "norm"),
        np.array([[[[1e20]], [[-1e20]]]], dtype=np.float32),
    )
    np.testing.assert_array_equal(actual, [[[[1]], [[-1]]]])


def test_wan_attention_keeps_both_matmuls_and_softmax_wide():
    import tensorrt as trt

    from families.joyimage.vae import spatial_attention

    def graph_fn(ops, graph, value):
        zero = ops.cast(
            graph, ops.constant(graph, np.zeros((1, 1, 1, 384), dtype=np.float32)), ops.BF16
        )
        key = ops.mul_scalar(graph, value, 0.0)
        result = spatial_attention(graph, zero, key, value)
        reducers = [
            graph.network.get_layer(i)
            for i in range(graph.network.num_layers)
            if graph.network.get_layer(i).type
            in (trt.LayerType.MATRIX_MULTIPLY, trt.LayerType.SOFTMAX)
        ]
        assert len(reducers) == 3
        assert all(layer.get_output(0).dtype == ops.FP32 for layer in reducers)
        return result

    values = np.ones((1, 1, 16384, 384), dtype=np.float32)
    values[:, :, :8192, :] *= -1
    values[:, :, 8191, :] = 63
    actual = _run(graph_fn, values)
    np.testing.assert_array_equal(actual, np.full((1, 1, 1, 384), 64 / 16384))

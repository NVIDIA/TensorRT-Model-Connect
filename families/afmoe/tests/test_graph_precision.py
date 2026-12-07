# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regression cases for precision at the AFMoE router/FFN boundary."""

import numpy as np
import pytest


pytestmark = [pytest.mark.gpu, pytest.mark.trt]


def _evaluate(name, shape, dtype, inputs, build_output):
    import tensorrt as trt
    import torch

    from families.afmoe.graph import _Graph

    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    flags = 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    network = builder.create_network(flags)
    graph = _Graph(network, trt.bfloat16)
    operand = network.add_input(name, dtype(trt), shape)
    output = build_output(graph, operand)
    output.name = "result"
    network.mark_output(output)
    plan = builder.build_serialized_network(network, builder.create_builder_config())
    assert plan is not None
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    assert engine is not None
    execution = engine.create_execution_context()
    tensor = inputs(torch)
    result = torch.empty(tuple(output.shape), device="cuda", dtype=torch.float32)
    assert execution.set_tensor_address(name, tensor.data_ptr())
    assert execution.set_tensor_address("result", result.data_ptr())
    assert execution.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    return result.cpu().numpy()


def test_router_uses_bias_for_selection_and_fp32_epsilon_for_weights():
    from families.afmoe.graph import _routing_weights

    bias = np.array([0, 2, 0], dtype=np.float32)
    scores = np.float32(1) / (np.float32(1) + np.exp(np.float32(80)))
    expected_weight = np.float32(2.826) * scores / (scores + np.float32(1e-20))
    actual = _evaluate(
        "logits",
        (1, 3),
        lambda trt: trt.bfloat16,
        lambda torch: torch.tensor([[8, -80, 4]], dtype=torch.bfloat16, device="cuda"),
        lambda g, x: _routing_weights(g, x, bias, 1, 2.826),
    )
    np.testing.assert_allclose(actual[:, 0, 0], [0, expected_weight, 0], rtol=2e-5, atol=0)


def test_expert_reduction_keeps_small_residual_and_ignores_inactive_infinity():
    from families.afmoe.graph import _weighted_expert_sum

    def reduce(graph, output):
        weights = graph.const(np.array([0.5, 0.5, 0.5, 0], dtype=np.float32).reshape(4, 1, 1))
        return _weighted_expert_sum(graph, output, weights)

    actual = _evaluate(
        "experts",
        (4, 1, 1),
        lambda trt: trt.bfloat16,
        lambda torch: torch.tensor(
            [[[1024]], [[1]], [[-1024]], [[float("inf")]]], dtype=torch.bfloat16, device="cuda"
        ),
        reduce,
    )
    np.testing.assert_array_equal(actual, [[0.5]])


def test_linear_accumulates_native_weights_in_fp32():
    import ml_dtypes
    import tensorrt as trt

    def project(graph, operand):
        weights = np.array([[1, 1, 1]], dtype=ml_dtypes.bfloat16)
        result = graph.linear(operand, weights)
        layers = (graph.net.get_layer(index) for index in range(graph.net.num_layers))
        gemm = next(layer for layer in layers if layer.type == trt.LayerType.MATRIX_MULTIPLY)
        assert all(gemm.get_input(index).dtype == trt.float32 for index in range(2))
        return graph.cast(result, trt.float32)

    actual = _evaluate(
        "projection",
        (1, 3),
        lambda trt: trt.bfloat16,
        lambda torch: torch.tensor([[1024, 1, -1024]], dtype=torch.bfloat16, device="cuda"),
        project,
    )
    np.testing.assert_array_equal(actual, [[1]])


def test_rms_norm_does_not_square_large_bfloat16_values():
    import ml_dtypes
    import tensorrt as trt

    def normalize(graph, operand):
        gamma = np.ones(2, dtype=ml_dtypes.bfloat16)
        return graph.cast(graph.rms_norm(operand, gamma, 1e-5, axis=1), trt.float32)

    actual = _evaluate(
        "activations",
        (1, 2),
        lambda trt: trt.bfloat16,
        lambda torch: torch.tensor([[2.0**100, 0.0]], dtype=torch.bfloat16, device="cuda"),
        normalize,
    )
    np.testing.assert_array_equal(actual, [[1.4140625, 0.0]])


@pytest.mark.parametrize("rows,start", [(3, 3), (1, 6)], ids=["prefill-chunk", "decode"])
def test_attention_window_excludes_exactly_the_outside_keys(rows, start):
    import ml_dtypes
    import tensorrt as trt

    from families.afmoe.graph import _sliding_window_mask

    cache_length = 8
    positions = np.arange(start, start + rows, dtype=np.int32)
    key_positions = np.concatenate([np.arange(cache_length), positions])
    causal = np.array(
        [
            [
                key < start if j < cache_length else key <= query
                for j, key in enumerate(key_positions)
            ]
            for query in positions
        ]
    )
    additive = np.where(causal, 0.0, -1e4).astype(ml_dtypes.bfloat16)
    values = key_positions.astype(ml_dtypes.bfloat16).reshape(-1, 1)

    def attend(window):
        def build(graph, operand):
            masked = _sliding_window_mask(
                graph, graph.const(additive), operand, cache_length, window
            )
            probabilities = graph.net.add_softmax(graph.cast(masked, trt.float32))
            probabilities.axes = 1 << 1
            return graph.net.add_matrix_multiply(
                probabilities.get_output(0),
                trt.MatrixOperation.NONE,
                graph.cast(graph.const(values), trt.float32),
                trt.MatrixOperation.NONE,
            ).get_output(0)

        return _evaluate(
            "position_id",
            (rows,),
            lambda trt: trt.int32,
            lambda torch: torch.tensor(positions, dtype=torch.int32, device="cuda"),
            build,
        )

    expected = (positions.astype(np.float32) - 1).reshape(-1, 1)
    np.testing.assert_allclose(attend(3), expected, atol=1e-6, rtol=0)
    assert np.all(np.abs(attend(2) - expected) > 0.4)
    assert np.all(np.abs(attend(4) - expected) > 0.4)

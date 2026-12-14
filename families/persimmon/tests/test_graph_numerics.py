# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the typed TensorRT arithmetic under adversarial BF16 inputs."""

import numpy as np
import pytest

pytestmark = [pytest.mark.trt, pytest.mark.gpu]


def execute(values, output_shape, function):
    import tensorrt as trt
    import torch

    from families.persimmon.graph import Graph

    graph = Graph()
    tensors = [
        torch.as_tensor(value, device="cuda", dtype=torch.bfloat16).contiguous() for value in values
    ]
    nodes = [
        graph.net.add_input(f"x{index}", trt.bfloat16, tuple(tensor.shape))
        for index, tensor in enumerate(tensors)
    ]
    graph.output(function(graph, *nodes), "y")
    plan = graph.builder.build_serialized_network(graph.net, graph.config)
    assert plan is not None
    runtime = trt.Runtime(graph.logger)
    engine = runtime.deserialize_cuda_engine(plan)
    assert engine is not None
    context = engine.create_execution_context()
    result = torch.empty(output_shape, device="cuda", dtype=torch.float32)
    for index, tensor in enumerate(tensors):
        assert context.set_tensor_address(f"x{index}", tensor.data_ptr())
    assert context.set_tensor_address("y", result.data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    return result.cpu().numpy()


def test_layer_norm_does_not_overflow_the_variance_or_erase_epsilon():
    # The naive FP32 variance overflows on this input.
    value = np.float32(2.0**125)
    result = execute(
        [[[value, value, value, -value], [value, value, value, value], [0, 0, 0, 0]]],
        (3, 4),
        lambda graph, x: graph.layer_norm(
            x, graph.const(np.ones((1, 4), np.float32)), graph.scalar(0.25, 2), 1e-5
        ),
    )
    expected = [[0.25 + 1 / np.sqrt(3)] * 3 + [0.25 - np.sqrt(3)], [0.25] * 4, [0.25] * 4]
    np.testing.assert_allclose(result, expected, atol=2e-6, rtol=2e-6)


def test_squared_relu_keeps_bits_past_bfloat16_precision():
    result = execute([[[258, -1000, 2]]], (1, 3), lambda graph, x: graph.squared_relu(x))
    # BF16 rounds 258 squared to 66560. FP16 overflows on this product.
    np.testing.assert_array_equal(result, [[66564, 0, 4]])


def test_attention_probability_is_not_rounded_before_the_value_reduction():
    import tensorrt as trt

    values = [[[2.0], [4.0], [16.0], [2.0**20]]]
    result = execute(
        [[[[1.0]]], [[[0.0], [0.0], [0.0], [0.0]]], values],
        (1, 1, 1),
        lambda graph, q, k, v: graph.attention(
            q,
            k,
            v,
            graph.elt(
                graph.const(np.array([[[1, 1, 1, 0]]], np.int32)),
                graph.const(np.zeros((1, 1, 1), np.int32)),
                trt.ElementWiseOperation.GREATER,
            ),
            1,
        ),
    )
    # Rounding 1/3 to BF16 before the value matmul yields 7.34765625.
    np.testing.assert_allclose(result, [[[22.0 / 3.0]]], rtol=2e-6)


def test_output_head_uses_fp32_before_argmax():
    import tensorrt as trt

    from families.persimmon.checkpoint import BF16

    weights = {"head.weight": np.array([[256, 1], [256, 2]], dtype=BF16)}
    logits = execute(
        [[[1, 0.125]]],
        (1, 2),
        lambda graph, x: graph.affine(x, weights, "head", dtype=trt.float32, bias=False),
    )
    # A BF16 projection turns both logits into 256 and silently changes argmax.
    np.testing.assert_array_equal(logits, [[256.125, 256.25]])
    assert int(logits.argmax()) == 1


def test_attention_preserves_fp32_probabilities_at_premerge_profile_size():
    from families.persimmon.graph import PREFILL_ROWS

    heads, head_width, capacity = 64, 64, 256
    total_keys = PREFILL_ROWS + capacity
    # The last key is masked. An equal-logit softmax must produce 1/383
    # for the other keys, which is inexact in both FP16 and BF16.
    keys = np.zeros((heads, total_keys, head_width), dtype=np.float32)
    queries = np.zeros((heads, PREFILL_ROWS, head_width), dtype=np.float32)
    values = np.zeros_like(keys)
    values[:, 0, :] = 256.0
    values[:, -1, :] = 2.0**20
    mask = np.ones((1, PREFILL_ROWS, total_keys), dtype=np.bool_)
    mask[:, :, -1] = False
    output = execute(
        [queries, keys, values],
        (heads, PREFILL_ROWS, head_width),
        lambda graph, q, k, v: graph.attention(q, k, v, graph.const(mask), head_width),
    )
    expected = 256.0 / (total_keys - 1)
    np.testing.assert_allclose(output, expected, rtol=2e-6, atol=0)


def test_dynamic_profile_accepts_valid_shapes():
    import tensorrt as trt

    from families.persimmon.graph import Graph

    graph = Graph()
    tensor = graph.input("hidden", trt.bfloat16, (-1, 64), (1, 64), (32, 64), (128, 64))
    assert tuple(tensor.shape) == (-1, 64)
    assert [tuple(shape) for shape in graph.profile.get_shape("hidden")] == [
        (1, 64),
        (32, 64),
        (128, 64),
    ]

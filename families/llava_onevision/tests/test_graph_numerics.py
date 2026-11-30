# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stress arithmetic that can overflow or lose small values in FP16."""

import pytest

pytestmark = [pytest.mark.trt, pytest.mark.gpu]


def _execute(values, output_shape, operation):
    import tensorrt as trt
    import torch

    from families.llava_onevision.graph import _Graph

    graph = _Graph(verbose=False)
    tensors = [
        torch.tensor(value, dtype=torch.float16, device="cuda").contiguous() for value in values
    ]
    nodes = [
        graph.network.add_input(f"x{index}", trt.float16, tuple(tensor.shape))
        for index, tensor in enumerate(tensors)
    ]
    graph.output(operation(graph, *nodes), "y", trt.float32)
    graph.config.builder_optimization_level = 1
    engine_data = graph.builder.build_serialized_network(graph.network, graph.config)
    assert engine_data is not None
    runtime = trt.Runtime(graph.logger)
    engine = runtime.deserialize_cuda_engine(engine_data)
    context = engine.create_execution_context()
    result = torch.empty(output_shape, device="cuda", dtype=torch.float32)
    for index, tensor in enumerate(tensors):
        assert context.set_tensor_address(f"x{index}", tensor.data_ptr())
    assert context.set_tensor_address("y", result.data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    return result.cpu().numpy()


def test_swiglu_keeps_large_products_and_small_negative_tail():
    import numpy as np

    result = _execute(
        [[[300., -18.]], [[300., 1000.]]], (1, 2),
        lambda graph, gate, up: graph.swiglu(gate, up),
    )
    # Half multiplication overflows on the first element and the half sigmoid
    # can round to zero before multiplication on the second element.
    np.testing.assert_allclose(result, [[90000., -18000. / (1 + np.exp(18.))]], rtol=2e-6)


def test_attention_retains_probability_below_fp16_minimum():
    import numpy as np

    result = _execute(
        [[[[1.]]], [[[0.], [-18.]]], [[[0.], [65504.]]]], (1, 1, 1),
        lambda graph, query, key, value: graph.attention(query, key, value, 1),
    )
    # The second attention probability rounds to zero in half before the weighted sum.
    np.testing.assert_allclose(result, [[[65504. / (1 + np.exp(18.))]]], rtol=2e-6)


def test_qwen2_logits_can_exceed_half_range():
    import numpy as np
    import tensorrt as trt

    weights = {"head.weight": np.asarray([[10000.] * 8, [0.5] * 8], dtype=np.float16)}
    result = _execute(
        [[[1.] * 8]], (1, 2),
        lambda graph, x: graph.linear(graph.cast(x, trt.float32), weights, "head"),
    )
    np.testing.assert_allclose(result, [[80000., 4.]], rtol=2e-6)

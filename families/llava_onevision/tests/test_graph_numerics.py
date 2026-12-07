# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stress arithmetic that can overflow or lose small values in FP16."""

import pytest

pytestmark = [pytest.mark.trt, pytest.mark.gpu]


def _execute(values, output_shape, operation, *, fp32_input=False):
    import tensorrt as trt
    import torch

    from families.llava_onevision.graph import _Graph

    graph = _Graph(verbose=False)
    torch_dtype = torch.float32 if fp32_input else torch.float16
    trt_dtype = trt.float32 if fp32_input else trt.float16
    tensors = [
        torch.tensor(value, dtype=torch_dtype, device="cuda").contiguous() for value in values
    ]
    nodes = [
        graph.network.add_input(f"x{index}", trt_dtype, tuple(tensor.shape))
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
        lambda graph, x: graph.linear(graph.cast(x, trt.float32), weights, "head", fp32=True),
    )
    np.testing.assert_allclose(result, [[80000., 4.]], rtol=2e-6)


def test_patch_embedding_keeps_normalized_pixels_in_fp32():
    import numpy as np

    data = np.float32(0.5 + 2**-13)
    weights = np.full((1, 1, 1, 1), 16, dtype=np.float16)
    bias = np.zeros(1, dtype=np.float16)
    result = _execute(
        [[[[[float(data)]]]]], (1, 1, 1, 1),
        lambda graph, x: graph.patch_embedding(x, weights, bias, 1),
        fp32_input=True,
    )
    # Rounding this input to FP16 before the projection produces exactly 8.
    np.testing.assert_array_equal(result, [[[[8.001953125]]]])


@pytest.mark.parametrize("norm", ["layer_norm", "rms_norm"])
def test_fp32_projection_keeps_norm_output_precision(norm):
    import numpy as np
    import tensorrt as trt

    source = np.asarray([[1., 2., 4.]], dtype=np.float32)
    epsilon = 1e-6
    weights = {
        "norm.weight": np.ones(3, dtype=np.float16),
        "norm.bias": np.zeros(3, dtype=np.float16),
        "projection.weight": np.eye(3, dtype=np.float16),
    }
    values = source - source.mean() if norm == "layer_norm" else source
    expected = values / np.sqrt(np.mean(values * values) + epsilon)

    def projection(graph, x):
        normalized = getattr(graph, norm)(x, weights, "norm", epsilon, trt.float32)
        return graph.linear(normalized, weights, "projection", fp32=True)

    output = _execute([source.tolist()], source.shape, projection, fp32_input=True)
    rounded = expected.astype(np.float16).astype(np.float32)
    assert np.max(np.abs(rounded - expected)) > 1e-4
    np.testing.assert_allclose(output, expected, rtol=1e-6, atol=1e-6)


def test_half_projection_adds_bias_in_fp32():
    import numpy as np

    weights = {
        "projection.weight": np.asarray([[3000., 3000.]], dtype=np.float16),
        "projection.bias": np.asarray([0.5], dtype=np.float16),
    }
    result = _execute(
        [[[1., 1.]]], (1, 1),
        lambda graph, x: graph.linear(x, weights, "projection", bias=True),
        fp32_input=True,
    )
    # The FP16 GEMM gives exactly 6000; 6000.5 has no FP16 value, so the bias is added in FP32.
    np.testing.assert_array_equal(result, [[6000.5]])


def test_projection_is_fp16_gemm_by_default():
    import numpy as np

    weights = {"projection.weight": np.ones((1, 1), dtype=np.float16)}
    data = 1. + 2**-13
    run = [
        _execute([[[data]]], (1, 1), lambda graph, x: graph.linear(x, weights, "projection", fp32=fp32),
                 fp32_input=True)
        for fp32 in (False, True)
    ]
    # The FP16 GEMM rounds the input to 1.0; the FP32 GEMM keeps it.
    np.testing.assert_array_equal(run[0], [[1.]])
    np.testing.assert_array_equal(run[1], [[np.float32(data)]])

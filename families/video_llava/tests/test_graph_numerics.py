# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Precision regression tests for the strongly typed Video-LLaVA TensorRT graph."""

from __future__ import annotations

import pytest

pytestmark = [pytest.mark.trt, pytest.mark.gpu]


def _execute(values, output_shape, operation, *, dtype="bf16"):
    import tensorrt as trt
    import torch

    from families.video_llava.graph import _Graph

    graph = _Graph(verbose=False)
    torch_dtype = torch.float32 if dtype == "fp32" else torch.bfloat16
    trt_dtype = trt.float32 if dtype == "fp32" else trt.bfloat16
    tensors = [
        torch.tensor(value, dtype=torch_dtype, device="cuda").contiguous() for value in values
    ]
    nodes = [
        graph.network.add_input(f"x{idx}", trt_dtype, tuple(tensor.shape))
        for idx, tensor in enumerate(tensors)
    ]
    graph.output(operation(graph, *nodes), "y", trt.float32)
    graph.config.builder_optimization_level = 1
    engine_data = graph.builder.build_serialized_network(graph.network, graph.config)
    assert engine_data is not None
    runtime = trt.Runtime(graph.logger)
    engine = runtime.deserialize_cuda_engine(engine_data)
    context = engine.create_execution_context()
    result = torch.empty(output_shape, device="cuda", dtype=torch.float32)
    for idx, tensor in enumerate(tensors):
        assert context.set_tensor_address(f"x{idx}", tensor.data_ptr())
    assert context.set_tensor_address("y", result.data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    return result.cpu().numpy()


def test_rms_norm_rescales_bf16_rows_whose_square_overflows_fp32():
    import numpy as np
    import tensorrt as trt
    import torch

    from families.video_llava.checkpoint import BF16

    gamma = np.array([1.5, 0.828125, 1.125, 0.125], dtype=BF16)
    row = [[1e30, -2e30, 3e30, 1e30], [1.0, 1.25, -0.75, 0.25]]
    result = _execute(
        [row],
        (2, 4),
        lambda g, x: g.rms_norm(x, gamma, 1e-5, trt.float32),
        dtype="bf16",
    )
    # Naive FP32 squaring overflows on the first row.
    x_bf16 = torch.tensor(row, dtype=torch.bfloat16)
    assert not torch.isfinite(x_bf16[0].float().square()).all()
    xd = x_bf16.double()
    expected = (
        xd
        * torch.rsqrt(xd.square().mean(dim=1, keepdim=True) + 1e-5)
        * torch.tensor(gamma.astype(np.float32)).double()
    ).numpy()
    np.testing.assert_allclose(result, expected, rtol=1e-5, atol=1e-6)


def test_layer_norm_rescales_bf16_rows_before_centering_and_handles_constant_rows():
    import numpy as np
    import tensorrt as trt
    import torch

    from families.video_llava.checkpoint import BF16

    gamma = np.array([1.0, 0.5, 1.25, 0.75], dtype=BF16)
    beta = np.array([0.125, -0.25, 0.5, 0.0], dtype=BF16)
    a = float(np.float32(1.75 * (2.0**127)))
    rows = [
        [a, a, -a, a],
        [a, a, a, a],
        [1e30, -3e30, 2e30, 0.0],
        [2.0, 4.0, 6.0, 8.0],
    ]
    result = _execute(
        [rows],
        (4, 4),
        lambda g, x: g.layer_norm(x, gamma, beta, 1e-5, trt.float32),
        dtype="bf16",
    )
    x_bf16 = torch.tensor(rows, dtype=torch.bfloat16)
    # Row 0 overflows FP32 during centering (-a - a/2 = -1.5*a > FLT_MAX).
    assert not torch.isfinite(x_bf16[0].float() - x_bf16[0].float().mean()).all()
    # Row 2 overflows FP32 during squaring.
    assert not torch.isfinite((x_bf16[2].float() - x_bf16[2].float().mean()).square()).all()
    xd = x_bf16.double()
    centered = xd - xd.mean(dim=1, keepdim=True)
    var = centered.square().mean(dim=1, keepdim=True)
    expected = (
        centered * torch.rsqrt(var + 1e-5) * torch.tensor(gamma.astype(np.float32)).double()
        + torch.tensor(beta.astype(np.float32)).double()
    ).numpy()
    np.testing.assert_allclose(result, expected, rtol=1e-5, atol=1e-6)
    # Constant huge row returns exact beta.
    np.testing.assert_allclose(result[1], beta.astype(np.float32), rtol=0, atol=1e-6)


def test_attention_retains_small_probability_in_fp32():
    import numpy as np

    result = _execute(
        [[[[1.0]]], [[[0.0], [-18.0]]], [[[0.0], [65504.0]]]],
        (1, 1, 1),
        lambda g, q, k, v: g.attention(q, k, v, 1),
        dtype="fp32",
    )
    np.testing.assert_allclose(result, [[[65504.0 / (1.0 + np.exp(18.0))]]], rtol=2e-6)


def test_quick_gelu_and_swiglu_preserve_fp32_tails():
    import numpy as np

    qg = _execute([[[-10.0, 0.5, 10.0]]], (1, 3), lambda g, x: g.quick_gelu(x), dtype="fp32")
    x = np.array([[-10.0, 0.5, 10.0]], dtype=np.float64)
    np.testing.assert_allclose(qg, x / (1.0 + np.exp(-1.702 * x)), rtol=2e-6, atol=1e-7)

    sw = _execute(
        [[[300.0, -18.0]], [[300.0, 1000.0]]],
        (1, 2),
        lambda g, gate, up: g.swiglu(gate, up),
        dtype="fp32",
    )
    np.testing.assert_allclose(sw, [[90000.0, -18000.0 / (1.0 + np.exp(18.0))]], rtol=2e-6)


def test_patch_embedding_keeps_normalized_pixels_in_fp32():
    import numpy as np

    from families.video_llava.checkpoint import BF16

    data = np.float32(0.5 + 2**-13)
    kernel = np.full((1, 1, 1, 1), 16.0, dtype=BF16)
    result = _execute(
        [[[[[float(data)]]]]],
        (1, 1, 1, 1),
        lambda g, x: g.patch_embedding(x, kernel, 1),
        dtype="fp32",
    )
    # Rounding data to BF16 before conv would produce 8.0 instead of 8.001953125.
    np.testing.assert_array_equal(result, [[[[8.001953125]]]])


def test_lm_head_linear_fp32_preserves_mantissa_beyond_bf16():
    import numpy as np

    from families.video_llava.checkpoint import BF16

    weight = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=BF16)
    result = _execute(
        [[[100.0, 0.125]]],
        (1, 2),
        lambda g, x: g.linear_fp32(x, weight),
        dtype="fp32",
    )
    # BF16 rounding of 100.125 would snap to 100.0; FP32 logits keep 100.125 and 99.875.
    np.testing.assert_array_equal(result, [[100.125, 99.875]])


def test_vision_linear_fp16_gemm_has_an_fp32_result_and_fp32_bias():
    import numpy as np

    from families.video_llava.checkpoint import BF16

    weight = np.array([[1.0, 2.0], [0.5, -1.0]], dtype=BF16)
    bias = np.array([1000.0, 0.25], dtype=BF16)
    result = _execute(
        [[[3.0, 0.125]]],
        (1, 1, 2),
        lambda g, x: g.linear_fp16(x, weight, bias),
        dtype="fp32",
    )
    # An FP16 result would round 1003.25 to 1003.0; the GEMM output is cast to FP32 before the bias.
    np.testing.assert_array_equal(result, [[[1003.25, 1.625]]])


def test_vision_linear_fp16_rejects_weights_outside_fp16():
    import numpy as np
    import tensorrt as trt

    from families.video_llava.checkpoint import BF16
    from families.video_llava.graph import _Graph

    graph = _Graph(verbose=False)
    x = graph.network.add_input("x", trt.float32, (1, 2))
    with pytest.raises(ValueError, match="FP16"):
        graph.linear_fp16(x, np.array([[70000.0, 1.0]], dtype=BF16))

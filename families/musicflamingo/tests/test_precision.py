# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Isolated TensorRT tests of the reduced-precision graph boundaries."""

import numpy as np
import pytest

pytestmark = [pytest.mark.gpu, pytest.mark.trt]


def _run(build, values, precision, expected_shape):
    import tensorrt as trt
    import torch

    from families.musicflamingo.graph import _Graph

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    config = builder.create_builder_config()
    config.clear_flag(trt.BuilderFlag.TF32)
    graph = _Graph(network, precision)
    source = network.add_input("x", graph.dtype, tuple(values.shape))
    output = graph.cast(build(graph, source), trt.float32)
    output.name = "y"
    network.mark_output(output)
    plan = builder.build_serialized_network(network, config)
    assert plan is not None
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    x = values.to(device="cuda", dtype={"fp16": torch.float16, "bf16": torch.bfloat16}[precision])
    y = torch.empty(expected_shape, dtype=torch.float32, device="cuda")
    assert tuple(context.get_tensor_shape("y")) == tuple(y.shape)
    assert context.set_tensor_address("x", x.data_ptr())
    assert context.set_tensor_address("y", y.data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    return y.cpu()


def test_bf16_rmsnorm_keeps_finite_large_activations():
    import torch

    # The old x*x/mean in FP32 overflows for a finite BF16 activation and yields zeros.
    x = torch.tensor([[1e30, -1e30, 1e30, -1e30], [1e-5, -1e-5, 1e-5, -1e-5]])
    actual = _run(lambda g, value: g.rms_norm(value, np.ones(4), 1e-5), x, "bf16", x.shape)
    q = x.bfloat16().double()
    expected = (q * torch.rsqrt(q.square().mean(dim=1, keepdim=True) + 1e-5)).bfloat16().float()
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_mask_replaces_overflowed_excluded_scores():
    import tensorrt as trt
    import torch

    def compute(g, value):
        # A dot product at a padded key position has overflowed FP32. Adding
        # the old negative-infinity bias makes this position NaN.
        score = g.cast(value, trt.float32)
        score = g.mul(score, g.scalar(1e20, score))
        return g.mask_scores(score, g.int_const([[1, 0]]))

    x = torch.tensor([[1., 1e30]])
    actual = _run(compute, x, "bf16", x.shape)
    torch.testing.assert_close(actual, torch.tensor([[1e20, -float("inf")]]))


def test_fp16_down_projection_retains_finite_result_after_large_swiglu():
    import torch

    def compute(g, value):
        return g.mlp_down(value, value, np.array([[1 / 1024]], dtype=np.float32), value)

    # The old product is 90,000 before narrowing, overflowing FP16. The down
    # projection and residual result fit after the FP32 product.
    x = torch.tensor([[300.]])
    actual = _run(compute, x, "fp16", x.shape)
    assert actual.item() == (x + x.square() / 1024).half().item()


def test_fp16_logits_are_accumulated_into_float32():
    import torch

    x = torch.tensor([[60000.]])
    w = np.array([[2.0]], dtype=np.float32)
    actual = _run(lambda g, value: g.logits(value, w), x, "fp16", x.shape)
    assert actual.item() == 120000.0


def test_projection_bias_cancels_before_narrowing():
    import torch

    x = torch.tensor([[40000.]])
    weight = np.array([[2.0]], dtype=np.float32)
    bias = np.array([-40000.0], dtype=np.float32)
    actual = _run(lambda g, value: g.linear(value, weight, bias), x, "fp16", x.shape)
    assert actual.item() == 40000.0


def test_bf16_layer_norm_remains_finite_at_the_weight_dtype_scale():
    import torch

    x = torch.tensor([[1e30, -1e30, 1e30, -1e30], [1e30, 1e30, 1e30, 1e30],
                      [1e-4, -1e-4, 1e-4, -1e-4]])
    shift = np.array([0., 0.25, -0.25, 0.5], dtype=np.float32)
    actual = _run(lambda g, value: g.layer_norm(value, np.ones(4), shift), x, "bf16", x.shape)
    q = x.bfloat16().double()
    centered = q - q.mean(dim=1, keepdim=True)
    expected = (centered * torch.rsqrt(centered.square().mean(dim=1, keepdim=True) + 1e-5)
                + torch.from_numpy(shift)).bfloat16().float()
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_bf16_query_scale_rounds_once():
    import torch

    # Quantizing 1/sqrt(128) first yields a different BF16 result for this row.
    x = torch.tensor([[1.046875]])
    actual = _run(lambda g, value: g.scale_query(value, 128 ** -0.5), x, "bf16", x.shape)
    assert actual.item() == float((x * (128 ** -0.5)).bfloat16().item())


def test_attention_scales_before_float32_score_can_overflow():
    import torch

    def compute(graph, query):
        # Equal keys give equal probabilities when the scaled score is finite.
        # Computing 2e19 * 2e19 before scaling instead produces two +infs.
        keys = graph.network.add_concatenation([query, query])
        keys.axis = 0
        values = graph.const([[0.0], [1.0]])
        return graph.attention(query, keys.get_output(0), values, 0.125, graph.int_const([[1, 1]]))

    x = torch.tensor([[2e19]])
    actual = _run(compute, x, "bf16", (1, 1))
    assert actual.item() == 0.5


def test_rotary_cancellation_keeps_reference_bf16_rounding():
    import torch

    # The old float32 products put the third sum exactly on a BF16 midpoint.
    # The original float64 sum must round up. The other rows exercise cancellation.
    rows = [
        (2.015625, 0.94921875, 0.4258497357368469, -0.904793918132782),
        (-0.423828125, -1.3046875, -0.9510700106620789, 0.3089754283428192),
        (-0.91015625, -1.1796875, 0.4299052655696869, -0.9028739929199219),
    ]
    x, y, cos, sin = (torch.tensor(values).reshape(-1, 1) for values in zip(*rows, strict=True))
    expected = (x.double() * cos.double() + y.double() * sin.double()).bfloat16().float()
    old = (x * cos + y * sin).bfloat16().float()
    assert torch.all(old != expected)

    def compute(graph, value):
        return graph.rotary_dot_bf16(
            value, graph.const(y.numpy()), graph.const(cos.numpy(), float32=True),
            graph.const(sin.numpy(), float32=True),
        )

    actual = _run(compute, x, "bf16", x.shape)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_bf16_projection_rounds_the_product_before_the_fp32_bias():
    import tensorrt as trt
    import torch

    # 1.0078125 squared is 1.01568603..., which BF16 rounds to 1.015625. A BF16 GEMM
    # gives that value plus the FP32 bias; an FP32 GEMM would keep 1.01568603.
    x = torch.tensor([[1.0078125]])
    weight = np.array([[1.0078125]], dtype=np.float32)
    bias = np.array([2.0 ** -12], dtype=np.float32)
    actual = _run(lambda g, value: g.linear(g.cast(value, trt.float32), weight, bias), x, "bf16", x.shape)
    assert actual.item() == np.float32(1.015625) + np.float32(2.0 ** -12)

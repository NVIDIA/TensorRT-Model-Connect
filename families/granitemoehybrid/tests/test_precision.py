# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for FP32 arithmetic inside reduced-precision graph paths."""

import numpy as np
import pytest


pytestmark = pytest.mark.trt


def _run(input_array, work, define):
    import tensorrt as trt
    import torch

    from families.granitemoehybrid.graph import _Graph

    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    config = builder.create_builder_config()
    config.clear_flag(trt.BuilderFlag.TF32)
    dtype = {"float16": (trt.float16, torch.float16), "bf16": (trt.bfloat16, torch.bfloat16)}
    trt_dtype, torch_dtype = dtype[work]
    graph = _Graph(network, trt_dtype)
    x = network.add_input("input", trt_dtype, input_array.shape)
    out = graph.cast(define(graph, x), trt.float32)
    out.name = "output"
    network.mark_output(out)
    plan = builder.build_serialized_network(network, config)
    assert plan is not None
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    source = torch.as_tensor(input_array, device="cuda", dtype=torch_dtype)
    result = torch.empty(
        tuple(engine.get_tensor_shape("output")), device="cuda", dtype=torch.float32
    )
    assert context.set_tensor_address("input", source.data_ptr())
    assert context.set_tensor_address("output", result.data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    return result.cpu().numpy()


def test_rms_stats_widen_before_squaring():
    from families.granitemoehybrid.checkpoint import BF16

    x = np.tile(np.array([2.0**72, -(2.0**72)], dtype=np.float32), (2, 4))
    expected = np.sign(x)
    gamma = np.ones(8, dtype=BF16)
    actual = _run(x, "bf16", lambda graph, tensor: graph.rms_norm(tensor, gamma, 1e-6, 1))
    with np.errstate(over="ignore"):
        narrow_mean = np.mean(np.square(x), axis=1, keepdims=True)
    assert np.isinf(narrow_mean).all()
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("work", ["float16", "bf16"])
def test_dt_softplus_avoids_overflow_and_preserves_small_steps(work):
    import tensorrt as trt

    from families.granitemoehybrid.graph import _softplus

    x = np.array([[-20, -8, 0, 20, 100]], dtype=np.float32)
    expected = np.logaddexp(0, x)
    actual = _run(x, work, lambda graph, tensor: _softplus(graph, graph.cast(tensor, trt.float32)))
    with np.errstate(over="ignore"):
        legacy = np.log(1 + np.exp(x))
    assert legacy[0, 0] == 0 and np.isinf(legacy[0, -1])
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=3e-4)


@pytest.mark.parametrize("work", ["float16", "bf16"])
def test_shared_mlp_product_and_reduction_stay_in_fp32(work):
    from families.granitemoehybrid.checkpoint import BF16
    from families.granitemoehybrid.graph import _shared_mlp

    dtype = BF16 if work == "bf16" else np.float16
    x = np.ones((1, 1), dtype=np.float32)
    terms = np.array([258, 256, 258, 256], dtype=dtype).reshape(4, 1)
    down = np.array([[1, -1]], dtype=dtype)
    actual = _run(x, work, lambda graph, tensor: _shared_mlp(graph, tensor, terms, down, 2))
    expected = 258**2 - 256**2
    with np.errstate(over="ignore", invalid="ignore"):
        narrow = np.array([258**2, 256**2], dtype=np.float32).astype(dtype).astype(np.float32)
        assert narrow[0] - narrow[1] != expected
    np.testing.assert_array_equal(actual, [[expected]])


def test_state_decay_handles_zero_steps_and_large_log_rates():
    import tensorrt as trt

    from families.granitemoehybrid.graph import _softplus, _state_decay

    dt = np.array([[-200, -200, 0, 0, 2]], dtype=np.float32)
    a_log = np.array([[100, 200, 100, -1, 2]], dtype=np.float32)

    def define(graph, tensor):
        biased_step = graph.cast(tensor, trt.float32)
        step = _softplus(graph, biased_step)
        return _state_decay(graph, step, biased_step, graph.const(a_log))

    actual = _run(dt, "bf16", define)
    expected = np.exp(-np.logaddexp(0, dt.astype(np.float64)) * np.exp(a_log.astype(np.float64)))
    assert np.isfinite(actual).all()
    np.testing.assert_allclose(actual, expected, atol=1e-8, rtol=1e-5)


@pytest.mark.parametrize("fp32_input", [False, True])
def test_rms_norm_rounds_before_the_bf16_affine(fp32_input):
    import tensorrt as trt

    from families.granitemoehybrid.checkpoint import BF16

    x = np.array([[1, 2]], dtype=np.float32)
    gamma = np.array([1, 1.015625], dtype=BF16)

    def define(graph, tensor):
        if fp32_input:
            return graph.rms_norm(
                graph.cast(tensor, trt.float32), gamma, 1e-5, 1, output_dtype=trt.bfloat16
            )
        return graph.rms_norm(tensor, gamma, 1e-5, 1)

    actual = _run(x, "bf16", define)
    normalized = x / np.sqrt(np.mean(x * x, axis=1, keepdims=True) + 1e-5)
    rounded = normalized.astype(BF16).astype(np.float32)
    expected = (rounded * gamma.astype(np.float32)).astype(BF16).astype(np.float32)
    late = (normalized * gamma.astype(np.float32)).astype(BF16).astype(np.float32)
    assert late[0, 1] != expected[0, 1]
    np.testing.assert_array_equal(actual, expected)

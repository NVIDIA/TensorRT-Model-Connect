# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for the arithmetic precision inside reduced-precision graph paths."""

from types import SimpleNamespace

import numpy as np
import pytest


pytestmark = pytest.mark.trt


def _run(input_array, work, define):
    import tensorrt as trt
    import torch

    from families.granitemoe.graph import _Graph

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
    from families.granitemoe.checkpoint import BF16

    x = np.tile(np.array([2.0**72, -(2.0**72)], dtype=np.float32), (2, 4))
    expected = np.sign(x)
    gamma = np.ones(8, dtype=BF16)
    actual = _run(x, "bf16", lambda graph, tensor: graph.rms_norm(tensor, gamma, 1e-6, 1))
    with np.errstate(over="ignore"):
        narrow_mean = np.mean(np.square(x), axis=1, keepdims=True)
    assert np.isinf(narrow_mean).all()
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("work", ["float16", "bf16"])
def test_moe_down_projection_input_precision(work):
    """Without a BF16 build the expert product reaches the down projection in FP32.

    A BF16 build rounds it to BF16 for the BF16 GEMM, as Transformers BF16 does.
    """
    from families.granitemoe.checkpoint import BF16
    from families.granitemoe.graph import _moe

    cfg = SimpleNamespace(
        num_local_experts=2, num_experts_per_tok=1, intermediate_size=2, hidden_size=8
    )
    x = np.ones((2, 8), dtype=np.float32)
    dtype = BF16 if work == "bf16" else np.float16
    router = np.zeros((2, 8), dtype=dtype)
    router[0, 0] = 1
    packed = np.zeros((2, 4, 8), dtype=dtype)
    packed[0, :, 0] = [257, 256, 256, 256] if work == "float16" else [258, 256, 258, 256]
    down = np.zeros((2, 8, 2), dtype=dtype)
    down[0, :, :] = [1, -1]
    weights = {"layer.router": router, "layer.expert_in": packed, "layer.expert_out": down}
    actual = _run(x, work, lambda graph, tensor: _moe(graph, cfg, weights, "layer", tensor))

    terms = packed[0, :2, 0].astype(np.float32) * packed[0, 2:, 0].astype(np.float32)
    # For these positive gates the FP32 sigmoid is exactly one.
    expected = np.full_like(actual, terms[0] - terms[1])
    with np.errstate(over="ignore", invalid="ignore"):
        narrowed = terms.astype(dtype).astype(np.float32)
        old_output = narrowed[0] - narrowed[1]
    assert not np.isclose(old_output, expected[0, 0])
    if work == "bf16":
        expected = np.full_like(actual, old_output)
    np.testing.assert_allclose(actual, expected, atol=0.01, rtol=0)


def test_bf16_weight_gemm_rounds_its_output_like_transformers():
    """A BF16 build's weight GEMM gives a BF16 product (as ``nn.Linear`` in BF16), widened to FP32."""
    from families.granitemoe.checkpoint import BF16

    weight = np.zeros((1, 8), dtype=BF16)
    weight[0, :2] = 1
    x = np.zeros((1, 8), dtype=np.float32)
    x[0, :2] = [256, 1]
    # 257 is halfway between the BF16 neighbours 256 and 258 and rounds to even.
    actual = _run(x, "bf16", lambda graph, tensor: graph.project(tensor, weight))
    np.testing.assert_array_equal(actual, [[256]])

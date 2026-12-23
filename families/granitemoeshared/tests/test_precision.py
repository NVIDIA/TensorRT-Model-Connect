# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stress the shared and routed expert graph independently of checkpoint logits."""

from types import SimpleNamespace

import numpy as np
import pytest


pytestmark = pytest.mark.trt


def _run(input_array, define, work=None):
    import tensorrt as trt
    import torch

    from families.granitemoeshared.graph import _Graph

    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    config = builder.create_builder_config()
    config.clear_flag(trt.BuilderFlag.TF32)
    graph = _Graph(network) if work is None else _Graph(network, work)
    x = network.add_input("input", trt.float32, input_array.shape)
    output = define(graph, x)
    output.name = "output"
    network.mark_output(output)
    plan = builder.build_serialized_network(network, config)
    assert plan is not None
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    assert engine is not None
    context = engine.create_execution_context()
    assert context is not None
    source = torch.as_tensor(input_array, device="cuda", dtype=torch.float32)
    result = torch.empty(
        tuple(engine.get_tensor_shape("output")), device="cuda", dtype=torch.float32
    )
    assert context.set_tensor_address("input", source.data_ptr())
    assert context.set_tensor_address("output", result.data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    return result.cpu().numpy()


def test_rms_statistics_scale_before_fp32_squaring():
    x = np.tile(np.array([2.0**72, -(2.0**72)], dtype=np.float32), (2, 4))
    gamma = np.ones(8, dtype=np.float32)
    with np.errstate(over="ignore"):
        assert np.isinf(np.mean(np.square(x), axis=1)).all()
    actual = _run(x, lambda graph, tensor: graph.rms_norm(tensor, gamma, 1e-6, 1))
    np.testing.assert_array_equal(actual, np.sign(x))


def test_shared_swiglu_product_keeps_fp32_before_down_projection():
    import torch

    from families.granitemoeshared.graph import _shared_mlp

    cfg = SimpleNamespace(shared_intermediate_size=2)
    x = np.array([[1, 0], [0, 1]], np.float32)
    packed = np.array([[257, 513], [256, 512], [256, 512], [256, 512]], np.float32)
    down = np.array([[1, -1], [-1, 1]], np.float32)
    weights = {"layer.shared_in": packed, "layer.shared_out": down}
    expected = np.array([[256, -256], [512, -512]], np.float32)
    terms = packed[:2] * packed[2:]
    with np.errstate(over="ignore", invalid="ignore"):
        narrowed = terms.astype(np.float16)
        assert np.isnan(narrowed[0] - narrowed[1]).all()
    rounded_bf16 = torch.from_numpy(terms).to(torch.bfloat16).float().numpy()
    assert (rounded_bf16[0] - rounded_bf16[1] == 0).all()
    actual = _run(x, lambda graph, tensor: _shared_mlp(graph, cfg, weights, "layer", tensor))
    np.testing.assert_array_equal(actual, expected)


def test_feed_forward_sums_routed_and_shared_experts_for_each_token():
    from families.granitemoeshared.graph import _feed_forward

    cfg = SimpleNamespace(
        hidden_size=2,
        intermediate_size=1,
        shared_intermediate_size=1,
        num_local_experts=2,
        num_experts_per_tok=1,
    )
    x = np.eye(2, dtype=np.float32)
    weights = {
        "layer.router": np.eye(2, dtype=np.float32),
        "layer.expert_in": np.array([[[20, 0], [1, 0]], [[0, 20], [0, 3]]], np.float32),
        "layer.expert_out": np.array([[[1], [2]], [[5], [7]]], np.float32),
        "layer.shared_in": np.array([[20, 20], [2, 4]], np.float32),
        "layer.shared_out": np.array([[-1], [2]], np.float32),
    }
    # SiLU(20) rounds to 20 in FP32. Routing chooses expert 0 and 1 respectively.
    routed = np.array([[20, 40], [300, 420]], np.float32)
    shared = np.array([[-40, 80], [-80, 160]], np.float32)
    actual = _run(x, lambda graph, tensor: _feed_forward(graph, cfg, weights, "layer", tensor))
    np.testing.assert_allclose(actual, routed + shared, rtol=0, atol=1e-4)


def test_attention_excludes_nonfinite_stale_cache_rows():
    from families.granitemoeshared.graph import _attention

    cfg = SimpleNamespace(
        num_attention_heads=1,
        num_key_value_heads=1,
        head_dim=2,
        hidden_size=2,
        attention_multiplier=1.0,
    )
    weights = {
        "layer.q_proj": np.zeros((2, 2), np.float32),
        "layer.k_proj": np.zeros((2, 2), np.float32),
        "layer.v_proj": np.eye(2, dtype=np.float32),
        "layer.o_proj": np.eye(2, dtype=np.float32),
    }

    def define(g, x):
        keys = g.const(np.zeros((2, 2), np.float32))
        values = g.const(np.array([[2.0, 4.0], [np.inf, -np.inf]], np.float32))
        mask = g.const(np.array([[[[0.0, -1.0e4, 0.0]]]], np.float32))
        position = g.const(np.array([[1]], np.int32))
        tables = (g.const(np.ones((3, 1), np.float32)), g.const(np.zeros((3, 1), np.float32)))
        result, _, _ = _attention(
            g, cfg, weights, "layer", x, (keys, values), mask, position, tables
        )
        return result

    actual = _run(np.array([[4.0, 8.0]], np.float32), define)
    np.testing.assert_array_equal(actual, [[3.0, 6.0]])


def test_bf16_build_runs_weight_products_as_bf16_gemms_with_float32_results():
    import ml_dtypes
    import tensorrt as trt

    # 1 + 2**-10 rounds to 1 in BF16; the FP32 router keeps it.
    x = np.array([[1 + 2.0**-10, 1.0]], np.float32)
    weight = np.array([[3.0, 0.0], [0.0, 5.0]], np.float32)
    bf16 = weight.astype(ml_dtypes.bfloat16)
    projected = _run(x, lambda graph, tensor: graph.project(tensor, bf16), trt.bfloat16)
    np.testing.assert_array_equal(projected, [[3.0, 5.0]])
    routed = _run(x, lambda graph, tensor: graph.linear(tensor, bf16), trt.bfloat16)
    np.testing.assert_allclose(routed, x @ weight.T, rtol=1e-6)
    exact = _run(x, lambda graph, tensor: graph.project(tensor, weight))
    np.testing.assert_allclose(exact, x @ weight.T, rtol=1e-6)

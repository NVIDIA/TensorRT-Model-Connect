# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import ml_dtypes
import numpy as np
import pytest

pytestmark = pytest.mark.trt


def _execute(values, build):
    import tensorrt as trt
    import torch

    from families.ernie4_5_vl_moe.graph import Graph

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    graph = Graph(network)
    options = builder.create_builder_config()
    options.clear_flag(trt.BuilderFlag.TF32)
    tensor = network.add_input("source", trt.bfloat16, values.shape)
    result = build(graph, tensor)
    graph.output(result, "result")
    plan = builder.build_serialized_network(network, options)
    assert plan is not None
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    assert engine is not None
    context = engine.create_execution_context()
    assert context is not None
    source = torch.tensor(values, dtype=torch.bfloat16, device="cuda")
    output = torch.empty(
        tuple(result.shape),
        device="cuda",
        dtype=torch.float32 if result.dtype == trt.float32 else torch.bfloat16,
    )
    assert context.set_tensor_address("source", source.data_ptr())
    assert context.set_tensor_address("result", output.data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    return output.float().cpu().numpy()


def test_rms_norm_keeps_large_finite_bf16_values():
    values = np.array([[1e30, -1e30]], dtype=np.float32)
    gain = np.ones(2, dtype=ml_dtypes.bfloat16)
    actual = _execute(values, lambda graph, value: graph.rms_norm(value, gain, 1e-5))
    np.testing.assert_array_equal(actual, [[1.0, -1.0]])


def test_layer_norm_scales_before_centered_square():
    values = np.array([[1e30, -1e30], [1e30, 1e30]], dtype=np.float32)
    gain = np.ones(2, dtype=ml_dtypes.bfloat16)
    bias = np.zeros(2, dtype=ml_dtypes.bfloat16)
    actual = _execute(values, lambda graph, value: graph.layer_norm(value, gain, bias, 1e-6))
    np.testing.assert_array_equal(actual, [[1.0, -1.0], [0.0, 0.0]])


def test_projection_retains_fp32_accumulation():
    values = np.array([[256, 1]], dtype=np.float32)
    weight = np.ones((1, 2), dtype=ml_dtypes.bfloat16)
    actual = _execute(
        values,
        lambda graph, value: graph.projection(value, graph.constant(weight), transpose_rhs=True),
    )
    np.testing.assert_array_equal(actual, [[257.0]])


def test_silu_rounds_before_product():
    actual = _execute(
        np.array([[0.5]], dtype=np.float32),
        lambda graph, gate: graph.swi_glu_down(
            gate,
            graph.constant(np.array([[3]], dtype=ml_dtypes.bfloat16)),
            graph.constant(np.ones((1, 1), dtype=ml_dtypes.bfloat16)),
        ),
    )
    np.testing.assert_array_equal(actual, [[0.9296875]])


def test_quick_gelu_preserves_bf16_intermediates():
    actual = _execute(np.array([[-1.5]], dtype=np.float32), lambda graph, x: graph.quick_gelu(x))
    np.testing.assert_array_equal(actual, [[-0.109375]])


def test_down_projection_recovers_finite_product_outside_bf16_range():
    def assemble(graph, gate):
        up = graph.constant(np.array([[254 / 64]], dtype=ml_dtypes.bfloat16))
        return graph.swi_glu_down(
            gate, up, graph.constant(np.array([[2.0**-126]], dtype=ml_dtypes.bfloat16))
        )

    actual = _execute(np.array([[129 / 128 * 2.0**126]], dtype=np.float32), assemble)
    np.testing.assert_array_equal(actual, [[4.0]])


def test_down_projection_recovers_finite_result_after_fp32_product_overflow():
    def assemble(graph, gate):
        up = graph.constant(np.array([[2.0**100]], dtype=ml_dtypes.bfloat16))
        down = graph.constant(np.array([[2.0**-100]], dtype=ml_dtypes.bfloat16))
        return graph.swi_glu_down(gate, up, down)

    actual = _execute(np.array([[2.0**100]], dtype=np.float32), assemble)
    np.testing.assert_array_equal(actual, [[2.0**100]])


def test_down_projection_keeps_small_channels_beside_overflow():
    def assemble(graph, gate):
        up = graph.constant(np.array([[2.0**100, 2.0**-20]], dtype=ml_dtypes.bfloat16))
        down = graph.constant(np.array([[0, 2.0**40]], dtype=ml_dtypes.bfloat16))
        return graph.swi_glu_down(gate, up, down)

    actual = _execute(np.array([[2.0**100, 2.0**-20]], dtype=np.float32), assemble)
    np.testing.assert_array_equal(actual, [[0.5]])


def test_attention_recovers_when_only_unscaled_dot_overflows_fp32():
    key = np.array([[[[2.0**65]]]], dtype=ml_dtypes.bfloat16)
    query = np.array([[[[2.0**65]]]], dtype=np.float32)
    actual = _execute(
        query, lambda graph, x: graph.attention_scores(x, graph.constant(key), 128**-0.5)
    )
    np.testing.assert_array_equal(actual.flatten(), [181 * 2.0**119])


def test_lm_head_keeps_finite_logits_above_bf16_range():
    from families.ernie4_5_vl_moe.decoder import _logits

    weights = np.array([[254 / 64]], dtype=ml_dtypes.bfloat16)
    query = np.array([[129 / 128 * 2.0**126]], dtype=np.float32)
    actual = _execute(query, lambda graph, x: _logits(graph, x, weights))
    np.testing.assert_array_equal(actual, [[2.0**128 - 2.0**114]])


@pytest.mark.parametrize("scale", [0.5, 1.0])
def test_attention_scales_before_narrowing_a_large_finite_dot(scale):
    key = np.array([[[[254 / 64]]]], dtype=ml_dtypes.bfloat16)
    query = np.array([[[[129 / 128 * 2.0**126]]]], dtype=np.float32)
    actual = _execute(query, lambda graph, x: graph.attention_scores(x, graph.constant(key), scale))
    expected = 2.0**127 if scale == 0.5 else 129 / 128 * 2.0**126 * (254 / 64)
    np.testing.assert_array_equal(actual.flatten(), [expected])


@pytest.mark.parametrize("shape", [(1, 1, 1, 2), (1, 1, 1, 1, 2)])
def test_attention_scores_preserve_bf16_ties(shape):
    keys = np.array([[1, 0], [1, 1]], dtype=ml_dtypes.bfloat16).reshape(
        (1,) * (len(shape) - 2) + (2, 2)
    )
    actual = _execute(
        np.array([256, 1], dtype=np.float32).reshape(shape),
        lambda graph, query: graph.attention_scores(query, graph.constant(keys), 0.5),
    )
    np.testing.assert_array_equal(actual.flatten(), [128.0, 128.0])


def test_lm_head_preserves_bf16_ties():
    from families.ernie4_5_vl_moe.decoder import _logits

    weights = np.array([[1, 0], [1, 1]], dtype=ml_dtypes.bfloat16)
    actual = _execute(
        np.array([[1, 1 / 256]], dtype=np.float32),
        lambda graph, value: _logits(graph, value, weights),
    )
    np.testing.assert_array_equal(actual, [[1.0, 1.0]])


def test_expert_weighting_rounds_products_and_uses_expert_order():
    from families.ernie4_5_vl_moe.decoder import _weighted_experts

    values = np.array(
        [[[-1536, 0]], [[1536, 7]], [[6, 0]], [[0, 0]], [[0, 0]], [[0, 0]]], dtype=np.float32
    )

    def assemble(graph, outputs):
        weights = graph.constant(np.full((1, 6), 1 / 6, dtype=np.float32))
        ids = graph.constant(np.array([2, 0, 1, 3, 4, 5], dtype=np.int32))
        return _weighted_experts(graph, outputs, weights, ids, 6, 2)

    np.testing.assert_array_equal(_execute(values, assemble), [[0.0, 1.171875]])


def test_selected_experts_slice_the_chosen_experts_in_bf16():
    from families.ernie4_5_vl_moe.decoder import _selected_experts

    rng = np.random.default_rng(3)
    experts, width, middle = 4, 16, 8
    gate_up = (0.25 * rng.standard_normal((experts, 2 * middle, width))).astype(ml_dtypes.bfloat16)
    down = (0.25 * rng.standard_normal((experts, width, middle))).astype(ml_dtypes.bfloat16)
    values = rng.standard_normal((1, 1, width)).astype(np.float32)

    def assemble(graph, source):
        ids = graph.constant(np.array([3, 1], dtype=np.int32))
        bf16_experts = {"gate_up": None, "gate_up_bf16": gate_up, "down": None, "down_bf16": down}
        return _selected_experts(graph, source, ids, bf16_experts, None)

    def bf16(array):
        return np.asarray(array, dtype=np.float32).astype(ml_dtypes.bfloat16).astype(np.float32)

    expected = []
    for expert in (3, 1):
        projected = bf16(bf16(values[0]) @ gate_up[expert].astype(np.float32).T)
        gate, up = projected[:, :middle], projected[:, middle:]
        silu = bf16(gate / (1 + np.exp(-gate)))
        inner = bf16(silu * up)
        expected.append(bf16(inner @ down[expert].astype(np.float32).T))
    expected = np.stack(expected)
    actual = _execute(values, assemble)
    # BF16 rounding of the gate/up product can differ by one unit with another summation order.
    np.testing.assert_allclose(actual, expected, rtol=2e-2, atol=1e-2 * np.abs(expected).max())

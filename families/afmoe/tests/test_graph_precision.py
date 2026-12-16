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
    config = builder.create_builder_config()
    config.clear_flag(trt.BuilderFlag.TF32)
    plan = builder.build_serialized_network(network, config)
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

    from families.afmoe.graph import _hard_mask, _attention_context, _sliding_window_mask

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
    additive = np.where(causal, 0.0, -1e4).astype(np.float32)
    values = np.repeat(key_positions[:, None], 32, axis=1).astype(ml_dtypes.bfloat16)

    def attend(window):
        def build(graph, operand):
            masked = _sliding_window_mask(
                graph, _hard_mask(graph, graph.const(additive)), operand, cache_length, window
            )
            q = graph.const(np.zeros((1, 1, rows, 32), dtype=ml_dtypes.bfloat16))
            k = graph.const(np.zeros_like(values))
            context = _attention_context(graph, q, k, graph.const(values), masked, 1, 1, 32)
            return graph.cast(context, trt.float32)

        return _evaluate(
            "position_id",
            (rows,),
            lambda trt: trt.int32,
            lambda torch: torch.tensor(positions, dtype=torch.int32, device="cuda"),
            build,
        )

    expected = np.repeat((positions.astype(np.float32) - 1)[:, None], 32, axis=1)
    np.testing.assert_allclose(attend(3), expected, atol=1e-6, rtol=0)
    assert np.all(np.abs(attend(2) - expected) > 0.4)
    assert np.all(np.abs(attend(4) - expected) > 0.4)


def test_rms_norm_multiplies_gamma_before_rounding():
    import ml_dtypes
    import tensorrt as trt

    actual = _evaluate(
        "activations",
        (1, 2),
        lambda trt: trt.bfloat16,
        lambda torch: torch.tensor([[1, 2]], dtype=torch.bfloat16, device="cuda"),
        lambda g, x: g.cast(
            g.rms_norm(x, np.array([1, 1.015625], dtype=ml_dtypes.bfloat16), 1e-5, 1), trt.float32
        ),
    )
    assert actual[0, 1] == 1.28125


def test_attention_gate_rounds_sigmoid():
    import ml_dtypes
    import tensorrt as trt

    from families.afmoe.graph import _attention_gate

    actual = _evaluate(
        "context",
        (1, 1),
        lambda trt: trt.bfloat16,
        lambda torch: torch.tensor([[1.75]], dtype=torch.bfloat16, device="cuda"),
        lambda g, x: g.cast(
            _attention_gate(g, x, g.const(np.array([[3]], dtype=ml_dtypes.bfloat16))), trt.float32
        ),
    )
    np.testing.assert_array_equal(actual, [[1.671875]])


def test_swiglu_rounds_silu_before_multiplication():
    import ml_dtypes
    import tensorrt as trt

    from families.afmoe.graph import _swiglu

    weights = {
        f"mlp.{projection}_proj.weight": np.array([[weight]], dtype=ml_dtypes.bfloat16)
        for projection, weight in (("gate", -1), ("up", 1.75), ("down", 1))
    }
    actual = _evaluate(
        "activation",
        (1, 1),
        lambda trt: trt.bfloat16,
        lambda torch: torch.ones((1, 1), dtype=torch.bfloat16, device="cuda"),
        lambda g, x: g.cast(_swiglu(g, x, weights, "mlp"), trt.float32),
    )
    np.testing.assert_array_equal(actual, [[-0.47265625]])


def test_routed_experts_round_before_shared_addition():
    import ml_dtypes
    import tensorrt as trt

    from families.afmoe.graph import _combine_experts, _weighted_expert_sum

    def build(g, x):
        weights = g.const(np.ones((2, 1, 1), dtype=np.float32))
        routed = _weighted_expert_sum(g, x, weights)
        shared = g.const(np.ones((1, 1), dtype=ml_dtypes.bfloat16))
        return g.cast(_combine_experts(g, routed, shared), trt.float32)

    actual = _evaluate(
        "experts",
        (2, 1, 1),
        lambda trt: trt.bfloat16,
        lambda torch: torch.tensor([[[256]], [[0.5]]], dtype=torch.bfloat16, device="cuda"),
        build,
    )
    np.testing.assert_array_equal(actual, [[256]])


@pytest.mark.parametrize("key_count,width", [(2, 32), (4128, 128)])
def test_attention_excludes_a_future_key_with_large_score(key_count, width):
    import ml_dtypes
    import tensorrt as trt

    from families.afmoe.graph import _hard_mask, _attention_context

    def build(g, query):
        keys = np.zeros((key_count, width), dtype=ml_dtypes.bfloat16)
        keys[1, 0] = 256
        values = np.ones((key_count, width), dtype=ml_dtypes.bfloat16)
        values[1] = 42
        sentinels = np.full((1, key_count), -1e4, dtype=np.float32)
        sentinels[0, 0] = 0
        mask = _hard_mask(g, g.const(sentinels))
        context = _attention_context(g, query, g.const(keys), g.const(values), mask, 1, 1, width)
        return g.cast(context, trt.float32)

    actual = _evaluate(
        "query",
        (1, 1, 1, width),
        lambda trt: trt.bfloat16,
        lambda torch: torch.full((1, 1, 1, width), 256, dtype=torch.bfloat16, device="cuda"),
        build,
    )
    np.testing.assert_array_equal(actual, np.ones((1, width)))


def test_rope_reciprocal_rounding_matches_transformers():
    from types import SimpleNamespace

    import torch
    from transformers.models.afmoe.modeling_afmoe import AfmoeRotaryEmbedding

    from families.afmoe.graph import _rotary_tables

    config = SimpleNamespace(head_dim=128, rope_parameters={"rope_theta": 10000})
    inverse, scale = AfmoeRotaryEmbedding.compute_default_rope_parameters(
        config, device=torch.device("cpu")
    )
    phase = inverse[7] * 4095
    expected = float((phase.sin() * scale).to(torch.bfloat16))
    assert expected == -0.01007080078125
    _, sine = _rotary_tables(10000, 128, 4096)
    assert float(sine[-1, 7]) == expected


def test_norm_and_mlp_fixtures_match_transformers():
    from types import SimpleNamespace

    import torch
    from transformers.models.afmoe.modeling_afmoe import AfmoeMLP, AfmoeRMSNorm

    dtype = torch.bfloat16
    norm = AfmoeRMSNorm(2, eps=1e-5).to(dtype)
    config = SimpleNamespace(hidden_size=1, intermediate_size=1, hidden_act="silu")
    mlp = AfmoeMLP(config).to(dtype)
    with torch.no_grad():
        norm.weight.copy_(torch.tensor([1, 1.015625], dtype=dtype))
        assert float(norm(torch.tensor([[1, 2]], dtype=dtype))[0, 1]) == 1.28125
        mlp.gate_proj.weight.fill_(-1)
        mlp.up_proj.weight.fill_(1.75)
        mlp.down_proj.weight.fill_(1)
        assert float(mlp(torch.ones((1, 1), dtype=dtype)).item()) == -0.47265625


def test_routed_products_round_before_fp32_reduction():
    import torch

    from families.afmoe.graph import _weighted_expert_sum

    weight = np.float32(2.826 / 8)
    outputs = torch.tensor([1.0078125, -1, 0, 0, 0, 0, 0, 0], dtype=torch.bfloat16)
    products = outputs.float() * float(weight)
    expected = float(products.to(torch.bfloat16).float().sum())
    assert expected == 0.001953125
    assert float(products.sum()) != expected

    def build(graph, operand):
        weights = graph.const(np.full((8, 1, 1), weight, dtype=np.float32))
        return _weighted_expert_sum(graph, operand, weights)

    actual = _evaluate(
        "experts",
        (8, 1, 1),
        lambda trt: trt.bfloat16,
        lambda torch: outputs.reshape(8, 1, 1).to("cuda"),
        build,
    )
    np.testing.assert_array_equal(actual, [[expected]])

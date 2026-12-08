# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise the FP32 statistics and score accumulation in the BF16 TensorRT graph."""

import numpy as np
import pytest


pytestmark = [pytest.mark.gpu, pytest.mark.trt]


def _run(inputs, graph_output, weights):
    import tensorrt as trt
    import torch

    from families.idefics.graph import Graph

    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    config = builder.create_builder_config()
    config.clear_flag(trt.BuilderFlag.TF32)
    graph = Graph(network, weights.__getitem__)
    bindings = {
        name: network.add_input(name, trt.bfloat16, array.shape) for name, array in inputs.items()
    }
    graph.output(graph.cast(graph_output(graph, bindings), trt.float32), "result")
    plan = builder.build_serialized_network(network, config)
    assert plan is not None
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    assert engine is not None
    context = engine.create_execution_context()
    arrays = {
        name: torch.as_tensor(array, device="cuda", dtype=torch.bfloat16)
        for name, array in inputs.items()
    }
    output = torch.empty(
        tuple(engine.get_tensor_shape("result")), dtype=torch.float32, device="cuda"
    )
    for name, array in arrays.items():
        assert context.set_tensor_address(name, array.data_ptr())
    assert context.set_tensor_address("result", output.data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    return output.cpu().numpy()


@pytest.mark.parametrize("centered", [False, True])
def test_norm_prescales_finite_bf16_values_before_square(centered):
    from families.idefics.graph import BF16

    x = np.array([[2.0**72, -(2.0**72)]], dtype=np.float32)
    weights = {"norm.weight": np.ones(2, dtype=BF16), "norm.bias": np.zeros(2, dtype=BF16)}
    actual = _run({"x": x}, lambda g, t: g.norm(t["x"], "norm", 1e-5, centered=centered), weights)
    with np.errstate(over="ignore"):
        unscaled_variance = np.mean(x * x, axis=-1)
    assert np.isinf(unscaled_variance).all()
    np.testing.assert_array_equal(actual, np.array([[1, -1]], dtype=np.float32))


def test_attention_does_not_round_scores_before_softmax():
    from families.idefics.graph import BF16

    q = np.array([[[256.0, 1.0]]], dtype=np.float32)
    k = np.array([[[4.0, 1.0], [4.0, 0.0]]], dtype=np.float32)
    v = np.array([[[1.0, 0.0], [0.0, 1.0]]], dtype=np.float32)
    actual = _run(
        {"q": q, "k": k, "v": v},
        lambda g, t: g.attention(t["q"], t["k"], t["v"], 2),
        {},
    )
    scores = (q @ k.transpose(0, 2, 1)) / np.sqrt(2.0)
    probabilities = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
    probabilities /= probabilities.sum(axis=-1, keepdims=True)
    rounded_dot = (q @ k.transpose(0, 2, 1)).astype(BF16)
    assert rounded_dot[0, 0, 0] == rounded_dot[0, 0, 1]
    np.testing.assert_allclose(actual, probabilities @ v, rtol=0, atol=0.003)


def test_constant_large_bf16_layer_norm_has_finite_affine_output():
    from families.idefics.graph import BF16

    x = np.full((1, 2), 2.0**72, dtype=np.float32)
    weights = {
        "norm.weight": np.ones(2, dtype=BF16),
        "norm.bias": np.array([0.25, -0.5], dtype=BF16),
    }
    actual = _run({"x": x}, lambda g, t: g.norm(t["x"], "norm", 1e-5, centered=True), weights)
    assert np.float32(1e-5 / (2.0**72) ** 2) == 0
    np.testing.assert_array_equal(actual, np.array([[0.25, -0.5]], dtype=np.float32))


def test_rotary_frequency_uses_reference_fp32_reciprocal():
    from families.idefics.decoder import rotary_inverse_frequencies

    positions = np.arange(0, 128, 2, dtype=np.float32) / np.float32(128)
    powers = np.power(np.float32(10000), positions)
    expected = np.float32(1) / powers
    old = np.power(np.float32(10000), -positions)
    assert np.any(old != expected)
    np.testing.assert_array_equal(rotary_inverse_frequencies(128), expected)

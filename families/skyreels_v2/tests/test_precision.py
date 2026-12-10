# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Numerical edge cases run against the production TensorRT graph operations."""

import math

import numpy as np
import pytest


pytestmark = pytest.mark.trt


def _forward(graph, source):
    import tensorrt as trt
    import torch

    assert torch.cuda.is_available(), "SkyReels precision test requires CUDA"
    logger = trt.Logger(trt.Logger.ERROR)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(graph.serialize("precision test", 1))
    assert engine is not None
    context = engine.create_execution_context()
    assert context is not None
    x = torch.from_numpy(source).to("cuda")
    output = torch.empty(
        tuple(engine.get_tensor_shape("output")), dtype=torch.float32, device="cuda"
    )
    assert context.set_tensor_address("input", x.data_ptr())
    assert context.set_tensor_address("output", output.data_ptr())
    stream = torch.cuda.current_stream()
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    return output.cpu().numpy()


def test_bf16_rms_normalizes_without_overflowing_fp32_square():
    import tensorrt as trt

    from families.skyreels_v2.graph import Graph

    source = np.array([[1.0e20, -1.0e20], [0.0, 0.0]], dtype=np.float32)
    graph = Graph(verbose=False)
    x = graph.net.add_input("input", trt.float32, source.shape)
    result = graph.rms_norm(graph.cast(x, trt.bfloat16), np.ones(2, dtype=np.float32), 1e-6)
    graph.mark(result, "output")
    np.testing.assert_array_equal(_forward(graph, source), [[1.0, -1.0], [0.0, 0.0]])
    with np.errstate(over="ignore"):
        assert np.isinf(source[0] ** 2).all()


def test_vae_normalization_clamps_the_norm_and_preserves_large_features():
    import tensorrt as trt

    from families.skyreels_v2.graph import Graph
    from families.skyreels_v2.vae import Decoder

    source = np.array([[[[1.0e20, 1.0e-16]], [[-1.0e20, 0.0]]]], dtype=np.float32)
    graph = Graph(verbose=False)
    x = graph.net.add_input("input", trt.float32, source.shape)
    decoder = Decoder(graph, None, False)
    decoder.weight = lambda _name, shape: np.ones(shape, dtype=np.float32)
    graph.mark(decoder.norm(x, "norm"), "output")
    expected = np.array([[[[1.0, math.sqrt(2.0) * 1e-4]], [[-1.0, 0.0]]]])
    np.testing.assert_allclose(_forward(graph, source), expected, rtol=1e-6, atol=0.0)


def test_umt5_logits_keep_a_one_unit_difference_before_softmax():
    import tensorrt as trt

    from families.skyreels_v2.graph import Graph
    from families.skyreels_v2.text_encoder import _attention_values

    source = np.ones((1, 1, 1, 2), dtype=np.float32)
    graph = Graph(verbose=False)
    query = graph.net.add_input("input", trt.float32, source.shape)
    key = graph.constant([[[[4096.0, 0.0], [4096.0, 1.0]]]], trt.bfloat16)
    value = graph.constant([[[[0.0], [1.0]]]], trt.bfloat16)
    mask = graph.cast(graph.constant([[[[1, 1]]]], trt.int32), trt.bool)
    result = _attention_values(
        graph, graph.cast(query, trt.bfloat16), key, value, graph.scalar(0.0, 4), mask
    )
    graph.mark(result, "output")
    np.testing.assert_allclose(_forward(graph, source), 1 / (1 + np.exp(-1)), atol=1e-6)


def test_umt5_gelu_preserves_bf16_rounding_without_overflow():
    import tensorrt as trt
    import torch
    from transformers.activations import NewGELUActivation

    from families.skyreels_v2.graph import Graph
    from families.skyreels_v2.text_encoder import _gelu_new_bf16

    source = np.array([[-2.25, -1.875, -1.125, 0.921875, 1.7421875, 1e20, -1e20]], dtype=np.float32)
    graph = Graph(verbose=False)
    x = graph.net.add_input("input", trt.float32, source.shape)
    graph.mark(_gelu_new_bf16(graph, graph.cast(x, trt.bfloat16)), "output")
    actual = _forward(graph, source)
    bf16 = torch.from_numpy(source).to(torch.bfloat16)
    reference = NewGELUActivation()(bf16[:, :5]).float().numpy()
    np.testing.assert_array_equal(actual[:, :5], reference)
    assert np.isfinite(actual).all()
    np.testing.assert_array_equal(actual[:, 5:], [[bf16[0, 5].item(), 0.0]])

    legacy = Graph(verbose=False)
    legacy_input = legacy.net.add_input("input", trt.float32, source.shape)
    approx = legacy.activate(legacy.cast(legacy_input, trt.bfloat16), trt.ActivationType.GELU_TANH)
    legacy.mark(legacy.cast(approx, trt.bfloat16), "output")
    assert not np.array_equal(_forward(legacy, source)[:, :5], reference)


def test_bf16_linear_adds_bias_before_rounding_the_accumulator():
    import tensorrt as trt

    from families.skyreels_v2.graph import Graph

    graph = Graph(verbose=False)
    source = np.array([[1.0, 1.0]], dtype=np.float32)
    inputs = graph.net.add_input("input", trt.float32, source.shape)
    output = graph.linear(
        inputs, np.array([[256.0, 1.0]], dtype=np.float32), np.array([-256.0], dtype=np.float32)
    )
    graph.mark(output, "output")
    np.testing.assert_array_equal(_forward(graph, source), [[1.0]])


def test_umt5_position_bias_uses_bf16_weights_with_fp32_attention():
    import tensorrt as trt

    from families.skyreels_v2.graph import Graph
    from families.skyreels_v2.text_encoder import _attention_values

    source = np.zeros((1, 1, 1, 2), dtype=np.float32)
    graph = Graph(verbose=False)
    query = graph.net.add_input("input", trt.float32, source.shape)
    key = graph.constant([[[[0.0, 0.0], [0.0, 0.0]]]], trt.bfloat16)
    value = graph.constant([[[[0.0], [1.0]]]], trt.bfloat16)
    mask = graph.cast(graph.constant([[[[1, 1]]]], trt.int32), trt.bool)
    bias = graph.constant([[[[0.0, 1.00390625]]]])
    result = _attention_values(graph, graph.cast(query, trt.bfloat16), key, value, bias, mask)
    graph.mark(result, "output")
    expected = 1.0 / (1.0 + np.exp(-1.0))  # BF16 rounds the midpoint to 1.
    np.testing.assert_allclose(_forward(graph, source), expected, rtol=0.0, atol=1e-6)


def test_vae_builder_disables_tf32_only_for_strict_fp32_plans():
    import tensorrt as trt

    from families.skyreels_v2.graph import Graph

    graph = Graph(verbose=False)
    strict = graph.builder_config(1, strict_fp32=True)
    assert not strict.get_flag(trt.BuilderFlag.TF32)


def test_bf16_linear_keeps_small_products_in_a_wide_accumulator():
    import tensorrt as trt

    from families.skyreels_v2.graph import Graph

    graph = Graph(verbose=False)
    source = np.ones((1, 512), dtype=np.float32)
    weight = np.ones((1, 512), dtype=np.float32)
    weight[0, 0] = 256.0
    weight[0, -1] = -256.0
    inputs = graph.net.add_input("input", trt.float32, source.shape)
    graph.mark(graph.linear(inputs, weight), "output")
    np.testing.assert_array_equal(_forward(graph, source), [[510.0]])
    gemm = next(layer for layer in graph.net if layer.type == trt.LayerType.MATRIX_MULTIPLY)
    assert gemm.get_input(0).dtype == trt.float32
    assert gemm.get_input(1).dtype == trt.float32

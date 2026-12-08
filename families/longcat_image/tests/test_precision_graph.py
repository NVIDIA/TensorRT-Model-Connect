# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Numeric regression checks for the production normalization graph."""

import numpy as np
import pytest


@pytest.mark.trt
def test_normalization_preserves_finite_high_magnitude_inputs():
    import tensorrt as trt
    import torch

    from families.longcat_image.graph import Graph

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    graph = Graph(network, {})
    values = graph.input("values", (2, 4))
    graph.output(graph.normalize(values, 2, 1e-6, center=False), "rms")
    graph.output(graph.normalize(values, 2, 1e-6, center=True), "centered")
    config = builder.create_builder_config()
    engine_bytes = builder.build_serialized_network(network, config)
    assert engine_bytes is not None
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(engine_bytes)
    context = engine.create_execution_context()

    samples = np.array([[2e20, -2e20, 0.0, 0.0], [2e20, 2e20, 2e20, 2e20]], dtype=np.float32)
    inputs = torch.from_numpy(samples).to("cuda")
    rms = torch.empty_like(inputs)
    centered = torch.empty_like(inputs)
    for name, buffer in (("values", inputs), ("rms", rms), ("centered", centered)):
        assert context.set_tensor_address(name, buffer.data_ptr())
    stream = torch.cuda.current_stream()
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()

    samples = samples.astype(np.float64)
    detrended = samples - samples.mean(axis=1, keepdims=True)
    for actual, reference in ((rms, samples), (centered, detrended)):
        expected = reference / np.sqrt(np.mean(reference ** 2, axis=1, keepdims=True) + 1e-6)
        assert np.allclose(actual.cpu().numpy(), expected, atol=3e-6, rtol=0.0)


@pytest.mark.trt
def test_biased_linear_rounds_after_adding_bias():
    import ml_dtypes
    import tensorrt as trt
    import torch

    from families.longcat_image.graph import Graph

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    weights = {
        ("projection.weight", (1, 2)): np.ones((1, 2), dtype=ml_dtypes.bfloat16),
        ("projection.bias", (1,)): np.array([-1.0], dtype=ml_dtypes.bfloat16),
    }
    graph = Graph(network, weights)
    features = graph.input("features", (1, 1, 2), trt.bfloat16)
    graph.output(graph.linear(features, "projection", 1), "result")
    config = builder.create_builder_config()
    plan = builder.build_serialized_network(network, config)
    assert plan is not None
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    context = engine.create_execution_context()

    features = torch.tensor([[[1.0, 2.0 ** -8]]], device="cuda", dtype=torch.bfloat16)
    result = torch.empty((1, 1, 1), device="cuda", dtype=torch.float32)
    assert context.set_tensor_address("features", features.data_ptr())
    assert context.set_tensor_address("result", result.data_ptr())
    stream = torch.cuda.current_stream()
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    assert result.item() == 2.0 ** -8


@pytest.mark.trt
def test_qwen_text_rotary_rounds_reference_coefficients():
    import tensorrt as trt
    import torch

    from families.longcat_image.conditioning import _text_rotary
    from families.longcat_image.graph import Graph

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    graph = Graph(network, {})
    values = graph.input("values", (1, 1, 1, 2), trt.bfloat16)
    cosine = graph.constant(np.full((1, 1, 1, 2), 0.5 + 2 ** -10, dtype=np.float32))
    sine = graph.constant(np.full((1, 1, 1, 2), 0.5, dtype=np.float32))
    graph.output(_text_rotary(graph, values, cosine, sine), "result")
    config = builder.create_builder_config()
    plan = builder.build_serialized_network(network, config)
    assert plan is not None
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    context = engine.create_execution_context()

    inp = torch.ones((1, 1, 1, 2), device="cuda", dtype=torch.bfloat16)
    output = torch.empty_like(inp, dtype=torch.float32)
    assert context.set_tensor_address("values", inp.data_ptr())
    assert context.set_tensor_address("result", output.data_ptr())
    stream = torch.cuda.current_stream()
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    assert output.flatten().tolist() == [0.0, 1.0]


@pytest.mark.trt
def test_denoiser_attention_allows_tensorrt_to_select_lowering():
    import tensorrt as trt
    import torch

    from families.longcat_image.graph import Graph

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))

    class AttentionTrace:
        def __getattr__(self, name):
            return getattr(network, name)

        def add_attention(self, *args):
            self.layer = network.add_attention(*args)
            return self.layer

    traced = AttentionTrace()
    graph = Graph(traced, {})
    # Default profile has 8,192 image tokens and 838 conditioning tokens.
    shape = (1, 24, 9030, 128)
    q, k, v = (graph.input(name, shape, trt.bfloat16) for name in ("q", "k", "v"))
    graph.output(graph.attention(q, k, v), "result")
    assert traced.layer.decomposable
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 16 * 2**30)
    plan = builder.build_serialized_network(network, config)
    assert plan is not None
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    context = engine.create_execution_context()

    rng = torch.Generator(device="cuda").manual_seed(394)
    q, k, v = (torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=rng) for _ in range(3))
    result = torch.empty(shape, device="cuda", dtype=torch.float32)
    for name, tensor in (("q", q), ("k", k), ("v", v), ("result", result)):
        assert context.set_tensor_address(name, tensor.data_ptr())
    stream = torch.cuda.current_stream()
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()

    query_rows = [0, shape[2] // 2, shape[2] - 1]
    scaled = (q[:, :, query_rows].float() * (128 ** -0.5)).to(torch.bfloat16).float()
    expected = (scaled @ k.float().transpose(-1, -2)).softmax(dim=-1) @ v.float()
    assert torch.isfinite(result).all()
    torch.testing.assert_close(result[:, :, query_rows], expected, atol=2e-3, rtol=1e-2)

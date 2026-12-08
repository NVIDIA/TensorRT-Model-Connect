# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify the numerical boundaries that must remain wide in a BF16 engine."""

import numpy as np
import pytest

pytestmark = [pytest.mark.gpu, pytest.mark.trt]


def _evaluate(trt, torch, network, builder, inputs):
    logger = trt.Logger(trt.Logger.WARNING)
    config = builder.create_builder_config()
    config.clear_flag(trt.BuilderFlag.TF32)
    plan = builder.build_serialized_network(network, config)
    assert plan is not None
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    result = torch.empty(
        tuple(engine.get_tensor_shape("result")), device="cuda", dtype=torch.float32
    )
    for name, tensor in {**inputs, "result": result}.items():
        assert context.set_tensor_address(name, tensor.data_ptr())
    stream = torch.cuda.current_stream()
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    return result.cpu()


def test_vae_attention_uses_fp32_at_the_real_key_count():
    import tensorrt as trt
    import torch

    from families.hunyuandit.graph_ops import Graph
    from families.hunyuandit.vae_builder import _decoder_attention

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    graph = Graph(network, "bf16")
    q = network.add_input("q", trt.bfloat16, (1, 1, 512))
    k = network.add_input("k", trt.bfloat16, (1, 16384, 512))
    v = network.add_input("v", trt.bfloat16, (1, 16384, 512))
    output = graph.cast(_decoder_attention(graph, q, k, v), trt.float32)
    output.name = "result"
    network.mark_output(output)

    softmax = [
        network.get_layer(i)
        for i in range(network.num_layers)
        if network.get_layer(i).type == trt.LayerType.SOFTMAX
    ]
    assert len(softmax) == 1
    assert softmax[0].get_input(0).dtype == trt.float32
    assert softmax[0].get_output(0).dtype == trt.float32

    query = torch.zeros((1, 1, 512), device="cuda", dtype=torch.bfloat16)
    key = torch.zeros((1, 16384, 512), device="cuda", dtype=torch.bfloat16)
    value = torch.full_like(key, 0.25)
    query[:, :, :2] = 1024
    key[:, :8192, 0] = 1024
    key[:, :8192, 1] = -1024
    key[:, 8192:, 0] = 1024
    key[:, 8192:, 1] = -1016
    value[:, 8192:] = 0.75
    actual = _evaluate(trt, torch, network, builder, {"q": query, "k": key, "v": value})
    np.testing.assert_array_equal(actual.numpy(), np.full((1, 1, 512), 0.75, dtype=np.float32))


def test_rotary_quarter_turn_preserves_each_token_and_head():
    import tensorrt as trt
    import torch

    from families.hunyuandit.dit_builder import _rotary
    from families.hunyuandit.graph_ops import Graph

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    graph = Graph(network, "bf16")
    shape = (1, 2, 3, 8)
    x = network.add_input("x", trt.bfloat16, shape)
    zeros = graph.constant(np.zeros((1, 1, 3, 8), dtype=np.float32), trt.float32)
    ones = graph.constant(np.ones((1, 1, 3, 8), dtype=np.float32), trt.float32)
    output = graph.cast(_rotary(graph, x, zeros, ones), trt.float32)
    output.name = "result"
    network.mark_output(output)

    values = np.arange(1, 49, dtype=np.float32).reshape(shape)
    pairs = values.reshape(1, 2, 3, 4, 2)
    expected = np.stack([-pairs[..., 1], pairs[..., 0]], axis=-1).reshape(shape)
    tensor = torch.from_numpy(values).to(device="cuda", dtype=torch.bfloat16)
    actual = _evaluate(trt, torch, network, builder, {"x": tensor})
    np.testing.assert_array_equal(actual.numpy(), expected)


def test_denoiser_attention_uses_fp32_with_88_channels_and_4096_keys():
    import tensorrt as trt
    import torch

    from families.hunyuandit.dit_builder import _attend
    from families.hunyuandit.graph_ops import Graph

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    graph = Graph(network, "bf16")
    q = network.add_input("q", trt.bfloat16, (1, 1, 1, 88))
    k = network.add_input("k", trt.bfloat16, (1, 1, 4096, 88))
    v = network.add_input("v", trt.bfloat16, (1, 1, 4096, 88))
    result = graph.cast(_attend(graph, q, k, v), trt.float32)
    result.name = "result"
    network.mark_output(result)

    softmax = [
        network.get_layer(i)
        for i in range(network.num_layers)
        if network.get_layer(i).type == trt.LayerType.SOFTMAX
    ]
    assert len(softmax) == 1
    assert softmax[0].get_input(0).dtype == trt.float32
    assert softmax[0].get_output(0).dtype == trt.float32
    query = torch.zeros((1, 1, 1, 88), device="cuda", dtype=torch.bfloat16)
    key = torch.zeros((1, 1, 4096, 88), device="cuda", dtype=torch.bfloat16)
    value = torch.full_like(key, 0.25)
    query[..., :2] = 1024
    key[..., 0] = 1024
    key[..., :2048, 1] = -1024
    key[..., 2048:, 1] = -1016
    value[..., 2048:, :] = 0.75
    actual = _evaluate(trt, torch, network, builder, {"q": query, "k": key, "v": value})
    np.testing.assert_array_equal(actual.numpy(), np.full((1, 1, 88), 0.75, dtype=np.float32))


def test_t5_attention_applies_relative_bias_before_fp32_softmax():
    import tensorrt as trt
    import torch

    from families.hunyuandit.graph_ops import Graph
    from families.hunyuandit.t5_builder import _t5_attention

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    graph = Graph(network, "bf16")
    q = network.add_input("q", trt.bfloat16, (1, 1, 1, 64))
    k = network.add_input("k", trt.bfloat16, (1, 1, 256, 64))
    v = network.add_input("v", trt.bfloat16, (1, 1, 256, 64))
    relative = np.zeros((1, 1, 1, 256), dtype=np.float32)
    relative[..., 128:] = np.log(3)
    bias = graph.constant(relative, trt.float32)
    result = graph.cast(_t5_attention(graph, q, k, v, bias), trt.float32)
    result.name = "result"
    network.mark_output(result)

    softmax = [
        network.get_layer(i)
        for i in range(network.num_layers)
        if network.get_layer(i).type == trt.LayerType.SOFTMAX
    ]
    assert len(softmax) == 1
    assert softmax[0].get_input(0).dtype == softmax[0].get_output(0).dtype == trt.float32
    query = torch.zeros((1, 1, 1, 64), device="cuda", dtype=torch.bfloat16)
    key = torch.zeros((1, 1, 256, 64), device="cuda", dtype=torch.bfloat16)
    value = torch.zeros_like(key)
    value[..., 128:, :] = 1.0
    actual = _evaluate(trt, torch, network, builder, {"q": query, "k": key, "v": value})
    np.testing.assert_array_equal(actual.numpy(), np.full((1, 1, 1, 64), 0.75, dtype=np.float32))

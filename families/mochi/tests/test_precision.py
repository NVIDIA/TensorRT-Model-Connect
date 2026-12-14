# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP32 accumulation boundaries in the strongly typed BF16 Mochi graph."""

from types import SimpleNamespace

import ml_dtypes
import numpy as np
import pytest

pytestmark = [pytest.mark.gpu, pytest.mark.trt]


@pytest.fixture
def gpu():
    torch = pytest.importorskip("torch")
    trt = pytest.importorskip("tensorrt")
    if not torch.cuda.is_available():
        pytest.skip("Mochi engine regression tests require CUDA")
    from families.mochi.graph_ops import Graph

    return SimpleNamespace(torch=torch, trt=trt, graph=Graph)


def _evaluate(gpu, source, define):
    trt, torch = gpu.trt, gpu.torch
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    config = builder.create_builder_config()
    config.clear_flag(trt.BuilderFlag.TF32)
    graph = gpu.graph(network, "bf16")
    fp32_input = network.add_input("input", trt.float32, source.shape)
    bf16_input = graph.cast(fp32_input, trt.bfloat16)
    output = graph.cast(define(graph, bf16_input), trt.float32)
    output.name = "output"
    network.mark_output(output)
    plan = builder.build_serialized_network(network, config)
    assert plan is not None
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    assert engine is not None
    context = engine.create_execution_context()
    source_gpu = torch.as_tensor(source, device="cuda")
    output_gpu = torch.empty(tuple(output.shape), device="cuda", dtype=torch.float32)
    assert context.set_tensor_address("input", source_gpu.data_ptr())
    assert context.set_tensor_address("output", output_gpu.data_ptr())
    stream = torch.cuda.current_stream()
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    return output_gpu.cpu().numpy()


def test_linear_accumulates_and_adds_bias_before_bf16_rounding(gpu):
    source = np.ones((1, 1, 8), np.float32)
    weight = np.array([[1024, 3, 0, 0, 0, 0, 0, 0]], np.float32)
    bias = np.array([-1024], np.float32)
    actual = _evaluate(gpu, source, lambda graph, x: graph.linear(x, weight, bias))
    rounded_product = np.asarray(source @ weight.T, dtype=ml_dtypes.bfloat16).astype(np.float32)
    assert (rounded_product + bias).item() == 0
    assert actual.item() == 3


def test_modulated_rms_scales_before_rounding(gpu):
    from families.mochi.transformer_builder import _rms_modulated

    x = np.array([[[1.0, 1.015625, 0.96875, -1.046875]]], np.float32)
    scale = np.float32(0.373046875)
    normalized = x / np.sqrt(np.mean(x**2, axis=-1, keepdims=True) + 1e-6)
    expected = (normalized * scale).astype(ml_dtypes.bfloat16).astype(np.float32)
    early_round = normalized.astype(ml_dtypes.bfloat16).astype(np.float32) * scale
    assert not np.array_equal(expected, early_round.astype(ml_dtypes.bfloat16).astype(np.float32))
    actual = _evaluate(
        gpu, x, lambda graph, z: _rms_modulated(graph, z, graph.scalar(scale, z), scale=False)
    )
    np.testing.assert_array_equal(actual, expected)


def test_vae_group_norm_does_not_mix_frames(gpu):
    from families.mochi.vae_builder import _normalize_frames

    gamma = np.ones(32, np.float32)
    beta = np.zeros(32, np.float32)
    source = np.broadcast_to(
        np.array([-1, 1, 31, 33], np.float32).reshape(1, 1, 2, 1, 2), (1, 32, 2, 1, 2)
    ).copy()
    separate = np.broadcast_to(np.array([-1, 1], np.float32), source.shape)
    actual = _evaluate(gpu, source, lambda graph, x: _normalize_frames(graph, x, gamma, beta))
    np.testing.assert_array_equal(actual, separate)


def test_attention_mask_prefix_stays_float32_in_a_bf16_graph(gpu):
    from families.mochi.transformer_builder import _prefix_mask

    source = np.array([[1, 0, 0]], dtype=np.float32)
    result = _evaluate(
        gpu, source, lambda graph, x: _prefix_mask(graph, graph.cast(x, gpu.trt.float32), 2)
    )
    np.testing.assert_array_equal(result, [[1, 1, 1, 0, 0]])


def test_vae_convolution_adds_bias_before_bf16_rounding(gpu):
    source = np.ones((1, 8, 2, 2, 2), np.float32)
    weight = np.zeros((8, 8, 1, 1, 1), np.float32)
    weight[:, 0, 0, 0, 0] = 1024
    weight[:, 1, 0, 0, 0] = 3
    bias = np.full(8, -1024, np.float32)
    assert float(ml_dtypes.bfloat16(1027)) - 1024 == 0
    actual = _evaluate(gpu, source, lambda graph, x: graph.conv3d(x, weight, bias))
    np.testing.assert_array_equal(actual, np.full_like(source, 3))


def test_caption_pool_rounds_token_products_before_fp32_reduction(gpu):
    from families.mochi.transformer_builder import _masked_token_mean

    x = np.array([[[1.0], [1.015625], [0.96875]]], np.float32)
    actual = _evaluate(
        gpu,
        x,
        lambda graph, z: _masked_token_mean(
            graph, z, graph.constant(np.ones((1, 3), np.float32), gpu.trt.float32)
        ),
    )
    assert float(ml_dtypes.bfloat16(x.mean())) == 0.99609375
    assert actual.item() == 1.0


def test_adaptive_output_norm_matches_bf16_affine_rounding(gpu):
    from families.mochi.transformer_builder import _output_affine

    x = np.array([[[1.0, 1.015625, 0.96875, -1.046875]]], np.float32)
    actual = _evaluate(
        gpu,
        x,
        lambda graph, z: _output_affine(
            graph, z, graph.scalar(0.373046875, z), graph.scalar(0.16796875, z)
        ),
    )
    np.testing.assert_array_equal(actual, [[[0.96875, 0.99609375, 0.91796875, -2.21875]]])


def test_swiglu_uses_bf16_silu_output_for_the_product(gpu):
    from families.mochi.transformer_builder import _swiglu_product

    x = np.array([[[0.375]]], np.float32)
    actual = _evaluate(gpu, x, lambda graph, z: _swiglu_product(graph, z, graph.scalar(0.75, z)))
    assert actual.item() == 0.1904296875


def test_patch_projection_rounds_the_convolution_before_adding_bias(gpu):
    from families.mochi.transformer_builder import _patch_projection

    patches = np.array([[[1024.0, 3.0]]], dtype=np.float32)
    kernel = np.array([[1.0, 1.0]], dtype=np.float32)
    bias = np.array([-1024.0], dtype=np.float32)
    expected = np.zeros((1, 1, 1), dtype=np.float32)
    actual = _evaluate(gpu, patches, lambda graph, x: _patch_projection(graph, x, kernel, bias))
    np.testing.assert_array_equal(actual, expected)

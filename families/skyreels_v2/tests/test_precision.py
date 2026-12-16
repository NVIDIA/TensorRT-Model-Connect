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
    key, value, mask = _masked_attention_inputs(graph, [[4096.0, 0.0], [4096.0, 1.0]])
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


def test_umt5_gelu_rounds_the_square_before_finishing_the_cube():
    import tensorrt as trt
    import torch
    from transformers.activations import NewGELUActivation

    from families.skyreels_v2.graph import Graph
    from families.skyreels_v2.text_encoder import _gelu_new_bf16

    source = np.array([[2.734375, -2.734375, -2.125]], dtype=np.float32)
    graph = Graph(verbose=False)
    inputs = graph.net.add_input("input", trt.float32, source.shape)
    graph.mark(_gelu_new_bf16(graph, graph.cast(inputs, trt.bfloat16)), "output")
    reference = (
        NewGELUActivation()(torch.from_numpy(source).cuda().bfloat16()).float().cpu().numpy()
    )
    np.testing.assert_array_equal(_forward(graph, source), reference)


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


def test_umt5_rounds_position_bias_and_probabilities_at_reference_boundaries():
    import ml_dtypes
    import tensorrt as trt

    from families.skyreels_v2.graph import Graph
    from families.skyreels_v2.text_encoder import _attention_values

    source = np.zeros((1, 1, 1, 2), dtype=np.float32)
    graph = Graph(verbose=False)
    query = graph.net.add_input("input", trt.float32, source.shape)
    key, value, mask = _masked_attention_inputs(graph, [[0.0, 0.0], [0.0, 0.0]])
    biases = np.zeros((1, 1, 1, 512), dtype=np.float32)
    biases[..., 1] = 1.00390625
    bias = graph.constant(biases)
    result = _attention_values(graph, graph.cast(query, trt.bfloat16), key, value, bias, mask)
    graph.mark(result, "output")
    # BF16 rounds the bias midpoint to 1 and stores the softmax output.
    expected = ml_dtypes.bfloat16(1.0 / (1.0 + np.exp(-1.0)))
    np.testing.assert_array_equal(_forward(graph, source), np.float32(expected))


def test_umt5_attention_rounds_dot_products_before_position_bias():
    import tensorrt as trt

    from families.skyreels_v2.graph import Graph
    from families.skyreels_v2.text_encoder import _attention_values

    source = np.ones((1, 1, 1, 2), dtype=np.float32)
    graph = Graph(verbose=False)
    query = graph.net.add_input("input", trt.float32, source.shape)
    key, value, mask = _masked_attention_inputs(graph, [[64.0, 0.0], [64.0, 0.25]])
    bias = graph.constant(np.full((1, 1, 1, 512), -64.0, dtype=np.float32), trt.bfloat16)
    result = _attention_values(graph, graph.cast(query, trt.bfloat16), key, value, bias, mask)
    graph.mark(result, "output")
    np.testing.assert_array_equal(_forward(graph, source), 0.5)


def _masked_attention_inputs(graph, keys):
    import tensorrt as trt

    key = np.zeros((1, 1, 512, 2), dtype=np.float32)
    value = np.zeros((1, 1, 512, 1), dtype=np.float32)
    mask = np.zeros((1, 1, 1, 512), dtype=np.int32)
    key[0, 0, :2] = keys
    value[0, 0, 1, 0] = 1.0
    mask[0, 0, 0, :2] = 1
    return (
        graph.constant(key, trt.bfloat16),
        graph.constant(value, trt.bfloat16),
        graph.cast(graph.constant(mask, trt.int32), trt.bool),
    )


def test_umt5_mask_excludes_large_dot_products():
    import tensorrt as trt

    from families.skyreels_v2.graph import Graph
    from families.skyreels_v2.text_encoder import _attention_values

    source = np.ones((1, 1, 1, 2), dtype=np.float32)
    graph = Graph(verbose=False)
    query = graph.net.add_input("input", trt.float32, source.shape)
    key = np.zeros((1, 1, 512, 2), dtype=np.float32)
    key[0, 0, 1, 0] = 3.3895313892515355e38
    value = np.zeros((1, 1, 512, 1), dtype=np.float32)
    value[0, 0, 1, 0] = 1.0
    mask = np.zeros((1, 1, 1, 512), dtype=np.int32)
    mask[0, 0, 0, 0] = 1
    result = _attention_values(
        graph,
        graph.cast(query, trt.bfloat16),
        graph.constant(key, trt.bfloat16),
        graph.constant(value, trt.bfloat16),
        graph.scalar(0.0, 4),
        graph.cast(graph.constant(mask, trt.int32), trt.bool),
    )
    graph.mark(result, "output")
    np.testing.assert_array_equal(_forward(graph, source), 0.0)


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


def test_patch_projection_matches_convolution_bias_rounding():
    import tensorrt as trt

    from families.skyreels_v2.denoiser import _patch_projection
    from families.skyreels_v2.graph import Graph

    source = np.zeros((5040, 64), dtype=np.float32)
    source[:, :2] = 1.0
    weight = np.zeros((5120, 64), dtype=np.float32)
    weight[:, :2] = [1.0, 1.0 / 256.0]
    bias = np.full(5120, -1.0, dtype=np.float32)
    graph = Graph(verbose=False)
    inputs = graph.net.add_input("input", trt.float32, source.shape)
    graph.mark(_patch_projection(graph, inputs, weight, bias), "output")
    np.testing.assert_array_equal(_forward(graph, source), 0.0)

    legacy = Graph(verbose=False)
    one_patch = source[:1]
    inputs = legacy.net.add_input("input", trt.float32, one_patch.shape)
    legacy.mark(legacy.linear(inputs, weight[:1], bias[:1]), "output")
    np.testing.assert_array_equal(_forward(legacy, one_patch), [[1.0 / 256.0]])


def test_dit_qk_norm_applies_affine_before_bf16_rounding():
    import ml_dtypes
    import tensorrt as trt

    from families.skyreels_v2.graph import Graph

    source = np.array([[1.0, 2.0, 3.0]], dtype=np.float32)
    weight = np.full(3, 0.515625, dtype=np.float32)
    normalized = source / np.sqrt(np.mean(source * source, axis=1, keepdims=True) + 1e-6)
    dtype = ml_dtypes.bfloat16
    reference = (normalized * weight).astype(dtype).astype(np.float32)
    early = (normalized.astype(dtype).astype(np.float32) * weight).astype(dtype).astype(np.float32)
    assert not np.array_equal(reference, early)
    graph = Graph(verbose=False)
    inputs = graph.net.add_input("input", trt.float32, source.shape)
    graph.mark(graph.rms_norm(inputs, weight, 1e-6, round_before_affine=False), "output")
    np.testing.assert_array_equal(_forward(graph, source), reference)


def test_dit_rotary_stores_fp32_products_before_cancellation():
    import ml_dtypes
    import tensorrt as trt

    from families.skyreels_v2.denoiser import _rope
    from families.skyreels_v2.graph import Graph

    source = np.tile(np.array([1.140625, 0.65234375], dtype=np.float32), 64)
    source = source.reshape(1, 1, 1, 128)
    cosine = np.full((1, 1, 64), 0.4987707, dtype=np.float32)
    sine = np.full((1, 1, 64), 0.86673397, dtype=np.float32)
    left, right = source[..., ::2], source[..., 1::2]
    reference = np.empty_like(source)
    reference[..., ::2] = left * cosine - right * sine
    reference[..., 1::2] = left * sine + right * cosine
    reference = reference.astype(ml_dtypes.bfloat16).astype(np.float32)

    graph = Graph(verbose=False)
    inputs = graph.net.add_input("input", trt.float32, source.shape)
    coefficients = (graph.constant(cosine), graph.constant(sine))
    graph.mark(_rope(graph, inputs, coefficients, "test_rope"), "output")
    np.testing.assert_array_equal(_forward(graph, source), reference)

    legacy = Graph(verbose=False)
    inputs = legacy.net.add_input("input", trt.float32, source.shape)
    layer = legacy.net.add_rotary_embedding(
        inputs, legacy.constant(cosine), legacy.constant(sine), True, 128
    )
    legacy.mark(legacy.cast(layer.get_output(0), trt.bfloat16), "output")
    assert not np.array_equal(_forward(legacy, source), reference)


def test_umt5_softmax_matches_reference_bf16_at_rounding_boundaries():
    import tensorrt as trt
    import torch

    from families.skyreels_v2.graph import Graph
    from families.skyreels_v2.precision import add_precision_layer

    rng = np.random.default_rng(161)
    source = rng.normal(0, 3, size=(1, 32, 256, 512)).astype(np.float32)
    source = torch.from_numpy(source).bfloat16().float().numpy()
    reference = torch.from_numpy(source).cuda().softmax(-1).bfloat16().float().cpu().numpy()

    graph = Graph(verbose=False)
    logits = graph.net.add_input("input", trt.float32, source.shape)
    graph.mark(add_precision_layer(graph, "softmax", [logits], "test_softmax"), "output")
    np.testing.assert_array_equal(_forward(graph, source), reference)

    legacy = Graph(verbose=False)
    input_tensor = legacy.net.add_input("input", trt.float32, source.shape)
    op = legacy.net.add_softmax(input_tensor)
    op.axes = 1 << 3
    legacy.mark(legacy.cast(op.get_output(0), trt.bfloat16), "output")
    assert not np.array_equal(_forward(legacy, source), reference)


def test_dit_attention_scales_logits_without_rounding_query():
    import tensorrt as trt
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel

    from families.skyreels_v2.graph import Graph
    from families.skyreels_v2.precision import add_precision_layer

    shape = (1, 40, 128, 128)
    source = np.random.default_rng(191).normal(size=(3, *shape)).astype(np.float32)
    q, k, v = torch.from_numpy(source).cuda().bfloat16()
    with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
        reference = torch.nn.functional.scaled_dot_product_attention(q, k, v).float().cpu().numpy()

    def operands(graph):
        source_tensor = graph.net.add_input("input", trt.float32, source.shape)
        return [
            graph.cast(
                graph.reshape(
                    graph.net.add_slice(
                        source_tensor, (i, 0, 0, 0, 0), (1, *shape), (1, 1, 1, 1, 1)
                    ).get_output(0),
                    shape,
                ),
                trt.bfloat16,
            )
            for i in range(3)
        ]

    graph = Graph(verbose=False)
    graph.mark(add_precision_layer(graph, "attention", operands(graph), "test_sdpa"), "output")
    np.testing.assert_array_equal(_forward(graph, source), reference)

    old = Graph(verbose=False)
    q_trt, k_trt, v_trt = operands(old)
    scaled = old.product(old.cast(q_trt, trt.float32), old.scalar(1.0 / math.sqrt(shape[-1]), 4))
    op = old.net.add_attention(
        old.cast(scaled, trt.bfloat16), k_trt, v_trt, trt.AttentionNormalizationOp.SOFTMAX, False
    )
    op.decomposable = False
    old.mark(op.get_output(0), "output")
    assert not np.array_equal(_forward(old, source), reference)

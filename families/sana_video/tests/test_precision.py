# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run small network seams that isolate precision-sensitive TensorRT operations."""

import numpy as np
import pytest

pytestmark = [pytest.mark.gpu, pytest.mark.trt]


def _forward(inputs, define, precision="fp32"):
    import tensorrt as trt
    import torch

    from families.sana_video.graph import Graph

    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    graph = Graph(network, precision)
    values = {name: tensor.contiguous().cuda() for name, tensor in inputs.items()}
    types = {torch.float32: trt.float32, torch.bfloat16: trt.bfloat16, torch.float16: trt.float16}
    tensors = {
        name: network.add_input(name, types[tensor.dtype], tuple(tensor.shape))
        for name, tensor in values.items()
    }
    result = graph.cast(define(graph, **tensors), trt.float32)
    result.name = "result"
    network.mark_output(result)
    config = builder.create_builder_config()
    config.clear_flag(trt.BuilderFlag.TF32)
    blob = builder.build_serialized_network(network, config)
    assert blob is not None
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(blob)
    assert engine is not None
    context = engine.create_execution_context()
    stream = torch.cuda.current_stream()
    output = torch.empty(
        tuple(context.get_tensor_shape("result")), device="cuda", dtype=torch.float32
    )
    for name, value in {**values, "result": output}.items():
        assert context.set_tensor_address(name, value.data_ptr())
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    return output.cpu().numpy()


def test_linear_attention_keeps_denominator_in_fp32():
    import tensorrt as trt
    import torch

    from families.sana_video.transformer import _linear_attention

    shape = (1, 1, 1024, 2)
    query = torch.ones(shape, dtype=torch.float16)
    query[:, :, 0] = 0
    key = torch.full(shape, 128.0, dtype=torch.float16)
    value = torch.full(shape, 3.0, dtype=torch.float16)

    def define(graph, q, k, v):
        rope_shape = (1, 1, 1024, 1)
        rotary = tuple(
            graph.constant(np.full(rope_shape, item), trt.float32) for item in (1.0, 0.0)
        )
        return _linear_attention(graph, q, k, v, rotary)

    expected = np.full(shape, 3.0, dtype=np.float32)
    expected[:, :, 0] = 0.0
    actual = _forward({"q": query, "k": key, "v": value}, define, "fp16")
    assert np.isfinite(actual).all()
    np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=0.0)


@pytest.mark.parametrize("kind", ["layer", "rms"])
def test_normalization_avoids_squaring_large_finite_values(kind):
    import torch

    values = torch.tensor([[1e20, -1e20, 1e20, -1e20]], dtype=torch.bfloat16)

    def define(graph, x):
        if kind == "layer":
            return graph.layer_norm(x, None, None, 1e-6)
        return graph.rms_norm(x, None, 1e-6)

    # An unscaled FP32 square overflows before the reduction. Normalized
    # magnitudes must be one in both cases; finite zeros also fail.
    expected = np.array([[1, -1, 1, -1]], dtype=np.float32)
    actual = _forward({"x": values}, define, "bf16")
    np.testing.assert_array_equal(actual, expected)


def test_output_modulation_broadcasts_single_timestep_embedding():
    import torch

    from families.sana_video.transformer import _modulation

    table = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)

    def define(graph, embedding):
        return graph.concat(_modulation(graph, embedding, table), 1)

    result = _forward({"embedding": torch.tensor([[10.0, 20.0]])}, define)
    np.testing.assert_array_equal(result, np.array([[[11, 22], [13, 24]]], dtype=np.float32))


def test_layer_norm_large_constant_row_returns_affine_bias():
    import torch

    values = torch.full((1, 4), 1e20, dtype=torch.bfloat16)
    bias = np.array([0.5, 1.0, -0.5, 0.0], dtype=np.float32)
    actual = _forward({"x": values}, lambda g, x: g.layer_norm(x, None, bias, 1e-6), "bf16")
    np.testing.assert_array_equal(actual, bias[None])


def test_bf16_linear_attention_and_modulation_round_once_to_bf16():
    import tensorrt as trt
    import torch

    from families.sana_video.transformer import _affine, _linear_attention

    shape = (1, 2, 64, 4)
    generator = torch.Generator().manual_seed(0)
    query, key, value = (torch.rand(shape, generator=generator).bfloat16() for _ in range(3))

    def attention(graph, q, k, v):
        rope_shape = (1, 1, 64, 2)
        rotary = tuple(
            graph.constant(np.full(rope_shape, item), trt.float32) for item in (1.0, 0.0)
        )
        result = _linear_attention(graph, q, k, v, rotary)
        assert result.dtype == trt.bfloat16
        return result

    q, k, v = (item.float().relu() for item in (query, key, value))
    expected = (q @ (k.transpose(-1, -2) @ v)) / (q @ k.sum(2, keepdim=True).transpose(-1, -2))
    actual = _forward({"q": query, "k": key, "v": value}, attention, "bf16")
    np.testing.assert_allclose(actual, expected.bfloat16().float().numpy(), rtol=1e-2, atol=1e-3)

    def modulate(graph, x, shift, scale):
        result = _affine(graph, x, shift, scale)
        assert result.dtype == trt.bfloat16
        return result

    x = torch.tensor([[[1.0, 3.0, 5.0, 7.0]]]).bfloat16()
    shift, scale = torch.full((1, 1, 4), 0.5), torch.full((1, 1, 4), 1.0)
    actual = _forward({"x": x, "shift": shift, "scale": scale}, modulate, "bf16")
    normalized = (np.array([1.0, 3.0, 5.0, 7.0]) - 4.0) / np.sqrt(5.0 + 1e-6)
    np.testing.assert_allclose(actual[0, 0], normalized * 2.0 + 0.5, rtol=1e-2)

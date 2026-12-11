# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Execute the family graph's accumulation and normalization boundaries."""

import ml_dtypes
import numpy as np
import pytest

pytestmark = [pytest.mark.gpu, pytest.mark.trt]


def _evaluate(build, arrays, *, fp32_inputs=False):
    import tensorrt as trt
    import torch

    from families.lumina.graph import Graph

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    graph = Graph(network, "bf16")
    trt_dtype = trt.float32 if fp32_inputs else trt.bfloat16
    torch_dtype = torch.float32 if fp32_inputs else torch.bfloat16
    inputs = {
        name: network.add_input(name, trt_dtype, array.shape) for name, array in arrays.items()
    }
    graph.output(build(graph, inputs), "result")
    config = builder.create_builder_config()
    config.clear_flag(trt.BuilderFlag.TF32)
    plan = builder.build_serialized_network(network, config)
    assert plan is not None
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    tensors = {
        name: torch.tensor(array, device="cuda", dtype=torch_dtype)
        for name, array in arrays.items()
    }
    result = torch.empty(
        tuple(engine.get_tensor_shape("result")), device="cuda", dtype=torch.float32
    )
    for name, tensor in {**tensors, "result": result}.items():
        assert context.set_tensor_address(name, tensor.data_ptr())
    stream = torch.cuda.current_stream()
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    return result.cpu().numpy()


def test_attention_preserves_small_relative_logits_at_profile_width():
    query = np.zeros((1, 1, 1, 72), np.float32)
    key = np.zeros((1, 1, 4096, 72), np.float32)
    query[..., 0] = 1024
    query[..., 1] = 1
    key[..., 0] = 1024
    key[..., 2048:, 1] = 32
    values = np.full_like(key, 0.25)
    values[..., 2048:, :] = 0.75
    result = _evaluate(
        lambda g, xs: g.attention(xs["q"], xs["k"], xs["v"]),
        {"q": query, "k": key, "v": values},
    )
    # A BF16 score tensor rounds the two groups to the same logit.
    assert result.shape == query.shape
    np.testing.assert_allclose(result, 0.25 + 0.5 / (1 + np.exp(-32 / np.sqrt(72))), atol=0.002)


@pytest.mark.parametrize("kind", ["rms", "layer", "group"])
def test_normalization_does_not_square_unscaled_bf16_values(kind):
    values = np.tile(np.array([-1e23, 1e23], dtype=np.float32), 16).reshape(1, 1, 1, 32)

    # Naive FP32 squaring already overflows. All three reductions must return
    # unit magnitudes when they normalize these finite symmetric inputs.
    def build(g, xs):
        x = xs["x"]
        if kind == "rms":
            return g.rms_norm(x, None, 1e-5)
        if kind == "layer":
            return g.layer_norm(x, 1e-5)
        return g.group_norm(x, 1, np.ones(1), np.zeros(1), 1e-5)

    np.testing.assert_array_equal(_evaluate(build, {"x": values}), np.sign(values))


def test_swiglu_retains_small_residual_after_wide_projection():
    gate = np.array([[[1.0, 1.0]]], dtype=np.float32)
    value = np.array([[[1024.0, 1020.0]]], dtype=np.float32)

    def build(g, xs):
        product = g.swiglu(xs["gate"], xs["value"])
        return g.linear(product, np.array([[1, -1]], dtype=ml_dtypes.bfloat16))

    expected = 4 / (1 + np.exp(-1))
    np.testing.assert_allclose(
        _evaluate(build, {"gate": gate, "value": value}), expected, atol=0.001
    )


def test_dit_rms_norm_rounds_before_the_affine_weight():
    import torch
    from diffusers.models.normalization import RMSNorm

    values = np.array([[[0.5, 1.5, 3.5, 7.5]]], dtype=np.float32)
    weights = np.array([0.9, 1.1, 2.25, 3.125], dtype=ml_dtypes.bfloat16)

    class Weights:
        def get(self, name, shape):
            assert name == "dit.weight" and shape == weights.shape
            return weights

    layer = RMSNorm(4, eps=1e-5).to(dtype=torch.bfloat16)
    tensor = torch.tensor(values, dtype=torch.bfloat16)
    with torch.no_grad():
        layer.weight.copy_(torch.tensor(weights.astype(np.float32)))
        expected = layer(tensor).float().numpy()
        normalized = tensor.float() * torch.rsqrt(
            tensor.float().square().mean(-1, keepdim=True) + 1e-5
        )
        rounded_after_weight = (
            (normalized * layer.weight.float()).to(torch.bfloat16).float().numpy()
        )
    assert np.any(expected != rounded_after_weight)
    result = _evaluate(
        lambda g, xs: g.norm(xs["x"], Weights(), "dit", 1e-5, rms=True), {"x": values}
    )
    np.testing.assert_array_equal(result, expected)


def test_gemma_uses_exact_gelu_from_pinned_transformers_config():
    import torch
    from torch.nn.functional import gelu

    from families.lumina.text_encoder import _mlp

    values = np.array([[[-2.0, -1.0, 1.0, 2.0]]], dtype=np.float32)
    tensor = torch.tensor(values)
    expected = gelu(tensor, approximate="none").numpy()
    assert np.max(np.abs(gelu(tensor, approximate="tanh").numpy() - expected)) > 1e-4

    class Weights:
        def get(self, name, shape):
            assert shape == (4, 4)
            if name == "mlp.up_proj.weight":
                return np.diag([-0.5, -1, 1, 0.5]).astype(ml_dtypes.bfloat16)
            assert name in ("mlp.gate_proj.weight", "mlp.down_proj.weight")
            return np.eye(4, dtype=np.float32).astype(ml_dtypes.bfloat16)

    result = _evaluate(lambda g, xs: _mlp(g, xs["x"], Weights(), "mlp", 4), {"x": values})
    np.testing.assert_allclose(result, expected, atol=2e-6, rtol=0)


def test_vae_attention_uses_fp32_with_one_head_and_16384_keys():
    # Scores retain a small residual next to a large common product. FP16
    # score materialization overflows before softmax can subtract the maximum.
    query = np.zeros((1, 1, 512), dtype=np.float32)
    key = np.zeros((1, 16384, 512), dtype=np.float32)
    query[..., 0] = 1600
    query[..., 1] = 1
    key[..., 0] = 1600
    # The second group's FP32 dot product differs by 1600 - 1504.
    # BF16 rounds 1601 to 1600 and reverses the ordering.
    key[:, 8192:, 0] = 1601
    key[:, 8192:, 1] = -1504
    values = np.full_like(key, 0.25)
    values[:, 8192:, :] = 0.75
    result = _evaluate(
        lambda g, xs: g.attention(xs["q"], xs["k"], xs["v"]),
        {"q": query, "k": key, "v": values},
        fp32_inputs=True,
    )
    assert result.shape == query.shape
    np.testing.assert_allclose(result, 0.25 + 0.5 / (1 + np.exp(-96 / np.sqrt(512))), atol=0.002)

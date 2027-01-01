# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Precision regression tests for I-JEPA graph math and attention scaling."""

from __future__ import annotations

import math

import numpy as np
import pytest


def _exact_gelu_np(x: np.ndarray) -> np.ndarray:
    vec_erf = np.vectorize(math.erf, otypes=[np.float64])
    x64 = x.astype(np.float64)
    return (0.5 * x64 * (1.0 + vec_erf(x64 / math.sqrt(2.0)))).astype(np.float32)


def _tanh_gelu_np(x: np.ndarray) -> np.ndarray:
    x64 = x.astype(np.float64)
    inner = math.sqrt(2.0 / math.pi) * (x64 + 0.044715 * (x64**3))
    return (0.5 * x64 * (1.0 + np.tanh(inner))).astype(np.float32)


def test_exact_gelu_separates_from_tanh_approximation():
    xs = np.linspace(-3.0, 3.0, 121, dtype=np.float32)
    diff = float(np.max(np.abs(_exact_gelu_np(xs) - _tanh_gelu_np(xs))))
    assert diff > 4e-4


@pytest.mark.gpu
@pytest.mark.trt
def test_trt_exact_gelu_matches_erf_not_tanh():
    trt = pytest.importorskip("tensorrt")
    torch = pytest.importorskip("torch")
    assert torch.cuda.is_available(), "TRT precision regression requires CUDA"

    from families.ijepa import graph as g

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    config = builder.create_builder_config()
    config.builder_optimization_level = 3
    config.clear_flag(trt.BuilderFlag.TF32)

    xs = np.linspace(-3.0, 3.0, 121, dtype=np.float32)
    inp = network.add_input("x", trt.float32, (121,))
    out = g.add_gelu(network, inp)
    out.name = "y"
    network.mark_output(out)
    plan = builder.build_serialized_network(network, config)
    assert plan is not None

    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    ctx = engine.create_execution_context()
    x_dev = torch.from_numpy(xs).cuda()
    y_dev = torch.empty_like(x_dev)
    ctx.set_tensor_address("x", x_dev.data_ptr())
    ctx.set_tensor_address("y", y_dev.data_ptr())
    stream = torch.cuda.current_stream()
    assert ctx.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    actual = y_dev.cpu().numpy()

    exact_err = float(np.max(np.abs(actual - _exact_gelu_np(xs))))
    tanh_err = float(np.max(np.abs(actual - _tanh_gelu_np(xs))))
    assert exact_err < 1e-6
    assert tanh_err > 4e-4


@pytest.mark.gpu
@pytest.mark.trt
def test_trt_centered_layernorm_avoids_catastrophic_cancellation():
    """Centered LayerNorm variance E[(x - mu)^2] stays accurate where E[x^2] - mu^2 fails."""
    trt = pytest.importorskip("tensorrt")
    torch = pytest.importorskip("torch")
    assert torch.cuda.is_available(), "TRT precision regression requires CUDA"

    from families.ijepa import graph as g

    seq, width = 4, 64
    eps = 1e-6
    rng = np.random.default_rng(0)
    delta = rng.standard_normal((seq, width)).astype(np.float32)
    # Large DC offset: 1e4^2 = 1e8 has float32 ULP = 8.0, wiping out O(1) variance in E[x^2] - mu^2.
    x_np = (np.float32(1e4) + delta).astype(np.float32)
    gamma = np.ones((width,), dtype=np.float32)
    beta = np.zeros((width,), dtype=np.float32)

    # Confirm the uncentered formula fails badly on this input in float32.
    x32 = x_np
    mu32 = x32.mean(axis=-1, keepdims=True)
    uncentered_var = np.mean(x32 * x32, axis=-1, keepdims=True) - mu32 * mu32
    ref64 = x_np.astype(np.float64)
    ref_mu = ref64.mean(axis=-1, keepdims=True)
    ref_var = ((ref64 - ref_mu) ** 2).mean(axis=-1, keepdims=True)
    expected = ((ref64 - ref_mu) / np.sqrt(ref_var + eps)).astype(np.float32)
    assert float(np.max(np.abs(uncentered_var - ref_var))) > 1.0

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    config = builder.create_builder_config()
    config.builder_optimization_level = 3
    config.clear_flag(trt.BuilderFlag.TF32)

    x_in = network.add_input("x", trt.float32, (seq, width))
    out = g.add_layer_norm(network, x_in, gamma, beta, eps)
    out.name = "out"
    network.mark_output(out)
    plan = builder.build_serialized_network(network, config)
    assert plan is not None

    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    ctx = engine.create_execution_context()
    x_dev = torch.from_numpy(x_np).cuda()
    out_dev = torch.empty((seq, width), dtype=torch.float32, device="cuda")
    ctx.set_tensor_address("x", x_dev.data_ptr())
    ctx.set_tensor_address("out", out_dev.data_ptr())
    stream = torch.cuda.current_stream()
    assert ctx.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    actual = out_dev.cpu().numpy()

    assert np.isfinite(actual).all()
    # At 1e4, float32 ULP is 2^-10 (~9.8e-4), bounding mean(x) accuracy to ~1e-3,
    # while uncentered E[x^2] - mu^2 fails by >1.0 (or produces NaN).
    assert float(np.max(np.abs(actual - expected))) < 2e-3


@pytest.mark.gpu
@pytest.mark.trt
def test_fp16_plan_matches_fp32_plan(tmp_path):
    """The fp16 build keeps the residual stream, LayerNorm and GELU in FP32."""
    trt = pytest.importorskip("tensorrt")
    torch = pytest.importorskip("torch")
    assert torch.cuda.is_available(), "TRT precision regression requires CUDA"

    from families.ijepa.checkpoint import read_metadata, weight_shapes
    from families.ijepa.model import build_engine
    from families.ijepa.tests.test_config import _write_checkpoint

    _write_checkpoint(tmp_path, {"hidden_size": 64, "intermediate_size": 256}, write_weights=False)
    cfg = read_metadata(tmp_path)
    rng = np.random.default_rng(5)
    weights = {
        name: (
            1.0 + 0.1 * rng.standard_normal(shape)
            if name.endswith(("layernorm.weight", "before.weight", "after.weight"))
            else 0.1 * rng.standard_normal(shape)
        ).astype(np.float32)
        for name, shape in weight_shapes(cfg).items()
    }
    pixels = rng.uniform(-1.0, 1.0, (1, 3, cfg["input_image_h"], cfg["input_image_w"]))
    pixels = torch.from_numpy(pixels.astype(np.float32)).cuda()
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    outputs = {}
    for precision in ("fp32", "fp16"):
        engine = runtime.deserialize_cuda_engine(build_engine(weights, cfg, precision=precision))
        assert engine.get_tensor_dtype("pixel_values") == trt.float32
        assert engine.get_tensor_dtype("last_hidden_state") == trt.float32
        ctx = engine.create_execution_context()
        out = torch.empty((cfg["num_patches"], cfg["hidden_size"]), dtype=torch.float32, device="cuda")
        ctx.set_tensor_address("pixel_values", pixels.data_ptr())
        ctx.set_tensor_address("last_hidden_state", out.data_ptr())
        stream = torch.cuda.current_stream()
        assert ctx.execute_async_v3(stream.cuda_stream)
        stream.synchronize()
        outputs[precision] = out.cpu().numpy().astype(np.float64)
    half, full = outputs["fp16"], outputs["fp32"]
    assert np.isfinite(half).all()
    cosine = (half * full).sum(-1) / (np.linalg.norm(half, axis=-1) * np.linalg.norm(full, axis=-1))
    assert cosine.min() > 0.999
    assert float(np.max(np.abs(half - full))) < 0.05

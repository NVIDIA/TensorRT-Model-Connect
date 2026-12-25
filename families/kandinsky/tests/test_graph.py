# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from tools.variant_coverage import covers_variant


@pytest.mark.trt
@covers_variant(precision="fp32")
def test_clip_patch_projection_accepts_missing_bias():
    import tensorrt as trt

    from families.kandinsky.graph import Graph

    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    pixels = network.add_input("pixels", trt.float32, (1, 3, 4, 4))
    graph = Graph(network, {"patch.weight": np.ones((8, 3, 2, 2), dtype=np.float32)})
    tokens = graph.conv(pixels, "patch", stride=2)
    assert tuple(tokens.shape) == (1, 8, 2, 2)


def _block_weights():
    rng = np.random.default_rng(3)
    return {
        "norm.weight": rng.uniform(0.5, 1.5, 32).astype(np.float32),
        "norm.bias": rng.normal(0, 0.1, 32).astype(np.float32),
        "conv.weight": rng.normal(0, 0.06, (16, 32, 3, 3)).astype(np.float32),
        "conv.bias": rng.normal(0, 0.1, 16).astype(np.float32),
        "proj.weight": rng.normal(0, 0.1, (16, 16)).astype(np.float32),
        "proj.bias": rng.normal(0, 0.1, 16).astype(np.float32),
        "ln.weight": rng.uniform(0.5, 1.5, 16).astype(np.float32),
        "ln.bias": rng.normal(0, 0.1, 16).astype(np.float32),
    }


def _reference(weights, x):
    """GroupNorm, SiLU, 3x3 convolution, LayerNorm and linear of a resnet-attention step."""
    import torch
    import torch.nn.functional as F

    w = {name: torch.from_numpy(value).double() for name, value in weights.items()}
    y = F.group_norm(torch.from_numpy(x).double(), 8, w["norm.weight"], w["norm.bias"], 1e-5)
    y = F.conv2d(F.silu(y), w["conv.weight"], w["conv.bias"], padding=1)
    tokens = y.flatten(2).transpose(1, 2)
    tokens = F.layer_norm(tokens, (16,), w["ln.weight"], w["ln.bias"], 1e-5)
    return F.linear(tokens, w["proj.weight"], w["proj.bias"]).numpy()


def _run_block(weights, x, dtype, fp8_scales=None):
    import tensorrt as trt
    import torch

    from families.kandinsky.graph import Graph

    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    graph = Graph(network, weights, dtype, fp8_scales)
    y = graph.group_norm(graph.input("x", x.shape), "norm", 8)
    y = graph.conv(graph.silu(y), "conv", padding=1)
    tokens = graph.reshape(y, (1, 16, x.shape[2] * x.shape[3]), second=(0, 2, 1))
    graph.output(graph.linear(graph.norm(tokens, "ln"), "proj"), "y")
    config = builder.create_builder_config()
    config.clear_flag(trt.BuilderFlag.TF32)
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    plan = builder.build_serialized_network(network, config)
    assert plan is not None
    engine = trt.Runtime(logger).deserialize_cuda_engine(plan)
    if fp8_scales:
        inspector = engine.create_engine_inspector()
        layers = inspector.get_engine_information(trt.LayerInformationFormat.JSON)
        assert "FP8" in layers
    context = engine.create_execution_context()
    inputs = torch.from_numpy(x).cuda()
    outputs = torch.empty(tuple(engine.get_tensor_shape("y")), dtype=torch.float32, device="cuda")
    context.set_tensor_address("x", inputs.data_ptr())
    context.set_tensor_address("y", outputs.data_ptr())
    stream = torch.cuda.current_stream()
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    return outputs.cpu().numpy()


def _relative_error(dtype, fp8_scales=None):
    weights = _block_weights()
    x = np.random.default_rng(4).normal(0, 2, (1, 32, 8, 8)).astype(np.float32)
    expected = _reference(weights, x)
    actual = _run_block(weights, x, dtype, fp8_scales)
    assert actual.dtype == np.float32 and np.isfinite(actual).all()
    return float(np.abs(actual - expected).max() / np.abs(expected).max())


@pytest.mark.trt
@covers_variant(precision="fp32")
def test_fp32_block_matches_torch():
    import tensorrt as trt

    assert _relative_error(trt.float32) < 1e-4


@pytest.mark.trt
@covers_variant(precision="fp16")
def test_fp16_block_keeps_fp32_io_and_normalization():
    import tensorrt as trt

    assert _relative_error(trt.float16) < 1e-2


@pytest.mark.trt
@covers_variant(precision="fp16", quantization="fp8")
def test_fp8_convolution_uses_static_input_scale():
    import tensorrt as trt
    import torch
    import torch.nn.functional as F

    weights = _block_weights()
    x = np.random.default_rng(4).normal(0, 2, (1, 32, 8, 8)).astype(np.float32)
    w = {name: torch.from_numpy(value) for name, value in weights.items()}
    normalized = F.silu(
        F.group_norm(torch.from_numpy(x), 8, w["norm.weight"], w["norm.bias"], 1e-5)
    )
    scale = float(normalized.abs().max()) / 448
    assert _relative_error(trt.float16, {"conv": scale}) < 0.1

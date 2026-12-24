# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""TensorRT checks of the FP16 graph helpers on a GPU."""

from __future__ import annotations

import numpy as np
import pytest

from families.omdet_turbo.graph import FP16_MAX, INVERSE_SIGMOID_EPS, Graph

trt = pytest.importorskip("tensorrt")
torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="TensorRT tests need a GPU")


def _run(dtype, inputs: dict[str, np.ndarray], build) -> np.ndarray:
    """Build a strongly typed engine with FP32 inputs and one FP32 output, then run it."""
    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    g = Graph(network, dtype)
    tensors = {
        name: network.add_input(name, trt.float32, value.shape) for name, value in inputs.items()
    }
    out = g.cast(build(g, tensors), np.float32)
    out.name = "out"
    network.mark_output(out)
    config = builder.create_builder_config()
    config.clear_flag(trt.BuilderFlag.TF32)
    plan = builder.build_serialized_network(network, config)
    assert plan is not None
    engine = trt.Runtime(logger).deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    buffers = {
        name: torch.from_numpy(np.ascontiguousarray(value)).cuda() for name, value in inputs.items()
    }
    result = torch.empty(tuple(out.shape), dtype=torch.float32, device="cuda")
    for name, tensor in buffers.items():
        context.set_tensor_address(name, tensor.data_ptr())
    context.set_tensor_address("out", result.data_ptr())
    stream = torch.cuda.current_stream()
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    return result.cpu().numpy()


def test_fp16_layer_norm_keeps_fp32_statistics() -> None:
    """Deviations of 2000 square to 4e6, above the FP16 range; FP32 statistics stay exact."""
    rng = np.random.default_rng(3)
    x = (rng.standard_normal((2, 5, 64)) * 2000.0).astype(np.float32)
    gamma = rng.uniform(0.5, 1.5, 64).astype(np.float32)
    beta = rng.uniform(-0.5, 0.5, 64).astype(np.float32)

    out = _run(
        np.float16, {"x": x}, lambda g, t: g.layer_norm(g.to_compute(t["x"]), gamma, beta, 1e-5)
    )

    x64 = x.astype(np.float64)
    mean = x64.mean(-1, keepdims=True)
    ref = (x64 - mean) / np.sqrt(((x64 - mean) ** 2).mean(-1, keepdims=True) + 1e-5) * gamma + beta
    assert np.isfinite(out).all()
    np.testing.assert_allclose(out, ref, rtol=0.0, atol=1e-2)


def test_fp16_graph_saturates_constants_and_keeps_fp32_inverse_sigmoid() -> None:
    """Masks saturate to the FP16 range; box coordinates near 0 and 1 stay in FP32."""
    points = np.array([[0.0, 1.0e-7, 0.5, 1.0 - 1.0e-7, 1.0]], dtype=np.float32)

    def build(g, t):
        mask = g.cast(g.constant(np.full((1, 5), -1.0e9, dtype=np.float32)), np.float32)
        logits = g.inverse_sigmoid(t["points"], dtype=np.float32)
        return g.concat([mask, logits], axis=0)

    out = _run(np.float16, {"points": points}, build)
    assert np.all(out[0] == -FP16_MAX)
    clamped = np.clip(points[0].astype(np.float64), 0.0, 1.0)
    ref = np.log(
        np.maximum(clamped, INVERSE_SIGMOID_EPS) / np.maximum(1.0 - clamped, INVERSE_SIGMOID_EPS)
    )
    # log(1e5) = 11.5 does not fit an FP16 ratio (1e5 > 65504): the FP32 path keeps it finite.
    np.testing.assert_allclose(out[1], ref, rtol=1e-5, atol=1e-5)


def test_graph_rejects_unsupported_dtype() -> None:
    with pytest.raises(ValueError, match="Unsupported OmDet-Turbo graph dtype"):
        Graph(None, np.float64)

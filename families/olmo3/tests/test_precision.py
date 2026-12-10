# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Numerical regressions for the typed Olmo 3 graph."""

import pytest


@pytest.mark.gpu
@pytest.mark.trt
def test_rms_norm_preserves_bf16_large_rows_and_rounds_once():
    trt = pytest.importorskip("tensorrt")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")

    import numpy as np

    from families.olmo3.checkpoint import BF16
    from families.olmo3.graph import _Graph

    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    config = builder.create_builder_config()
    graph = _Graph(network, trt.bfloat16)
    source = network.add_input("x", trt.bfloat16, (2, 4))
    gamma = np.array([1.5, 0.828125, 1.125, 0.125], dtype=BF16)
    normalized = graph.rms_norm(source, gamma, 1e-6, 1)
    normalized.name = "y"
    network.mark_output(normalized)
    plan = builder.build_serialized_network(network, config)
    assert plan is not None
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    assert engine is not None
    ctx = engine.create_execution_context()
    x = torch.tensor(
        [[1e30, -2e30, 3e30, 1e30], [1.0, 1.25, -0.75, 0.25]], device="cuda", dtype=torch.bfloat16
    )
    y = torch.empty_like(x)
    assert ctx.set_tensor_address("x", x.data_ptr())
    assert ctx.set_tensor_address("y", y.data_ptr())
    assert ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    double = x.double()
    expected = double * torch.rsqrt(double.square().mean(dim=1, keepdim=True) + 1e-6)
    weight = torch.tensor(gamma.astype(np.float32), device="cuda").double()
    torch.testing.assert_close(y, (expected * weight).to(torch.bfloat16), rtol=0, atol=0)
    # Squaring the first row before rescaling destroys every nonzero component.
    assert not torch.isfinite(x[0].float().square()).all()

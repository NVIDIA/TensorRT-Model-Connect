# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest


@pytest.mark.gpu
@pytest.mark.trt
def test_fp32_rms_reduction_and_time_step():
    import numpy as np
    import tensorrt as trt
    import torch

    from families.mamba2.graph import DecoderGraph
    from families.mamba2.model import WhiffConfig

    assert torch.cuda.is_available(), "Mamba-2 precision validation requires CUDA"
    config = WhiffConfig(4, 4, 1, 1, 2, 2, 1, 32, 64, 1, 1e-5, 0, float("inf"))
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    settings = builder.create_builder_config()
    settings.clear_flag(trt.BuilderFlag.TF32)
    graph = DecoderGraph(
        network,
        config,
        {
            "scale": np.ones(4, dtype=np.float32),
            "mixer.dt_bias": np.zeros(4, dtype=np.float32),
        },
    )

    example = torch.tensor(
        [[1e21, -1e21, 5e20, -5e20], [300, -300, 150, -150], [0, 0, 0, 0]],
        dtype=torch.float32,
        device="cuda",
    )
    biases = torch.tensor([[100, -50, -15.6, -10]], dtype=torch.float32, device="cuda")
    x = network.add_input("x", trt.float32, tuple(example.shape))
    dt = network.add_input("dt", trt.float32, tuple(biases.shape))
    graph.output(graph.rms_norm(x, "scale"), "norm")
    graph.output(graph.time_step(dt, "mixer"), "step")
    plan = builder.build_serialized_network(network, settings)
    assert plan is not None
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    assert engine is not None
    context = engine.create_execution_context()
    assert context is not None
    norm = torch.empty_like(example)
    step = torch.empty((4, 1, 1), dtype=torch.float32, device="cuda")
    for name, tensor in {"x": example, "dt": biases, "norm": norm, "step": step}.items():
        assert context.set_tensor_address(name, tensor.data_ptr())
    stream = torch.cuda.current_stream()
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()

    assert torch.isinf(example[0].square()).all()
    assert torch.isinf(example[1].half().square()[:2]).all()
    norm_ref = example.double() * torch.rsqrt(
        example.double().square().mean(dim=-1, keepdim=True) + config.epsilon
    )
    torch.testing.assert_close(norm, norm_ref.float(), atol=0, rtol=2e-6)

    unstable = torch.log(1 + torch.exp(biases))
    assert torch.isinf(unstable[0, 0]) and unstable[0, 1] == 0
    step_ref = torch.nn.functional.softplus(biases.double()).float()
    torch.testing.assert_close(step.reshape(1, 4), step_ref, atol=0, rtol=2e-5)

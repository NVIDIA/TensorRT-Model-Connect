# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise precision boundaries with values that distinguish lower-precision arithmetic."""

import pytest


def _execute(trt, torch, logger, builder, network, settings, outputs, inputs):
    for name, tensor, _ in outputs:
        tensor.name = name
        network.mark_output(tensor)
    plan = builder.build_serialized_network(network, settings)
    assert plan is not None
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    assert engine is not None
    context = engine.create_execution_context()
    assert context is not None
    tensors = dict(inputs)
    tensors.update(
        {name: torch.empty(shape, dtype=torch.float32, device="cuda") for name, _, shape in outputs}
    )
    for name, tensor in tensors.items():
        assert context.set_tensor_address(name, tensor.data_ptr())
    stream = torch.cuda.current_stream()
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()

    return tensors


@pytest.mark.gpu
@pytest.mark.trt
def test_rms_swiglu_and_projection_precision():
    import tensorrt as trt
    import torch

    from families.seed_oss.graph import _Network

    assert torch.cuda.is_available(), "Seed-OSS precision test requires a CUDA GPU"
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    settings = builder.create_builder_config()
    settings.clear_flag(trt.BuilderFlag.TF32)
    net = _Network(network)

    def bf16_bits(values):
        return torch.tensor(values, dtype=torch.bfloat16).view(torch.uint16).numpy()

    def add_input(name, values):
        tensor = torch.tensor(values, dtype=torch.bfloat16, device="cuda")
        return network.add_input(name, trt.bfloat16, tuple(tensor.shape)), tensor

    x, x_gpu = add_input("x", [[1.0e21, 1.0e21]])
    gate, gate_gpu = add_input("gate", [[1.0, 4.5]])
    up, up_gpu = add_input("up", [[1.0, 3.25]])
    dot, dot_gpu = add_input("dot", [[256.0, 1.0, -256.0], [256.0, 1.0, 0.0]])

    outputs = (
        ("norm", net.cast(net.rms_norm(x, bf16_bits([1.0, 1.0]), 1e-6), trt.float32), (1, 2)),
        ("product", net.swiglu(gate, up), (1, 2)),
        ("logits", net.linear(dot, bf16_bits([[1.0, 0.5, 1.0]]), output_dtype=trt.float32), (2, 1)),
        (
            "projection",
            net.cast(net.linear(dot, bf16_bits([[1.0, 0.5, 1.0]]), fp32_gemm=False), trt.float32),
            (2, 1),
        ),
    )
    tensors = _execute(
        trt,
        torch,
        logger,
        builder,
        network,
        settings,
        outputs,
        {"x": x_gpu, "gate": gate_gpu, "up": up_gpu, "dot": dot_gpu},
    )

    expected_norm = torch.ones((1, 2), device="cuda")
    unstable = x_gpu.float() * torch.rsqrt(x_gpu.float().square().mean(-1, keepdim=True) + 1e-6)
    assert not torch.equal(unstable, expected_norm)
    torch.testing.assert_close(tensors["norm"], expected_norm, atol=0, rtol=0)

    expected_product = torch.nn.functional.silu(gate_gpu.float()) * up_gpu.float()
    rounded_product = (torch.nn.functional.silu(gate_gpu) * up_gpu).float()
    assert (rounded_product - expected_product).abs().max().item() > 0.001
    torch.testing.assert_close(tensors["product"], expected_product, atol=1e-6, rtol=1e-6)

    # A BF16 rounding after each partial sum discards 0.5 beside 256.
    rounded = (dot_gpu[0, 0] + dot_gpu[0, 1] * 0.5) + dot_gpu[0, 2]
    assert rounded.item() == 0.0
    expected_logits = torch.tensor([[0.5], [256.5]], dtype=torch.float32, device="cuda")
    assert expected_logits[1].to(torch.bfloat16).float().item() != 256.5
    torch.testing.assert_close(tensors["logits"], expected_logits, atol=0, rtol=0)
    # A decoder projection accumulates in FP32 and rounds only its output to BF16.
    expected_projection = expected_logits.to(torch.bfloat16).float()
    torch.testing.assert_close(tensors["projection"], expected_projection, atol=0, rtol=0)


@pytest.mark.gpu
@pytest.mark.trt
def test_large_attention_scales_before_accumulation_and_masks_negative_scores():
    import numpy as np
    import tensorrt as trt
    import torch

    from families.seed_oss.config import Config
    from families.seed_oss.graph import _Network, _attention

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    settings = builder.create_builder_config()
    settings.clear_flag(trt.BuilderFlag.TF32)
    net = _Network(network)
    cfg = Config(128, 128, 2, 1, 128, 1, 256, 2, 1, 1e-6, 10000.0)
    device = {"device": "cuda", "dtype": torch.bfloat16}
    query = torch.full((1, 2, 1, 128), 2e18, **device)
    query[:, 1].neg_()
    keys = torch.full((1, 1, 2, 128), 2e18, **device)
    values = torch.ones((1, 1, 2, 128), **device)
    values[:, :, 1] = 10
    inputs = {"q": query, "k": keys, "v": values}
    q, k, v = (
        network.add_input(name, trt.bfloat16, tuple(tensor.shape))
        for name, tensor in inputs.items()
    )
    causal = net.constant(np.array([True, False]).reshape(1, 1, 1, 1, 2))
    active = net.constant(np.ones((1, 1, 1, 2, 1), dtype=np.bool_))
    context = _attention(net, cfg, q, k, v, (causal, active))
    outputs = [("context", net.cast(context, trt.float32), tuple(query.shape))]
    scores_without_scaling = query.float() @ keys.float().transpose(-1, -2)
    assert torch.isinf(scores_without_scaling).all()
    scaled_negative = ((query.float() / cfg.head_dim**0.5) @ keys.float().transpose(-1, -2))[0, 1]
    assert torch.isfinite(scaled_negative).all() and (scaled_negative < -1e30).all()
    actual = _execute(trt, torch, logger, builder, network, settings, outputs, inputs)["context"]
    torch.testing.assert_close(actual, torch.ones_like(actual), atol=0, rtol=0)

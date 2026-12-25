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
def test_layer_norm_squared_relu_and_projection_precision():
    import tensorrt as trt
    import torch

    from families.jais2.graph import _Network

    assert torch.cuda.is_available(), "Jais 2 precision test requires a CUDA GPU"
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

    x, x_gpu = add_input("x", [[1.0e21, -1.0e21], [4.0, 4.0], [1.0e21, 1.0e21]])
    up, up_gpu = add_input("up", [[4.53125, -2.0, 512.0]])
    dot, dot_gpu = add_input("dot", [[256.0, 1.0, -256.0], [256.0, 1.0, 0.0]])

    outputs = (
        (
            "norm",
            net.cast(
                net.layer_norm(x, bf16_bits([2.0, 1.0]), bf16_bits([0.25, 0.5]), 1e-6), trt.float32
            ),
            (3, 2),
        ),
        ("product", net.cast(net.square_relu(up), trt.float32), (1, 3)),
        (
            "accumulated",
            net.linear(dot, bf16_bits([[1.0, 0.5, 1.0]]), output_dtype=trt.float32),
            (2, 1),
        ),
        ("logits", net.logits(dot, bf16_bits([[1.0, 0.5, 1.0]])), (2, 1)),
        (
            "biased",
            net.cast(net.linear(dot, bf16_bits([[1.0, 0.5, 1.0]]), bf16_bits([0.75])), trt.float32),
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
        {"x": x_gpu, "up": up_gpu, "dot": dot_gpu},
    )

    x_fp32 = x_gpu.float()
    centered = x_fp32 - x_fp32.mean(-1, keepdim=True)
    expected_norm = torch.tensor([[2.25, -0.5], [0.25, 0.5], [0.25, 0.5]], device="cuda")
    unstable = centered * torch.rsqrt(centered.square().mean(-1, keepdim=True) + 1e-6)
    assert unstable[0, 0] != 1
    scaled_epsilon = torch.tensor(1e-6, device="cuda") / x_fp32[2, 0] / x_fp32[2, 0]
    assert scaled_epsilon == 0
    assert torch.isnan(centered[2] / scaled_epsilon.sqrt()).all()
    torch.testing.assert_close(tensors["norm"], expected_norm, atol=0, rtol=0)

    expected_product = up_gpu.relu().square().float()
    assert up_gpu.float().relu().square()[0, 0] != expected_product[0, 0]
    assert not torch.isfinite(up_gpu.half().relu().square()[0, 2])
    torch.testing.assert_close(tensors["product"], expected_product, atol=0, rtol=0)

    # A BF16 rounding after each partial sum discards 0.5 beside 256.
    rounded = (dot_gpu[0, 0] + dot_gpu[0, 1] * 0.5) + dot_gpu[0, 2]
    assert rounded.item() == 0.0
    expected_logits = torch.tensor([[0.5], [256.5]], dtype=torch.float32, device="cuda")
    assert expected_logits[1].to(torch.bfloat16).float().item() != 256.5
    # Projections are BF16 GEMMs: the sum is FP32 inside the kernel (row 0 keeps 0.5) and
    # the result is rounded to BF16 once. The language head keeps the FP32 sum until its
    # single BF16 rounding.
    expected_projection = expected_logits.to(torch.bfloat16).float()
    assert expected_projection[0].item() == 0.5
    torch.testing.assert_close(tensors["accumulated"], expected_projection, atol=0, rtol=0)
    bias = 0.75
    # The bias is added in FP32 to the rounded product, then the sum is rounded once more.
    expected_biased = (expected_projection + bias).bfloat16().float()
    torch.testing.assert_close(tensors["biased"], expected_biased, atol=0, rtol=0)
    torch.testing.assert_close(
        tensors["logits"], expected_logits.to(torch.bfloat16).float(), atol=0, rtol=0
    )


@pytest.mark.gpu
@pytest.mark.trt
@pytest.mark.parametrize("case", ["postscale_finite", "postscale_overflow", "masked_future"])
def test_large_attention_preserves_key_order_and_masks(case):
    import tensorrt as trt
    import torch

    from families.jais2.config import Config
    from families.jais2.graph import _Network, _attention

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    settings = builder.create_builder_config()
    settings.clear_flag(trt.BuilderFlag.TF32)
    net = _Network(network)
    cfg = Config(128, 128, 2, 1, 128, 1, 256, 3, 0, 1, 1e-6, 10000.0)
    device = {"device": "cuda", "dtype": torch.bfloat16}
    if case == "masked_future":
        query_values = 2e37
        key_values = (1e-37, 2e-37, 1e38)
        visible = (True, True, False)
    elif case == "postscale_overflow":
        query_values = 2e20
        key_values = (2e20, 4e20)
        visible = (True, True)
    else:
        query_values = 2e18
        key_values = (2e18, 2e18)
        visible = (True, False)
    query = torch.full((1, 2, 1, 128), query_values, **device)
    query[:, 1].neg_()
    keys = (
        torch.tensor(key_values, **device).reshape(1, 1, -1, 1).expand(-1, -1, -1, 128).contiguous()
    )
    values = torch.ones_like(keys)
    values[:, :, 1] = 10
    inputs = {"q": query, "k": keys, "v": values}
    q, k, v = (
        network.add_input(name, trt.bfloat16, tuple(tensor.shape))
        for name, tensor in inputs.items()
    )
    allow = torch.tensor(visible, device="cuda")
    causal = net.constant(allow.cpu().numpy().reshape(1, 1, 1, 1, -1))
    active = net.constant(torch.ones((1, 1, 1, len(visible), 1), dtype=torch.bool).numpy())
    context = _attention(net, cfg, q, k, v, (causal, active))
    outputs = [("context", net.cast(context, trt.float32), tuple(query.shape))]
    if case == "masked_future":
        baseline_keys = keys.clone()
        baseline_keys[:, :, -1].zero_()
        inputs["baseline_k"] = baseline_keys
        baseline_k = network.add_input("baseline_k", trt.bfloat16, tuple(baseline_keys.shape))
        baseline = _attention(net, cfg, q, baseline_k, v, (causal, active))
        outputs.append(("baseline", net.cast(baseline, trt.float32), tuple(query.shape)))

    old_scores = (query.float() / cfg.head_dim**0.5) @ keys.float().transpose(-1, -2)
    old_probabilities = old_scores.masked_fill(~allow, float("-inf")).softmax(dim=-1)
    if case == "postscale_overflow":
        assert old_probabilities.isnan().all()
    elif case == "postscale_finite":
        assert torch.isinf(query.float() @ keys.float().transpose(-1, -2)).all()
        assert torch.isfinite(old_scores[0, 1]).all() and (old_scores[0, 1] < -1e30).all()
    expected_scores = (query.double() / cfg.head_dim**0.5) @ keys.double().transpose(-1, -2)
    expected_probabilities = expected_scores.masked_fill(~allow, float("-inf")).softmax(dim=-1)
    expected = (expected_probabilities @ values.double()).bfloat16().float()
    result = _execute(trt, torch, logger, builder, network, settings, outputs, inputs)
    torch.testing.assert_close(result["context"], expected, atol=0, rtol=0)
    if case == "masked_future":
        torch.testing.assert_close(result["context"], result["baseline"], atol=0, rtol=0)

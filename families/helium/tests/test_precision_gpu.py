# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise precision boundaries with values that distinguish lower-precision arithmetic."""

import math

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

    from families.helium.graph import _Network

    assert torch.cuda.is_available(), "Helium precision test requires a CUDA GPU"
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
    gate, gate_gpu = add_input("gate", [[512.0, -2.0, 1.0]])
    up, up_gpu = add_input("up", [[512.0, 3.0, 2.0]])
    rms_rounding, rms_rounding_gpu = add_input("rms_rounding", [[1.0, 2.0]])
    dot, dot_gpu = add_input("dot", [[256.0, 1.0, -256.0], [256.0, 1.0, 0.0]])

    outputs = (
        ("norm", net.cast(net.rms_norm(x, bf16_bits([1.0, 1.0]), 1e-6), trt.float32), (1, 2)),
        (
            "weighted_norm",
            net.cast(net.rms_norm(rms_rounding, bf16_bits([99.0, 1.0]), 1e-8), trt.float32),
            (1, 2),
        ),
        ("product", net.swiglu(gate, up), (1, 3)),
        (
            "accumulated",
            net.linear(dot, bf16_bits([[1.0, 0.5, 1.0]]), output_dtype=trt.float32),
            (2, 1),
        ),
        ("logits", net.logits(dot, bf16_bits([[1.0, 0.5, 1.0]])), (2, 1)),
    )
    tensors = _execute(
        trt,
        torch,
        logger,
        builder,
        network,
        settings,
        outputs,
        {
            "x": x_gpu,
            "gate": gate_gpu,
            "up": up_gpu,
            "dot": dot_gpu,
            "rms_rounding": rms_rounding_gpu,
        },
    )

    expected_norm = torch.ones((1, 2), device="cuda")
    unstable = x_gpu.float() * torch.rsqrt(x_gpu.float().square().mean(-1, keepdim=True) + 1e-6)
    assert not torch.equal(unstable, expected_norm)
    torch.testing.assert_close(tensors["norm"], expected_norm, atol=0, rtol=0)

    source = rms_rounding_gpu.float()
    reciprocal_rms = torch.rsqrt(source.square().mean(-1, keepdim=True) + 1e-8)
    weight = torch.tensor([99.0, 1.0], device="cuda")
    expected_weighted = (source * reciprocal_rms * weight).bfloat16().float()
    rounded_early = ((source * reciprocal_rms).bfloat16().float() * weight).bfloat16().float()
    assert not torch.equal(rounded_early, expected_weighted)
    torch.testing.assert_close(tensors["weighted_norm"], expected_weighted, atol=0, rtol=0)

    expected_product = torch.nn.functional.silu(gate_gpu.float()) * up_gpu.float()
    assert not torch.isfinite(torch.nn.functional.silu(gate_gpu.half()) * up_gpu.half()).all()
    torch.testing.assert_close(tensors["product"], expected_product)

    # A BF16 rounding after each partial sum discards 0.5 beside 256.
    rounded = (dot_gpu[0, 0] + dot_gpu[0, 1] * 0.5) + dot_gpu[0, 2]
    assert rounded.item() == 0.0
    expected_logits = torch.tensor([[0.5], [256.5]], dtype=torch.float32, device="cuda")
    assert expected_logits[1].to(torch.bfloat16).float().item() != 256.5
    # Projections are BF16 GEMMs: the sum is FP32 inside the kernel (row 0 keeps 0.5) and
    # the result is rounded to BF16 once. The language head keeps the FP32 result.
    expected_projection = expected_logits.to(torch.bfloat16).float()
    assert expected_projection[0].item() == 0.5
    torch.testing.assert_close(tensors["accumulated"], expected_projection, atol=0, rtol=0)
    torch.testing.assert_close(tensors["logits"], expected_logits, atol=0, rtol=0)


@pytest.mark.gpu
@pytest.mark.trt
@pytest.mark.parametrize(
    ("magnitude", "cancelling"), [(2e18, False), (2e20, False), (2.0**126, True)]
)
def test_large_attention_scales_before_accumulation_and_masks_negative_scores(
    magnitude, cancelling
):
    import numpy as np
    import tensorrt as trt
    import torch

    from families.helium.config import Config
    from families.helium.graph import _Network, _attention

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    settings = builder.create_builder_config()
    settings.clear_flag(trt.BuilderFlag.TF32)
    net = _Network(network)
    cfg = Config(256, 128, 2, 2, 128, 1, 256, 2, 1, 2, 1e-8, 100000.0)
    device = {"device": "cuda", "dtype": torch.bfloat16}
    query = torch.full((1, 2, 1, 128), magnitude, **device)
    query[:, 1].neg_()
    keys = torch.full((1, 2, 2, 128), magnitude, **device)
    if cancelling:
        query[..., 2:] = 0
        query[..., 0] = magnitude
        query[..., 1] = -magnitude
        keys[..., 2:] = 0
        keys[:, :, 1, :2] = 1
    values = torch.ones((1, 2, 2, 128), **device)
    values[:, :, 1] = 3 if cancelling else float("nan")
    inputs = {"q": query, "k": keys, "v": values}
    q, k, v = (
        network.add_input(name, trt.bfloat16, tuple(tensor.shape))
        for name, tensor in inputs.items()
    )
    valid_rows = np.array([True, cancelling])
    causal = net.constant(valid_rows.reshape(1, 1, 1, 1, 2))
    active = net.constant(valid_rows.reshape(1, 1, 1, 2, 1))
    context = _attention(net, cfg, q, k, v, (causal, active))
    outputs = [("context", net.cast(context, trt.float32), tuple(query.shape))]
    old_scaled = (query.float() / cfg.head_dim**0.5) @ keys.float().transpose(-1, -2)
    if cancelling:
        assert not torch.isfinite(old_scaled[..., 0]).any()
        float_max = torch.finfo(torch.float32).max
        limit = 2.0 ** math.floor(math.log2(math.sqrt(float_max / cfg.head_dim) / 2))
        factor = torch.tensor(magnitude / limit, dtype=torch.float32, device="cuda")
        bounded_q = query.float() / factor / cfg.head_dim**0.5
        key_factors = (keys.float().abs().amax(-1, keepdim=True) / limit).clamp_min(1)
        bounded_k = keys.float() / key_factors
        zero_scores = bounded_q @ bounded_k.transpose(-1, -2)
        assert torch.count_nonzero(zero_scores).item() == 0
        combined = zero_scores * (factor * key_factors.transpose(-1, -2))
        assert torch.isnan(combined[..., 0]).all()
        assert (combined[..., 1] == 0).all()
    elif magnitude == 2e18:
        scores_without_scaling = query.float() @ keys.float().transpose(-1, -2)
        assert torch.isinf(scores_without_scaling).all()
        assert torch.isfinite(old_scaled).all() and (old_scaled[0, 1] < -1e30).all()
    else:
        assert torch.isinf(old_scaled[0, 0]).all()
        old_scaled[..., 1] = float("-inf")
        assert torch.isnan(old_scaled.softmax(dim=-1)).any()
    actual = _execute(trt, torch, logger, builder, network, settings, outputs, inputs)["context"]
    # Unequal values require equal score weights in the cancellation case.
    expected_value = 2.0 if cancelling else 1.0
    torch.testing.assert_close(actual, torch.full_like(actual, expected_value), atol=0, rtol=0)


@pytest.mark.gpu
@pytest.mark.trt
def test_rotary_embedding_uses_adjacent_pairs():
    import numpy as np
    import tensorrt as trt
    import torch

    from families.helium.graph import _Network, _rope

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    settings = builder.create_builder_config()
    net = _Network(network)
    data = torch.tensor([[[[1, 2, 3, 4, 5, 6, 7, 8]]]], device="cuda", dtype=torch.bfloat16)
    operand = network.add_input("operand", trt.bfloat16, tuple(data.shape))
    cos = net.cast(net.constant(np.zeros((1, 4), np.float32)), trt.bfloat16)
    sin = net.cast(net.constant(np.ones((1, 4), np.float32)), trt.bfloat16)
    position = net.constant(np.zeros((1, 1), np.int32))
    result = net.cast(_rope(net, operand, cos, sin, position, 8), trt.float32)
    actual = _execute(
        trt,
        torch,
        logger,
        builder,
        network,
        settings,
        [("rotated", result, tuple(data.shape))],
        {"operand": data},
    )["rotated"]
    adjacently_rotated = torch.tensor(
        [-2, 1, -4, 3, -6, 5, -8, 7], device="cuda", dtype=torch.float32
    )
    split_rotated = torch.cat((-data[..., 4:], data[..., :4]), dim=-1).float()
    assert not torch.equal(split_rotated, adjacently_rotated.reshape_as(actual))
    torch.testing.assert_close(actual, adjacently_rotated.reshape_as(actual), atol=0, rtol=0)

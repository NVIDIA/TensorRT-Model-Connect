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
    for name, tensor in inputs.items():
        assert context.set_tensor_address(name, tensor.data_ptr())
    for name, _, shape in outputs:
        assert tuple(context.get_tensor_shape(name)) == shape
        assert engine.get_tensor_dtype(name) == trt.float32
        buffer = torch.empty(shape, dtype=torch.float32, device="cuda")
        assert context.set_tensor_address(name, buffer.data_ptr())
        tensors[name] = buffer
    stream = torch.cuda.current_stream()
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()

    return tensors


def _graph(trt):
    from families.vaultgemma.graph import _Network

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    settings = builder.create_builder_config()
    settings.clear_flag(trt.BuilderFlag.TF32)
    return logger, builder, network, settings, _Network(network)


@pytest.mark.gpu
@pytest.mark.trt
def test_rms_statistics_and_offset_affine_are_evaluated_before_bf16_rounding():
    import tensorrt as trt
    import torch

    logger, builder, network, settings, net = _graph(trt)
    samples = torch.tensor([[3.0, 4.0], [1.0e21, 1.0e21]], dtype=torch.bfloat16, device="cuda")
    x = network.add_input("x", trt.bfloat16, tuple(samples.shape))
    weight = torch.tensor([0.5, -0.25], dtype=torch.bfloat16).view(torch.uint16).numpy()
    norm = net.cast(net.rms_norm(x, weight, 1e-6), trt.float32)
    result = _execute(
        trt, torch, logger, builder, network, settings, [("norm", norm, (2, 2))], {"x": samples}
    )["norm"]
    precise = samples.double()
    unit = precise * torch.rsqrt(precise.square().mean(-1, keepdim=True) + 1e-6)
    expected = (unit * torch.tensor([1.5, 0.75], device="cuda")).bfloat16().float()
    unstable = samples.float() * torch.rsqrt(samples.float().square().mean(-1, keepdim=True) + 1e-6)
    assert unstable[1].eq(0).all()
    torch.testing.assert_close(result, expected, atol=0, rtol=0)


@pytest.mark.gpu
@pytest.mark.trt
def test_projection_accumulates_in_fp32_and_gelu_preserves_reference_rounding():
    import tensorrt as trt
    import torch

    logger, builder, network, settings, net = _graph(trt)
    dot = torch.tensor([[256.0, 1.0, -256.0]], dtype=torch.bfloat16, device="cuda")
    gate = torch.tensor([[1.0, -2.0, 4.5]], dtype=torch.bfloat16, device="cuda")
    up = torch.tensor([[1.25, 1.5, 3.25]], dtype=torch.bfloat16, device="cuda")
    inputs = {"dot": dot, "gate": gate, "up": up}
    a, b, c = [network.add_input(name, trt.bfloat16, tuple(t.shape)) for name, t in inputs.items()]
    weight = torch.tensor([[1.0, 0.5, 1.0]], dtype=torch.bfloat16).view(torch.uint16).numpy()
    projected = net.cast(net.linear(a, net.constant(weight)), trt.float32)
    product = net.cast(net.gelu_product(b, c), trt.float32)
    result = _execute(
        trt,
        torch,
        logger,
        builder,
        network,
        settings,
        [("projection", projected, (1, 1)), ("product", product, (1, 3))],
        inputs,
    )
    assert ((dot[0, 0] + dot[0, 1] * 0.5) + dot[0, 2]).item() == 0
    assert result["projection"].item() == 0.5
    rounded = torch.nn.functional.gelu(gate, approximate="tanh") * up
    unrounded = (torch.nn.functional.gelu(gate.float(), approximate="tanh") * up.float()).bfloat16()
    assert not torch.equal(rounded, unrounded)
    torch.testing.assert_close(result["product"], rounded.float(), atol=0, rtol=0)


@pytest.mark.gpu
@pytest.mark.trt
def test_attention_rescales_before_dot_product_and_masks_invalid_cache_rows():
    import numpy as np
    import tensorrt as trt
    import torch

    from families.vaultgemma.config import Config
    from families.vaultgemma.graph import _attention

    logger, builder, network, settings, net = _graph(trt)
    cfg = Config(128, 128, 2, 1, 128, 1, 10, 2, 2, 1, 1e-6, 10000.0, 256)
    device = {"device": "cuda", "dtype": torch.bfloat16}
    query = torch.full((1, 2, 1, 128), 2e18, **device)
    query[:, 1].neg_()
    keys = torch.full((1, 1, 2, 128), 2e18, **device)
    values = torch.ones((1, 1, 2, 128), **device)
    values[:, :, 1] = float("nan")
    inputs = {"q": query, "k": keys, "v": values}
    q, k, v = [network.add_input(name, trt.bfloat16, tuple(t.shape)) for name, t in inputs.items()]
    causal = net.constant(np.array([True, False]).reshape(1, 1, 1, 1, 2))
    active = net.constant(np.array([True, False]).reshape(1, 1, 1, 2, 1))
    context = _attention(net, cfg, q, k, v, (causal, active))
    assert torch.isinf(query.float() @ keys.float().transpose(-1, -2)).all()
    result = _execute(
        trt,
        torch,
        logger,
        builder,
        network,
        settings,
        [("context", net.cast(context, trt.float32), tuple(query.shape))],
        inputs,
    )
    torch.testing.assert_close(result["context"], torch.ones_like(query).float(), atol=0, rtol=0)


@pytest.mark.gpu
@pytest.mark.trt
@pytest.mark.parametrize(
    ("write_index", "valid_length", "bucket"), [(63, 65, 96), (1022, 1024, 1024)]
)
def test_attention_mask_and_active_rows_respect_cache_profile(write_index, valid_length, bucket):
    import tensorrt as trt
    import torch

    from families.vaultgemma.graph import _active_rows, _attention_masks

    logger, builder, network, settings, net = _graph(trt)
    control = {
        "tokens": [14, 19],
        "write": [write_index],
        "valid": [valid_length],
        "keys": list(range(bucket)),
    }
    inputs = {
        name: torch.tensor(values, dtype=torch.int32, device="cuda")
        for name, values in control.items()
    }
    tensors = [network.add_input(name, trt.int32, tuple(t.shape)) for name, t in inputs.items()]
    causal, rows = _attention_masks(net, *tensors)

    # BF16 integers in this range are exact, including the last row sentinel.
    cache = torch.arange(1024, device="cuda").remainder(127).bfloat16().reshape(1, 1, 1024, 1)
    cache_input = network.add_input("cache", trt.bfloat16, tuple(cache.shape))
    active = _active_rows(net, cache_input, tensors[-1])
    inputs["cache"] = cache
    outputs = (
        ("causal", net.cast(causal, trt.float32), (1, 1, 1, 2, bucket)),
        ("rows", net.cast(rows, trt.float32), (1, 1, 1, bucket, 1)),
        ("cache_prefix", net.cast(active, trt.float32), (1, 1, bucket, 1)),
    )
    actual = _execute(trt, torch, logger, builder, network, settings, outputs, inputs)
    keys = torch.arange(bucket, device="cuda")
    expected = torch.stack((keys <= write_index, keys < valid_length)).float()
    shifted = torch.stack((keys < write_index, keys < valid_length - 1)).float()
    assert not torch.equal(shifted, expected)
    torch.testing.assert_close(actual["causal"].reshape(2, bucket), expected, atol=0, rtol=0)
    torch.testing.assert_close(
        actual["rows"].flatten(), (keys < valid_length).float(), atol=0, rtol=0
    )
    torch.testing.assert_close(actual["cache_prefix"], cache[:, :, :bucket].float(), atol=0, rtol=0)


@pytest.mark.gpu
@pytest.mark.trt
def test_rotary_indexes_use_int64_with_int32_engine_input():
    import tensorrt as trt
    import torch

    from families.vaultgemma.graph import _rope

    logger, builder, network, settings, net = _graph(trt)
    options = {"device": "cuda", "dtype": torch.float32}
    x = torch.arange(32, **options).reshape(1, 1, 2, 16)
    cos_values = torch.tensor([1, -1, 0, 0], **options)[:, None].repeat(1, 8)
    sin_values = torch.tensor([0, 0, -1, 1], **options)[:, None].repeat(1, 8)
    ids = torch.tensor([[3, 1]], device="cuda", dtype=torch.int32)
    activations = network.add_input("activations", trt.float32, tuple(x.shape))
    cos = network.add_input("cos", trt.float32, tuple(cos_values.shape))
    sin = network.add_input("sin", trt.float32, tuple(sin_values.shape))
    positions = network.add_input("position_id", trt.int32, tuple(ids.shape))
    rotated = _rope(net, activations, cos, sin, positions, 16)
    (rope,) = [
        network.get_layer(i)
        for i in range(network.num_layers)
        if network.get_layer(i).type == trt.LayerType.ROTARY_EMBEDDING
    ]
    assert rope.get_input(3).dtype == trt.int64
    assert positions.dtype == trt.int32
    actual = _execute(
        trt,
        torch,
        logger,
        builder,
        network,
        settings,
        [("rotated", rotated, tuple(x.shape))],
        {"activations": x, "cos": cos_values, "sin": sin_values, "position_id": ids},
    )["rotated"]
    left, right = x[..., :8], x[..., 8:]
    expected = torch.stack(
        (torch.cat((-right[:, :, 0], left[:, :, 0]), dim=-1), -x[:, :, 1]), dim=2
    )
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)

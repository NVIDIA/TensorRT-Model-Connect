# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise JetMoE precision boundaries with inputs that fail naive lower-precision arithmetic."""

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
def test_fp32_normalization_swiglu_accumulation_and_expert_reduction():
    import numpy as np
    import tensorrt as trt
    import torch

    from families.jetmoe.graph import _Network, _weight_and_sum

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    settings = builder.create_builder_config()
    settings.clear_flag(trt.BuilderFlag.TF32)
    net = _Network(network)
    values = {
        "norm_input": [[1.0e30, -1.0e30]],
        "gate": [[4.5, 4.5]],
        "up": [[3.25, 3.25]],
        "dot": [[256.0, 1.0, -256.0]],
        "fine": [[1.0, 2.0**-9]],
        "expert_values": [[[512.0], [1.0], [-512.0], [float("inf")]]],
        "probabilities": [[0.25, 0.5, 0.25, 0.0]],
    }
    inputs = {
        name: torch.tensor(value, dtype=torch.float32, device="cuda")
        for name, value in values.items()
    }
    norm_x, gate, up, dot, fine, experts, probabilities = [
        network.add_input(name, trt.float32, tuple(value.shape)) for name, value in inputs.items()
    ]
    output = (
        ("norm", net.rms_norm(norm_x, np.ones(2, np.float32), 1e-5), (1, 2)),
        ("product", net.swiglu(gate, up), (1, 2)),
        ("dot_result", net.linear(dot, np.array([[1.0, 0.5, 1.0]], dtype=np.float32)), (1, 1)),
        ("projection", net.linear(fine, np.ones((1, 2), np.float32)), (1, 1)),
        ("router", net.linear(fine, np.ones((1, 2), np.float32), exact=True), (1, 1)),
        ("summed", _weight_and_sum(net, experts, probabilities, 4), (1, 1)),
    )
    actual = _execute(trt, torch, logger, builder, network, settings, output, inputs)
    norm = torch.tensor([[1.0, -1.0]], device="cuda")
    assert not torch.allclose(
        inputs["norm_input"] * torch.rsqrt(inputs["norm_input"].square().mean(-1) + 1e-5), norm
    )
    torch.testing.assert_close(actual["norm"], norm, atol=0, rtol=0)
    product = torch.nn.functional.silu(inputs["gate"]) * inputs["up"]
    rounded_product = torch.nn.functional.silu(inputs["gate"].bfloat16()) * inputs["up"].bfloat16()
    assert not torch.allclose(rounded_product.float(), product, atol=1e-4, rtol=0)
    torch.testing.assert_close(actual["product"], product)
    dot_bf = inputs["dot"].bfloat16()
    assert ((dot_bf[0, 0] + 0.5 * dot_bf[0, 1]) + dot_bf[0, 2]).item() == 0.0
    assert actual["dot_result"].item() == 0.5
    # Projections are BF16 GEMMs whose result is rounded to BF16 once; routers stay FP32.
    assert actual["projection"].item() == 1.0
    assert actual["router"].item() == 1.0 + 2.0**-9
    experts_bf = inputs["expert_values"].bfloat16()
    assert torch.isnan((experts_bf * inputs["probabilities"].bfloat16().unsqueeze(-1)).sum())
    assert (
        (0.25 * experts_bf[0, 0] + 0.5 * experts_bf[0, 1]) + 0.25 * experts_bf[0, 2]
    ).item() == 0
    assert actual["summed"].item() == 0.5


@pytest.mark.parametrize("mode", ["masked", "overflow", "distinct_heads"])
@pytest.mark.gpu
@pytest.mark.trt
def test_attention_is_slot_major_and_ignores_inactive_cache_rows(mode):
    import numpy as np
    import tensorrt as trt
    import torch

    from families.jetmoe.config import Config
    from families.jetmoe.graph import _Network, _attention

    cfg = Config(
        d_model=128,
        ffn_hidden_size=128,
        kv_n_heads=2,
        head_dim=64,
        n_layers=1,
        vocab_size=32000,
        capacity=2,
        moe_num_experts=2,
        moe_top_k=2,
        rope_theta=10000.0,
        rms_norm_eps=1e-5,
        bos_token_id=1,
        eos_token_id=2,
    )
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    settings = builder.create_builder_config()
    settings.clear_flag(trt.BuilderFlag.TF32)
    net = _Network(network)
    query = torch.full((1, 4, 1, 64), 3e18, dtype=torch.float32, device="cuda")
    query[:, 2:].neg_()
    keys = torch.full((1, 2, 2, 64), float("nan"), dtype=torch.float32, device="cuda")
    keys[:, :, 0] = 3e18
    repeated = keys[:, :, :1].repeat(1, cfg.moe_top_k, 1, 1)
    assert torch.isinf(query @ repeated.transpose(-1, -2)).all()
    assert torch.isfinite((query / 8.0) @ repeated.transpose(-1, -2)).all()
    values = keys.clone()
    values[:, 0, 0] = 1.0
    values[:, 1, 0] = 2.0
    visibility = [True, False]
    expected = torch.tensor([1, 2, 1, 2], device="cuda", dtype=torch.float32)
    if mode == "overflow":
        query.mul_(8)
        assert torch.isinf((query / 8.0) @ repeated.transpose(-1, -2)).all()
    if mode == "distinct_heads":
        query.fill_(1)
        keys.zero_()
        keys[:, 0, 0] = 4
        keys[:, 1, 1] = 4
        values[:, 0, 1] = 3
        values[:, 1, 1] = 7
        visibility = [True, True]
        scores = query @ keys.repeat(1, 2, 1, 1).transpose(-1, -2) / 8
        repeated_values = values.repeat(1, 2, 1, 1)
        expected = (scores.softmax(-1) @ repeated_values)[0, :, 0, 0]
        swapped = query @ keys.flip([1]).repeat(1, 2, 1, 1).transpose(-1, -2) / 8
        assert not torch.allclose(expected, (swapped.softmax(-1) @ repeated_values)[0, :, 0, 0])
    inputs = {"q": query, "k": keys, "v": values}
    q, k, v = (
        network.add_input(name, trt.float32, tuple(tensor.shape)) for name, tensor in inputs.items()
    )
    causal = net.constant(np.array(visibility).reshape(1, 1, 1, 1, 2))
    active = net.constant(np.array(visibility).reshape(1, 1, 1, 2, 1))
    context = _attention(net, cfg, q, k, v, (causal, active))
    actual = _execute(
        trt,
        torch,
        logger,
        builder,
        network,
        settings,
        [("context", context, tuple(query.shape))],
        inputs,
    )["context"]
    torch.testing.assert_close(actual[0, :, 0, 0], expected, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize(("write_index", "query_count"), [(64, 2), (66, 1)])
@pytest.mark.gpu
@pytest.mark.trt
def test_causal_mask_uses_absolute_positions_after_first_chunk(write_index, query_count):
    import tensorrt as trt
    import torch

    from families.jetmoe.graph import _Network, _attention_masks

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    settings = builder.create_builder_config()
    net = _Network(network)
    row_count = 96
    values = {
        "ids": [1] * query_count,
        "write_index": [write_index],
        "length": [write_index + query_count],
        "keys": list(range(row_count)),
    }
    inputs = {
        name: torch.tensor(value, dtype=torch.int32, device="cuda")
        for name, value in values.items()
    }
    tensors = [
        network.add_input(name, trt.int32, tuple(value.shape)) for name, value in inputs.items()
    ]
    causal, active = _attention_masks(net, *tensors)
    outputs = [
        ("causal", net.cast(causal, trt.float32), (1, 1, 1, query_count, row_count)),
        ("active", net.cast(active, trt.float32), (1, 1, 1, row_count, 1)),
    ]
    actual = _execute(trt, torch, logger, builder, network, settings, outputs, inputs)
    qs = torch.arange(query_count, device="cuda")[:, None] + write_index
    ks = torch.arange(row_count, device="cuda")[None, :]
    expected = ks <= qs
    observed = actual["causal"].reshape(query_count, row_count).bool()
    assert torch.equal(observed, expected)
    assert not torch.equal(observed, ks <= qs - 1)
    assert not torch.equal(observed, ks <= qs + 1)
    assert torch.equal(
        actual["active"].flatten().bool(), (ks < write_index + query_count).flatten()
    )


@pytest.mark.gpu
@pytest.mark.trt
def test_cache_narrowing_preserves_finite_extrema():
    import tensorrt as trt
    import torch

    from families.jetmoe.graph import _Network

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    settings = builder.create_builder_config()
    net = _Network(network)
    limit = torch.finfo(torch.float32).max
    values = torch.tensor([-limit, 0.125, limit], dtype=torch.float32, device="cuda")
    assert torch.isinf(values.bfloat16()[[0, 2]]).all()
    tensor = network.add_input("values", trt.float32, (3,))
    stored = net.cast(net.cache_value(tensor), trt.float32)
    actual = _execute(
        trt,
        torch,
        logger,
        builder,
        network,
        settings,
        [("stored", stored, (3,))],
        {"values": values},
    )["stored"]
    bf16_limit = torch.finfo(torch.bfloat16).max
    expected = torch.tensor([-bf16_limit, 0.125, bf16_limit], device="cuda")
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

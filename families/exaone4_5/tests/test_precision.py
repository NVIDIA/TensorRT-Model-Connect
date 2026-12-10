# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math

import numpy as np
import pytest


@pytest.mark.trt
@pytest.mark.parametrize(("eps", "large"), [(1e-5, 1e20), (1e38, 8e18), (3.4e38, 4e18)])
def test_rms_norm_preserves_fp32_statistics_and_epsilon(eps, large):
    import tensorrt as trt
    import torch

    from families.exaone4_5.graph import _Network
    from families.exaone4_5.checkpoint import BF16

    assert torch.cuda.is_available()
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    config = builder.create_builder_config()
    source = network.add_input("input", trt.bfloat16, (2, 4))
    graph = _Network(network)
    result = graph.rms_norm(source, np.ones(4, dtype=BF16), eps, axis=1)
    result.name = "output"
    network.mark_output(result)
    plan = builder.build_serialized_network(network, config)
    assert plan is not None
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    assert engine is not None
    context = engine.create_execution_context()
    x = torch.tensor(
        [[0.5, -1.0, 2.0, -0.25], [large, -large, large, -large]],
        device="cuda",
        dtype=torch.bfloat16,
    )
    y = torch.empty_like(x)
    assert context.set_tensor_address("input", x.data_ptr())
    assert context.set_tensor_address("output", y.data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()

    values = x.double()
    expected = (values * torch.rsqrt(values.square().mean(dim=-1, keepdim=True) + eps)).to(
        torch.bfloat16
    )
    assert torch.equal(y, expected)


@pytest.mark.trt
@pytest.mark.parametrize(
    "head_dim,magnitude,query_rows",
    [(16, 8e18, 1), (8, 8e18, 1), (64, 5e18, 1), (128, 4e18, 1), (128, 4e18, 64)],
)
def test_attention_scales_large_queries_before_fp32_accumulation(head_dim, magnitude, query_rows):
    import tensorrt as trt
    import torch

    from families.exaone4_5.graph import _Network, _attention_scores

    assert torch.cuda.is_available()
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    config = builder.create_builder_config()
    config.clear_flag(trt.BuilderFlag.TF32)
    query = network.add_input("query", trt.bfloat16, (1, 1, 1, query_rows, head_dim))
    keys = network.add_input("keys", trt.bfloat16, (1, 1, 1, 2 * query_rows, head_dim))
    graph = _Network(network)
    result = _attention_scores(graph, query, keys, head_dim)
    result.name = "scores"
    network.mark_output(result)
    plan = builder.build_serialized_network(network, config)
    assert plan is not None
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    assert engine is not None
    context = engine.create_execution_context()

    x = torch.full((1, 1, 1, query_rows, head_dim), magnitude, dtype=torch.bfloat16, device="cuda")
    k = torch.cat((x, -x), dim=-2).contiguous()
    scale = 1.0 / math.sqrt(head_dim)
    old = (x.float() @ k.float().transpose(-1, -2)) * scale
    expected = ((x.double() * scale) @ k.double().transpose(-1, -2)).float()
    y = torch.empty_like(expected)
    assert context.set_tensor_address("query", x.data_ptr())
    assert context.set_tensor_address("keys", k.data_ptr())
    assert context.set_tensor_address("scores", y.data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    assert torch.isinf(old).all().item()
    assert torch.isfinite(y).all().item()
    torch.testing.assert_close(y, expected, rtol=1e-6, atol=0)


@pytest.mark.trt
def test_swiglu_widens_before_sigmoid_and_product():
    import tensorrt as trt
    import torch

    from families.exaone4_5.graph import build_plan, record_output, swiglu

    gate = torch.tensor([[-9.0, -6.0, 1.25]], device="cuda", dtype=torch.bfloat16)
    up = torch.tensor([[16384, 4096, 13]], device="cuda", dtype=torch.bfloat16)
    expected = (torch.nn.functional.silu(gate.float()) * up.float()).bfloat16()
    assert not torch.equal(gate * gate.sigmoid() * up, expected)

    def populate(net):
        a = net.network.add_input("gate", trt.bfloat16, (1, 3))
        b = net.network.add_input("up", trt.bfloat16, (1, 3))
        record_output(net.network, "result", swiglu(net, a, b))

    shapes = {name: ((1, 3),) * 3 for name in ("gate", "up")}
    plan = build_plan(populate, shapes, False)
    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    assert engine is not None
    context = engine.create_execution_context()
    result = torch.empty_like(gate)
    for name, tensor in (("gate", gate), ("up", up), ("result", result)):
        assert context.set_tensor_address(name, tensor.data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    torch.testing.assert_close(result, expected, rtol=0, atol=0)


@pytest.mark.trt
def test_window_mask_excludes_the_first_out_of_window_key():
    import tensorrt as trt
    import torch

    from families.exaone4_5.decoder import attention_masks
    from families.exaone4_5.graph import build_plan, record_output

    shapes = {"queries": (2,), "keys": (7,), "valid_rows": (1,)}

    def populate(net):
        args = [net.network.add_input(name, trt.int32, shape) for name, shape in shapes.items()]
        full, local, _ = attention_masks(net, *args, window=4)
        record_output(net.network, "full", full)
        record_output(net.network, "local", local)

    plan = build_plan(populate, {name: (shape,) * 3 for name, shape in shapes.items()}, False)
    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    assert engine is not None
    context = engine.create_execution_context()
    arrays = {
        "queries": torch.tensor([4, 5], device="cuda", dtype=torch.int32),
        "keys": torch.arange(7, device="cuda", dtype=torch.int32),
        "valid_rows": torch.tensor([6], device="cuda", dtype=torch.int32),
        "full": torch.empty((1, 1, 1, 2, 7), device="cuda", dtype=torch.bool),
        "local": torch.empty((1, 1, 1, 2, 7), device="cuda", dtype=torch.bool),
    }
    for name, tensor in arrays.items():
        assert context.set_tensor_address(name, tensor.data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    assert arrays["full"].reshape(2, 7).tolist() == [
        [True, True, True, True, True, False, False],
        [True, True, True, True, True, True, False],
    ]
    assert arrays["local"].reshape(2, 7).tolist() == [
        [False, True, True, True, True, False, False],
        [False, False, True, True, True, True, False],
    ]


@pytest.mark.trt
def test_text_rotary_pairs_channels_across_head_halves():
    import tensorrt as trt
    import torch

    from families.exaone4_5.checkpoint import BF16
    from families.exaone4_5.decoder import _rotate
    from families.exaone4_5.graph import build_plan, record_output

    def populate(net):
        rows = net.network.add_input("rows", trt.bfloat16, (1, 1, 1, 16))
        cos = net.constant(np.zeros((1, 8), dtype=BF16))
        sin = net.constant(np.ones((1, 8), dtype=BF16))
        position = net.constant(np.zeros((1, 1), dtype=np.int32))
        record_output(net.network, "rotated", _rotate(net, rows, cos, sin, position, 16))

    plan = build_plan(populate, {"rows": ((1, 1, 1, 16),) * 3}, False)
    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    assert engine is not None
    context = engine.create_execution_context()
    rows = torch.arange(16, device="cuda", dtype=torch.bfloat16).reshape(1, 1, 1, 16)
    rotated = torch.empty_like(rows)
    assert context.set_tensor_address("rows", rows.data_ptr())
    assert context.set_tensor_address("rotated", rotated.data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    expected = torch.cat((-rows[..., 8:], rows[..., :8]), dim=-1)
    assert torch.equal(rotated, expected)


@pytest.mark.trt
def test_bf16_storage_is_live_when_builder_serializes(monkeypatch):
    import weakref

    import tensorrt as trt

    from families.exaone4_5.checkpoint import BF16
    from families.exaone4_5.graph import build_plan, record_output

    builder_factory = trt.Builder
    retained = []

    class BuilderProbe:
        def __init__(self, logger):
            self.builder = builder_factory(logger)

        def __getattr__(self, name):
            return getattr(self.builder, name)

        def build_serialized_network(self, network, config):
            assert retained[0]() is not None, "released BF16 constant before serialization"
            return self.builder.build_serialized_network(network, config)

    def populate(net):
        weights = np.ones((1, 16), dtype=BF16)
        retained.append(weakref.ref(weights))
        source = net.network.add_input("source", trt.bfloat16, (1, 16))
        record_output(net.network, "projected", net.linear(source, weights))

    monkeypatch.setattr(trt, "Builder", BuilderProbe)
    assert build_plan(populate, {"source": ((1, 16),) * 3}, False) is not None

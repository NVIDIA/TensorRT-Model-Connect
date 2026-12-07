# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Numerical tests for the TensorRT graph's BF16 and FP32 boundaries."""

from types import SimpleNamespace

import numpy as np
import pytest


pytestmark = [pytest.mark.gpu, pytest.mark.trt]


@pytest.fixture
def execute():
    torch = pytest.importorskip("torch")
    trt = pytest.importorskip("tensorrt")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from families.olmo_hybrid.graph import Graph

    def run(define, inputs, expected):
        dtypes = {torch.float32: trt.float32, torch.bfloat16: trt.bfloat16}
        logger = trt.Logger(trt.Logger.ERROR)
        builder = trt.Builder(logger)
        net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
        cfg = builder.create_builder_config()
        cfg.clear_flag(trt.BuilderFlag.TF32)
        graph = Graph(net)
        nodes = {
            name: net.add_input(name, dtypes[value.dtype], tuple(value.shape))
            for name, value in inputs.items()
        }
        for name, output in define(graph, **nodes).items():
            graph.output(name, output)
        plan = builder.build_serialized_network(net, cfg)
        assert plan is not None
        runtime = trt.Runtime(logger)
        engine = runtime.deserialize_cuda_engine(plan)
        assert engine is not None
        context = engine.create_execution_context()
        assert context is not None
        outputs = {name: torch.empty_like(value) for name, value in expected.items()}
        for name, value in (inputs | outputs).items():
            assert context.set_tensor_address(name, value.data_ptr())
        assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        return outputs

    return torch, run


@pytest.mark.parametrize("norm", ["l2", "rms"])
def test_normalizers_avoid_fp32_square_overflow(execute, norm):
    torch, run = execute
    import tensorrt as trt

    from families.olmo_hybrid.checkpoint import BF16

    x = torch.tensor([[1e30, -2e30, 3e30, 1e30]], device="cuda", dtype=torch.bfloat16)
    y = x.double()
    square = y.square()
    expected = y / ((square.sum(-1, keepdim=True) if norm == "l2" else square.mean(-1, keepdim=True)) + 1e-6).sqrt()
    gamma = np.array([1.5, 0.828125, 1.125, 0.125], dtype=BF16)
    if norm == "rms":
        expected = expected * torch.tensor(gamma.astype(np.float32), device="cuda")
    expected = expected.to(torch.bfloat16)

    def define(g, x):
        if norm == "rms":
            return {"y": g.rms_norm(x, gamma, 1e-6)}
        return {"y": g.cast(g.normalize(x, 1e-6, trt.ReduceOperation.SUM), trt.bfloat16)}

    actual = run(define, {"x": x}, {"y": expected})
    torch.testing.assert_close(actual["y"], expected, rtol=0, atol=0)
    assert torch.isinf(x.float().square()).all()


def test_decay_handles_large_rate_with_small_softplus(execute):
    torch, run = execute
    from families.olmo_hybrid.graph import _decay

    a = torch.tensor([[-100.0, 100.0, -90.0, -10.0]], device="cuda")
    rate = torch.tensor([[100.0, -10.0, 91.0, 10.0]], device="cuda")
    expected = (-rate.double().exp() * torch.nn.functional.softplus(a.double())).exp().float()
    actual = run(lambda g, a, rate: {"y": _decay(g, a, rate)}, {"a": a, "rate": rate}, {"y": expected})
    torch.testing.assert_close(actual["y"], expected, rtol=3e-4, atol=1e-7)
    old = (-rate.exp() * torch.nn.functional.softplus(a)).exp()
    assert not torch.allclose(old, expected, rtol=3e-4, atol=1e-7)


def test_depthwise_products_do_not_round_before_the_sum(execute):
    torch, run = execute
    from families.olmo_hybrid.graph import _convolve

    x = torch.tensor([[256.0], [258.0], [0.0], [0.0]], device="cuda", dtype=torch.bfloat16)
    weights = torch.tensor([[1.0], [-0.9921875], [0.0], [0.0]], device="cuda", dtype=torch.bfloat16)
    sum_fp32 = (x.float() * weights.float()).sum(0, keepdim=True)
    expected = torch.nn.functional.silu(sum_fp32.to(x.dtype).float()).to(x.dtype)
    actual = run(lambda g, x, weights: {"y": _convolve(g, x, weights)}, {"x": x, "weights": weights}, {"y": expected})
    torch.testing.assert_close(actual["y"], expected, rtol=0, atol=0)
    assert float((x * weights).float().sum()) == 0
    assert float(expected.item()) != 0


def test_delta_state_retains_sub_bf16_updates(execute):
    torch, run = execute
    from families.olmo_hybrid.graph import _delta_step

    cfg = SimpleNamespace(linear_heads=1, key_dim=1, value_dim=2)
    data = {
        "q": torch.tensor([[[1.0]]], device="cuda"),
        "k": torch.tensor([[[1.0]]], device="cuda"),
        "v": torch.tensor([[[1.003, 2.005]]], device="cuda"),
        "beta": torch.tensor([[1.0]], device="cuda"),
        "decay": torch.tensor([[1.0]], device="cuda"),
        "state": torch.tensor([[[1.0, 2.0]]], device="cuda"),
    }

    def define(g, **tensors):
        y, state = _delta_step(g, **tensors, cfg=cfg)
        return {"y": y, "final": state}

    expected = {"y": data["v"], "final": data["v"]}
    actual = run(define, data, expected)
    for name, value in expected.items():
        torch.testing.assert_close(actual[name], value, rtol=0, atol=0)
    assert not torch.equal(data["v"].bfloat16().float(), data["v"])

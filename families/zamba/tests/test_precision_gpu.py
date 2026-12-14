# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise widened arithmetic boundaries in the strongly typed engine."""

from types import SimpleNamespace

import pytest


@pytest.mark.gpu
@pytest.mark.trt
def test_overflow_and_accumulation():
    import tensorrt as trt
    import torch

    from families.zamba.graph import _Network, _attention, _recurrent_state

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    graph = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    settings = builder.create_builder_config()
    settings.clear_flag(trt.BuilderFlag.TF32)
    net = _Network(graph)

    x = torch.full((1, 2), 1e21, dtype=torch.bfloat16, device="cuda")
    rms_in = graph.add_input("x", trt.bfloat16, tuple(x.shape))
    dt = torch.tensor([[100.0, -50.0]], dtype=torch.float32, device="cuda")
    dt_in = graph.add_input("dt", trt.float32, tuple(dt.shape))
    state = torch.tensor([[[256.0, 0.5, -256.0]]], dtype=torch.float32, device="cuda")
    state_in = graph.add_input("state", trt.float32, tuple(state.shape))
    unit = net.scalar(1.0, 3)
    zero = net.scalar(0.0, 3)
    half = net.scalar(0.5, 3)
    rhs = torch.ones((1, 2), dtype=torch.bfloat16).view(torch.uint16).numpy()
    weights = torch.tensor([[1.0, 0.5, 1.0]], dtype=torch.bfloat16).view(torch.uint16).numpy()
    linear_in = graph.add_input("linear_in", trt.bfloat16, (1, 3))
    linear_data = state.reshape(1, 3).to(torch.bfloat16).contiguous()

    a_log_gpu = torch.full((1, 1, 3), 100.0, device="cuda")
    zero_dt = torch.zeros((1, 1, 1), device="cuda")
    a_log = graph.add_input("a_log", trt.float32, tuple(a_log_gpu.shape))
    dt_zero = graph.add_input("dt_zero", trt.float32, tuple(zero_dt.shape))
    update, _ = _recurrent_state(net, zero, dt_zero, zero, unit, a_log, zero, state_in, half)

    drive_x = torch.tensor([2.0**126, 0.0, 3.0], device="cuda").reshape(3, 1, 1)
    drive_b = torch.tensor([0.0, 2.0**126, 2.0], device="cuda").reshape(3, 1, 1)
    drive_x_in = graph.add_input("drive_x", trt.float32, tuple(drive_x.shape))
    drive_b_in = graph.add_input("drive_b", trt.float32, tuple(drive_b.shape))
    _, drive_state = _recurrent_state(
        net, drive_x_in, net.scalar(4.25, 3), drive_b_in, unit, zero, zero, zero, half
    )

    q = torch.tensor(
        [[[[1e25, 2, 0, 0], [1e25, 2, 0, 0]], [[2.0**100, 2, 0, 0], [2.0**100, 2, 0, 0]]]],
        dtype=torch.bfloat16,
        device="cuda",
    )
    k = torch.tensor(
        [
            [
                [[1e16, 0, 0, 0], [2e16, 0, 0, 0], [4e16, 0, 0, 0]],
                [[0, 2, 2.0**100, 0], [0, 0, 2.0**100, 0], [2.0**100, 0, 0, 0]],
            ]
        ],
        dtype=torch.bfloat16,
        device="cuda",
    )
    v = torch.tensor(
        [[[[1, 0, 0, 0], [5, 0, 0, 0], [1e38, 0, 0, 0]]]],
        dtype=torch.bfloat16,
        device="cuda",
    )
    v = v.repeat(1, 2, 1, 1)
    q_in, k_in, v_in = (
        graph.add_input(name, trt.bfloat16, tuple(x.shape))
        for name, x in (("q", q), ("k", k), ("v", v))
    )
    masks = torch.tensor([[[[[True, False, False], [True, True, False]]]]])
    active_rows = torch.tensor([[[[[True], [True], [False]]]]])
    attended = _attention(
        net,
        SimpleNamespace(heads=2, head_dim=4),
        q_in,
        k_in,
        v_in,
        (net.constant(masks.numpy()), net.constant(active_rows.numpy())),
    )
    outputs = {
        "attention": net.cast(attended, trt.float32),
        "drive_state": drive_state,
        "norm": net.cast(net.rms_norm(rms_in, rhs, 1e-5), trt.float32),
        "softplus": net.stable_softplus_fp32(dt_in),
        "update": update,
        "linear": net.linear(linear_in, weights, output_dtype=trt.float32),
    }
    for name, tensor in outputs.items():
        tensor.name = name
        graph.mark_output(tensor)
    plan = builder.build_serialized_network(graph, settings)
    assert plan is not None
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    assert engine is not None
    context = engine.create_execution_context()
    assert context is not None
    buffers = {
        name: torch.empty(tuple(tensor.shape), dtype=torch.float32, device="cuda")
        for name, tensor in outputs.items()
    }
    for name, tensor in {
        **buffers,
        "x": x,
        "dt": dt,
        "state": state,
        "linear_in": linear_data,
        "a_log": a_log_gpu,
        "dt_zero": zero_dt,
        "drive_x": drive_x,
        "drive_b": drive_b,
        "q": q,
        "k": k,
        "v": v,
    }.items():
        assert context.set_tensor_address(name, tensor.data_ptr())
    stream = torch.cuda.current_stream()
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()

    assert torch.isinf(x.float().square()).all()
    torch.testing.assert_close(buffers["norm"], torch.ones_like(buffers["norm"]), atol=0, rtol=0)
    naive_softplus = torch.log(1.0 + dt.exp())
    assert torch.isinf(naive_softplus[0, 0]) and naive_softplus[0, 1] == 0
    torch.testing.assert_close(
        buffers["softplus"], torch.nn.functional.softplus(dt), atol=0, rtol=1e-6
    )
    torch.testing.assert_close(
        buffers["linear"], torch.full_like(buffers["linear"], 0.25), atol=0, rtol=0
    )
    narrow_sum = (linear_data[:, 0] + linear_data[:, 1]) + linear_data[:, 2]
    assert narrow_sum.item() == 0.0
    expected_update = torch.nn.functional.silu(torch.full_like(buffers["update"], 0.5)) * 0.5
    torch.testing.assert_close(buffers["update"], expected_update, atol=0, rtol=1e-6)

    assert torch.isnan((-a_log_gpu.exp() * zero_dt).exp()).all()
    plain_scores = (q.float() @ k.float().transpose(-1, -2)) / 2**0.5
    assert torch.isinf(plain_scores[:, 0, ..., :2]).all()
    q_disjoint = q[:, 1].float()
    k_disjoint = k[:, 1, :2].float()
    old_scores = (q_disjoint / q_disjoint.abs().amax(-1, keepdim=True)) @ (
        k_disjoint / k_disjoint.abs().amax(-1, keepdim=True)
    ).transpose(-1, -2)
    assert torch.count_nonzero(old_scores) == 0
    assert torch.isnan(((drive_x * 4.25) * drive_b)[0]).all()
    assert torch.isnan(((drive_b * 4.25) * drive_x)[1]).all()
    torch.testing.assert_close(
        buffers["drive_state"].flatten(),
        torch.tensor([0.0, 0.0, 25.5], device="cuda"),
        atol=0,
        rtol=0,
    )
    mask_gpu = masks.reshape(1, 1, 2, 3).to("cuda")
    reference_scores = (q.double() @ k.double().transpose(-1, -2)) / 2**0.5
    reference_attention = (
        reference_scores.masked_fill(~mask_gpu, -torch.inf).softmax(-1) @ v.double()
    )
    torch.testing.assert_close(
        buffers["attention"], reference_attention.to(torch.bfloat16).float(), atol=0, rtol=0
    )

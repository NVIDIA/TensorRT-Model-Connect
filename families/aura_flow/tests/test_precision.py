# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GPU/TensorRT precision and dynamic-batch parity tests for AuraFlow FP32 and BF16."""

from __future__ import annotations

import numpy as np
import pytest

from tools.variant_coverage import covers_variant

pytestmark = [pytest.mark.gpu, pytest.mark.trt]


def _run_trt(trt, torch, network, builder, inputs: dict, *, dynamic: bool = False):
    logger = trt.Logger(trt.Logger.WARNING)
    config = builder.create_builder_config()
    config.clear_flag(trt.BuilderFlag.TF32)
    if dynamic:
        profile = builder.create_optimization_profile()
        for i in range(network.num_inputs):
            inp = network.get_input(i)
            dims = tuple(inp.shape)
            if -1 in dims:
                low = tuple(1 if d == -1 else d for d in dims)
                high = tuple(2 if d == -1 else d for d in dims)
                profile.set_shape(inp.name, low, high, high)
        config.add_optimization_profile(profile)
    plan = builder.build_serialized_network(network, config)
    assert plan is not None
    engine = trt.Runtime(logger).deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    for name, tensor in inputs.items():
        if -1 in tuple(engine.get_tensor_shape(name)):
            assert context.set_input_shape(name, tuple(tensor.shape))
        assert context.set_tensor_address(name, tensor.data_ptr())
    out_shape = tuple(context.get_tensor_shape("result"))
    result = torch.empty(out_shape, device="cuda", dtype=torch.float32)
    assert context.set_tensor_address("result", result.data_ptr())
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    try:
        with torch.cuda.stream(stream):
            assert context.execute_async_v3(stream.cuda_stream)
    finally:
        stream.synchronize()
    return result.cpu().numpy()


@covers_variant(precision="bf16")
def test_bf16_normalize_and_attention_preserve_precision_and_dynamic_batch() -> None:
    import tensorrt as trt
    import torch

    from families.aura_flow.graph import Graph

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)

    # 1. BF16 normalize computes mean/variance in FP32 and matches exact unit-variance output.
    norm_net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    g = Graph(norm_net, "bf16")
    x = norm_net.add_input("x", trt.bfloat16, (-1, 2, 4))
    out = g.cast(g.normalize(x, 1e-5, center=True), trt.float32)
    g.output(out, "result")

    x_t = torch.tensor(
        [[[2048.0, -2048.0, 2048.0, -2048.0], [1.0, 3.0, 5.0, 7.0]]],
        device="cuda",
        dtype=torch.bfloat16,
    )
    y1 = _run_trt(trt, torch, norm_net, builder, {"x": x_t}, dynamic=True)
    y2 = _run_trt(trt, torch, norm_net, builder, {"x": torch.cat([x_t, x_t], dim=0)}, dynamic=True)
    np.testing.assert_allclose(y1[0, 0], [1.0, -1.0, 1.0, -1.0], rtol=1e-2, atol=1e-2)
    np.testing.assert_allclose(y1, y2[:1], rtol=0, atol=0)
    np.testing.assert_allclose(y2[0], y2[1], rtol=0, atol=0)

    # 2. BF16 fused add_attention matches FP32 reference and produces identical batch=1 vs batch=2 outputs.
    attn_net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    ag = Graph(attn_net, "bf16")
    q = attn_net.add_input("q", trt.bfloat16, (-1, 4, 16, 64))
    k = attn_net.add_input("k", trt.bfloat16, (-1, 4, 16, 64))
    v = attn_net.add_input("v", trt.bfloat16, (-1, 4, 16, 64))
    aout = ag.cast(ag.attention(q, k, v, scale=64.0**-0.5), trt.float32)
    ag.output(aout, "result")

    torch.manual_seed(7)
    qt = torch.randn((1, 4, 16, 64), device="cuda", dtype=torch.bfloat16)
    kt = torch.randn((1, 4, 16, 64), device="cuda", dtype=torch.bfloat16)
    vt = torch.randn((1, 4, 16, 64), device="cuda", dtype=torch.bfloat16)
    actual1 = _run_trt(trt, torch, attn_net, builder, {"q": qt, "k": kt, "v": vt}, dynamic=True)
    actual2 = _run_trt(
        trt,
        torch,
        attn_net,
        builder,
        {"q": torch.cat([qt, qt], dim=0), "k": torch.cat([kt, kt], dim=0), "v": torch.cat([vt, vt], dim=0)},
        dynamic=True,
    )
    expected = torch.nn.functional.scaled_dot_product_attention(qt, kt, vt).float().cpu().numpy()
    np.testing.assert_allclose(actual1, expected, rtol=2e-2, atol=2e-2)
    np.testing.assert_allclose(actual1, actual2[:1], rtol=1e-3, atol=1e-3)

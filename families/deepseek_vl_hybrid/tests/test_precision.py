# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Range and reduction checks for the strongly typed FP32 and BF16 operators."""

import numpy as np
import pytest


@pytest.mark.gpu
@pytest.mark.trt
def test_attention_scales_before_the_dot_and_reductions_stay_fp32():
    import tensorrt as trt
    import torch

    from families.deepseek_vl_hybrid.graph import Graph, create_network, serialize
    from families.deepseek_vl_hybrid.vision import _norm

    logger, builder, net, settings = create_network()
    weights = {"ln.weight": np.ones(4, np.float16), "ln.bias": np.zeros(4, np.float16)}
    graph = Graph(net, weights)
    query = net.add_input("query", trt.float32, (1, 1, 64))
    hidden = net.add_input("hidden", trt.float32, (1, 4))
    keys = graph.const(np.array([[[1e17] * 64, [0] * 64]], np.float32))
    values = graph.const(np.array([[[11], [3]]], np.float32))
    graph.mark(graph.attention(query, keys, values, 0.125), "attended")
    graph.mark(graph.norm(hidden, "ln", 1e-6), "rms")
    weights["lm_head.weight"] = np.full((1, 4), 200, dtype=np.float16)
    graph.mark(graph.linear(hidden, "lm_head"), "projected")
    graph.mark(_norm(graph, hidden, "ln"), "centered")
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(serialize(builder, net, settings, None, graph.buffers))
    context = engine.create_execution_context()
    query = torch.full((1, 1, 64), 1e20, dtype=torch.float32, device="cuda")
    hidden = torch.tensor([[1000, 1002, 998, 1000]], dtype=torch.float32, device="cuda")
    tensors = {"query": query, "hidden": hidden}
    for name in ("attended", "rms", "centered", "projected"):
        tensors[name] = torch.empty(
            tuple(engine.get_tensor_shape(name)), dtype=torch.float32, device="cuda"
        )
    for name, tensor in tensors.items():
        assert context.set_tensor_address(name, tensor.data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()

    assert torch.isinf((query * 1e17).sum())
    assert torch.isinf(hidden.half().square()).all()
    assert torch.isinf((hidden.half() * 200).sum()).all()
    torch.testing.assert_close(tensors["projected"], 200 * hidden.sum(dim=-1, keepdim=True))
    torch.testing.assert_close(tensors["attended"], torch.full_like(tensors["attended"], 11))
    torch.testing.assert_close(tensors["rms"], torch.nn.functional.rms_norm(hidden, (4,), eps=1e-6))
    torch.testing.assert_close(
        tensors["centered"], torch.nn.functional.layer_norm(hidden, (4,), eps=1e-6)
    )


@pytest.mark.gpu
@pytest.mark.trt
def test_projections_are_bf16_gemms_with_fp32_range_and_the_head_stays_fp32():
    import tensorrt as trt
    import torch

    from families.deepseek_vl_hybrid.graph import Graph, create_network, serialize

    logger, builder, net, settings = create_network()
    weight = np.array([[1.0, 2**-9], [3.0, 1.0]], dtype=np.float16)
    weights = {"mlp.up_proj.weight": weight, "lm_head.weight": weight}
    graph = Graph(net, weights)
    value = net.add_input("value", trt.float32, (1, 2))
    graph.mark(graph.linear(value, "mlp.up_proj"), "projection")
    graph.mark(graph.linear(value, "lm_head"), "head")
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(serialize(builder, net, settings, None, graph.buffers))
    context = engine.create_execution_context()
    inputs = np.array([[70001.0, 1.0]], dtype=np.float32)
    tensors = {"value": torch.tensor(inputs, device="cuda")}
    for name in ("projection", "head"):
        tensors[name] = torch.empty((1, 2), dtype=torch.float32, device="cuda")
    for name, tensor in tensors.items():
        assert context.set_tensor_address(name, tensor.data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()

    def bf16(array):
        return torch.tensor(array, dtype=torch.float32).to(torch.bfloat16).float().numpy()

    projection = bf16(bf16(inputs) @ bf16(weight.astype(np.float32)).T)
    # FP16 operands would overflow at 70001; BF16 keeps the FP32 exponent range.
    np.testing.assert_array_equal(tensors["projection"].cpu().numpy(), projection)
    np.testing.assert_allclose(
        tensors["head"].cpu().numpy(), inputs @ weight.astype(np.float32).T, rtol=1e-6
    )
    assert not np.array_equal(tensors["projection"].cpu().numpy(), tensors["head"].cpu().numpy())

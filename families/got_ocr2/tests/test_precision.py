# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Range and reduction checks for the strongly typed FP32 operators."""

import numpy as np
import pytest


@pytest.mark.gpu
@pytest.mark.trt
def test_attention_scales_before_the_dot_and_reductions_stay_fp32():
    import tensorrt as trt
    import torch

    from families.got_ocr2.config import CHART_VISION_EPSILON
    from families.got_ocr2.graph import Graph, create_network, serialize
    from families.got_ocr2.vision import _norm

    logger, builder, net, settings = create_network()
    weights = {"ln.weight": np.ones(4, np.float32), "ln.bias": np.zeros(4, np.float32)}
    graph = Graph(net, weights)
    query = net.add_input("query", trt.float32, (1, 1, 64))
    hidden = net.add_input("hidden", trt.float32, (1, 4))
    keys = graph.const(np.array([[[1e17] * 64, [0] * 64]], np.float32))
    values = graph.const(np.array([[[11], [3]]], np.float32))
    graph.mark(graph.attention(query, keys, values, 0.125), "attended")
    graph.mark(graph.norm(hidden, "ln", 1e-6), "rms")
    graph.mark(_norm(graph, hidden, "ln"), "centered")
    small = net.add_input("small", trt.float32, (1, 4))
    graph.mark(_norm(graph, small, "ln", CHART_VISION_EPSILON), "chart_centered")
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(serialize(builder, net, settings, None, graph.buffers))
    context = engine.create_execution_context()
    query = torch.full((1, 1, 64), 1e20, dtype=torch.float32, device="cuda")
    hidden = torch.tensor([[1000, 1002, 998, 1000]], dtype=torch.float32, device="cuda")
    small = torch.tensor([[-1e-3, 1e-3, -2e-3, 2e-3]], dtype=torch.float32, device="cuda")
    tensors = {"query": query, "hidden": hidden, "small": small}
    for name in ("attended", "rms", "centered", "chart_centered"):
        tensors[name] = torch.empty(tuple(engine.get_tensor_shape(name)), dtype=torch.float32, device="cuda")
    for name, tensor in tensors.items():
        assert context.set_tensor_address(name, tensor.data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()

    assert torch.isinf((query * 1e17).sum())
    assert torch.isinf(hidden.half().square()).all()
    torch.testing.assert_close(tensors["attended"], torch.full_like(tensors["attended"], 11))
    torch.testing.assert_close(tensors["rms"], torch.nn.functional.rms_norm(hidden, (4,), eps=1e-6))
    torch.testing.assert_close(tensors["centered"], torch.nn.functional.layer_norm(hidden, (4,), eps=1e-6))
    chart = torch.nn.functional.layer_norm(small, (4,), eps=CHART_VISION_EPSILON)
    assert not torch.allclose(chart, torch.nn.functional.layer_norm(small, (4,), eps=1e-6))
    torch.testing.assert_close(tensors["chart_centered"], chart)

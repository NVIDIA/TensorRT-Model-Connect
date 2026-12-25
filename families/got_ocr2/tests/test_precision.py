# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Range and reduction checks for the strongly typed FP32 operators."""

import numpy as np
import pytest

from tools.variant_coverage import covers_variant


@pytest.mark.gpu
@pytest.mark.trt
@covers_variant(precision="fp32")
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


def test_build_accepts_fp16_and_fp32_only(tmp_path):
    from dataclasses import replace

    from tensorrt_model_connect import BuildRequest
    from families.got_ocr2.model import build

    request = BuildRequest(tmp_path, tmp_path / "out.bundle", "got_ocr2", "images_text_to_text", "fp16")
    for precision in ("fp16", "fp32"):
        with pytest.raises(FileNotFoundError):
            build(replace(request, precision=precision), None)
    for precision in ("bf16", "int8", "fp8"):
        with pytest.raises(ValueError, match="fp16 or fp32"):
            build(replace(request, precision=precision), None)


@pytest.mark.gpu
@pytest.mark.trt
@covers_variant(precision="fp16")
def test_fp16_operators_follow_fp32_with_fp32_statistics_and_io():
    import tensorrt as trt
    import torch

    from families.got_ocr2.graph import Graph, create_network, serialize
    from families.got_ocr2.vision import _norm

    rng = np.random.default_rng(7)
    weights = {"ln.weight": rng.uniform(0.5, 1.5, 64).astype(np.float32),
               "ln.bias": rng.normal(0, 0.1, 64).astype(np.float32),
               "fc.weight": rng.normal(0, 0.05, (32, 64)).astype(np.float32),
               "fc.bias": rng.normal(0, 0.1, 32).astype(np.float32)}
    inputs = {"query": rng.normal(0, 1, (2, 5, 64)), "key": rng.normal(0, 1, (2, 7, 64)),
              "value": rng.normal(0, 1, (2, 7, 64)),
              "bias": rng.normal(0, 1, (2, 5, 7)), "hidden": 1000 + rng.normal(0, 30, (5, 64)),
              "small": rng.normal(0, 1, (5, 64))}
    mask = np.zeros((5, 7), np.float32)
    mask[np.triu_indices(5, 3, 7)] = -1e30
    inputs["mask"] = mask
    results = {}
    for precision in ("fp32", "fp16"):
        logger, builder, net, settings = create_network()
        graph = Graph(net, weights, precision)
        tensors = {name: net.add_input(name, trt.float32, value.shape) for name, value in inputs.items()}
        attended = graph.attention(tensors["query"], tensors["key"], tensors["value"], 0.125, tensors["mask"],
                                   tensors["bias"])
        graph.mark(graph.cast(attended, trt.float32), "attended")
        graph.mark(graph.norm(tensors["hidden"], "ln", 1e-6), "rms")
        graph.mark(_norm(graph, tensors["hidden"], "ln"), "centered")
        graph.mark(graph.linear(graph.gelu(graph.cast(tensors["small"], graph.dtype)), "fc", bias=True),
                   "projected")
        engine = trt.Runtime(logger).deserialize_cuda_engine(serialize(builder, net, settings, None, graph.buffers))
        context = engine.create_execution_context()
        buffers = {name: torch.tensor(value, dtype=torch.float32, device="cuda") for name, value in inputs.items()}
        for name in ("attended", "rms", "centered", "projected"):
            assert engine.get_tensor_dtype(name) == trt.float32
            buffers[name] = torch.empty(tuple(engine.get_tensor_shape(name)), dtype=torch.float32, device="cuda")
        for name, tensor in buffers.items():
            assert context.set_tensor_address(name, tensor.data_ptr())
        assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        results[precision] = {name: buffers[name].cpu() for name in ("attended", "rms", "centered", "projected")}
    for name, expected in results["fp32"].items():
        actual = results["fp16"][name]
        assert torch.isfinite(actual).all(), name
        torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2, msg=name)

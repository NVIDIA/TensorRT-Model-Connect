# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import numpy as np
import pytest


@pytest.mark.gpu
@pytest.mark.trt
def test_unrouted_overflow_cannot_poison_hidden_states():
    torch = pytest.importorskip("torch")
    trt = pytest.importorskip("tensorrt")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from families.nllb_moe.graph import Graph

    class Weights:
        def get(self, name, shape):
            if name.endswith("bias"):
                return np.zeros(shape, dtype=np.float32)
            scale = 3e20 if "expert_1" in name else 1.0
            return np.eye(*shape, dtype=np.float32) * np.float32(scale)

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    settings = builder.create_builder_config()
    settings.builder_optimization_level = 3
    settings.clear_flag(trt.BuilderFlag.TF32)
    graph = Graph(network, SimpleNamespace(width=4), SimpleNamespace(ffn_width=4), Weights())
    x = network.add_input("x", trt.float32, (1, 1, 4))
    gates = network.add_input("gates", trt.float32, (1, 1, 2))
    y = graph.expert_group(x, gates, "ffn", range(2))
    y.name = "y"
    network.mark_output(y)
    plan = builder.build_serialized_network(network, settings)
    assert plan is not None
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    assert engine is not None
    execution = engine.create_execution_context()
    assert execution is not None
    values = torch.ones((1, 1, 4), dtype=torch.float32, device="cuda")
    routing = torch.tensor([[[1.0, 0.0]]], dtype=torch.float32, device="cuda")
    output = torch.empty_like(values)
    for name, tensor in {"x": values, "gates": routing, "y": output}.items():
        assert execution.set_tensor_address(name, tensor.data_ptr())
    assert execution.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    torch.testing.assert_close(output, values)


@pytest.mark.gpu
@pytest.mark.trt
def test_fully_masked_rows_ignore_future_and_masked_keys():
    torch = pytest.importorskip("torch")
    trt = pytest.importorskip("tensorrt")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from families.nllb_moe.graph import Graph

    class IdentityWeights:
        def get(self, name, shape):
            return (
                np.zeros(shape, dtype=np.float32)
                if name.endswith("bias")
                else np.eye(*shape, dtype=np.float32)
            )

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    settings = builder.create_builder_config()
    settings.builder_optimization_level = 3
    settings.clear_flag(trt.BuilderFlag.TF32)
    graph = Graph(
        network, SimpleNamespace(width=4), SimpleNamespace(attention_heads=1), IdentityWeights()
    )
    x = network.add_input("x", trt.float32, (1, 2, 4))
    mask = network.add_input("mask", trt.float32, (1, 1, 2, 2))
    y = graph.attention(x, x, mask, "attention")
    y.name = "y"
    network.mark_output(y)
    plan = builder.build_serialized_network(network, settings)
    assert plan is not None
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    assert engine is not None
    execution = engine.create_execution_context()
    assert execution is not None
    values = torch.ones((1, 2, 4), dtype=torch.float32, device="cuda")
    minimum = torch.finfo(torch.float32).min
    padding = torch.tensor(
        [[[[minimum, minimum], [minimum, 0.0]]]], dtype=torch.float32, device="cuda"
    )
    output = torch.empty_like(values)
    for name, tensor in {"x": values, "mask": padding, "y": output}.items():
        assert execution.set_tensor_address(name, tensor.data_ptr())
    for future in (2.0, 5.0):
        values[0, 1].fill_(future)
        assert execution.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        torch.testing.assert_close(output[0, 0], torch.zeros_like(output[0, 0]))
        torch.testing.assert_close(output[0, 1], values[0, 1])

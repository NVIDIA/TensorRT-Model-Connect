# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import numpy as np
import pytest


@pytest.mark.trt
def test_fp32_normalization_and_elu_match_reference():
    import tensorrt as trt
    import torch

    from families.xcodec.graph import Graph

    values = np.asarray([[2000, -2000, 4000, -4000]], dtype=np.float32)
    # Squared deviations overflow in FP16 even though the result is in [-2, 2].
    expected = values / np.sqrt(np.mean(values**2, axis=1, keepdims=True) + 1e-5)
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    config = builder.create_builder_config()
    config.clear_flag(trt.BuilderFlag.TF32)
    graph = Graph(
        network, {"norm.weight": np.ones(4, np.float32), "norm.bias": np.zeros(4, np.float32)}
    )
    source = network.add_input("source", trt.float32, values.shape)
    result = graph.norm(source, "norm")
    result.name = "result"
    network.mark_output(result)
    activated = graph.activation(result, trt.ActivationType.ELU)
    activated.name = "activated"
    network.mark_output(activated)
    plan = builder.build_serialized_network(network, config)
    assert plan is not None
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    assert engine is not None
    context = engine.create_execution_context()
    source_device = torch.as_tensor(values, device="cuda")
    result_device = torch.empty_like(source_device)
    activated_device = torch.empty_like(source_device)
    assert context.set_tensor_address("source", source_device.data_ptr())
    assert context.set_tensor_address("result", result_device.data_ptr())
    assert context.set_tensor_address("activated", activated_device.data_ptr())
    stream = torch.cuda.current_stream()
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    np.testing.assert_allclose(result_device.cpu().numpy(), expected, atol=2e-7, rtol=0)
    expected_elu = np.where(expected < 0, np.expm1(expected), expected)
    np.testing.assert_allclose(activated_device.cpu().numpy(), expected_elu, atol=2e-7, rtol=0)


@pytest.mark.trt
def test_decoder_weight_errors_precede_both_serializations(monkeypatch):
    from families.xcodec import graph

    validated = []

    class Builder:
        def __init__(self, logger):
            pass

        def build_serialized_network(self, network, config):
            pytest.fail("serialization started before both networks were validated")

    def prepare(builder, weights, mode, precision="fp32"):
        validated.append(mode)
        if mode == "decode":
            raise ValueError("checkpoint is missing fc2.weight")
        return object(), None

    monkeypatch.setattr(graph.trt, "Builder", Builder)
    monkeypatch.setattr(graph, "_prepare_network", prepare)
    with pytest.raises(ValueError, match="fc2.weight"):
        next(graph.compile_engines({}, verbose=False))
    assert validated == ["encode", "decode"]

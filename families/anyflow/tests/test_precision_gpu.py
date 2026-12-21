# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest


def _engine(trt, build, configure=None):
    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    config = builder.create_builder_config() if configure is None else configure(builder)
    assert not config.get_flag(trt.BuilderFlag.TF32) or configure is None
    if configure is None:
        config.clear_flag(trt.BuilderFlag.TF32)
    inputs, output = build(network)
    output.name = "output"
    network.mark_output(output)
    plan = builder.build_serialized_network(network, config)
    assert plan is not None
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    assert engine is not None
    return engine, inputs


def _execute(torch, engine, inputs, output_shape, dtype):
    context = engine.create_execution_context()
    assert context is not None
    result = torch.empty(output_shape, dtype=dtype, device="cuda")
    for name, tensor in {**inputs, "output": result}.items():
        assert context.set_tensor_address(name, tensor.data_ptr())
    stream = torch.cuda.current_stream()
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    return result


@pytest.mark.gpu
def test_denoiser_linear_adds_bias_before_bfloat16_rounding():
    import ml_dtypes
    import tensorrt as trt
    import torch

    from families.anyflow.denoiser_builder import _Graph

    kept = []

    def build(network):
        class SingleLinear(_Graph):
            def weights(self, name, shape):
                if name.endswith(".weight"):
                    return np.full(shape, 1.0, dtype=ml_dtypes.bfloat16)
                return np.full(shape, -1.0, dtype=ml_dtypes.bfloat16)

        graph = SingleLinear(network, {})
        kept.append(graph)
        x = network.add_input("input", trt.float32, (1, 2))
        output = graph.linear(x, "linear", 2, 1)
        return {"input": torch.tensor([[1.0, 0.00390625]], device="cuda")}, output

    engine, inputs = _engine(trt, build)
    result = _execute(torch, engine, inputs, (1, 1), torch.bfloat16)
    assert result.item() == 0.00390625


@pytest.mark.gpu
def test_spatial_attention_uses_float32_scores_at_checkpoint_key_count():
    import tensorrt as trt
    import torch

    from families.anyflow.vae_builder import _spatial_attention_fp32

    def build(network):
        q_shape, kv_shape = (1, 1, 1, 384), (1, 1, 6240, 384)
        q = network.add_input("query", trt.float32, q_shape)
        k = network.add_input("key", trt.float32, kv_shape)
        v = network.add_input("value", trt.float32, kv_shape)
        query = torch.ones(q_shape, device="cuda")
        key = torch.zeros(kv_shape, device="cuda")
        key[:, :, :2, 0] = 16384.0
        key[:, :, 0, 1] = 1.0
        value = torch.ones(kv_shape, device="cuda")
        value[:, :, 0, :] += 1.0
        output = _spatial_attention_fp32(network, q, k, v)
        assert network.num_layers == 3
        return {"query": query, "key": key, "value": value}, output

    engine, inputs = _engine(trt, build)
    result = _execute(torch, engine, inputs, (1, 1, 1, 384), torch.float32)
    torch.testing.assert_close(result, torch.full_like(result, 1.0 + 1.0 / (1.0 + np.exp(-1.0))))


@pytest.mark.gpu
def test_time_embedding_fp32_does_not_allow_tf32():
    import tensorrt as trt
    import torch

    from families.anyflow.denoiser_builder import _Graph, _builder_config

    kept = []

    def build(network):
        class ScalarLinear(_Graph):
            def weights(self, name, shape):
                value = 1.0 if name.endswith(".weight") else -1.0
                return np.full(shape, value, dtype=np.float32)

        graph = ScalarLinear(network, {})
        kept.append(graph)
        x = network.add_input("input", trt.float32, (1, 1))
        return {"input": torch.tensor([[1.0 + 2**-12]], device="cuda")}, graph.linear(
            x, "time", 1, 1, fp32=True
        )

    engine, inputs = _engine(trt, build, _builder_config)
    result = _execute(torch, engine, inputs, (1, 1), torch.float32)
    assert result.item() == 2**-12


@pytest.mark.gpu
def test_query_scale_rounds_at_the_bfloat16_boundary_only():
    import tensorrt as trt
    import torch

    from families.anyflow.denoiser_builder import _Graph

    kept = []

    def build(network):
        graph = _Graph(network, {})
        kept.append(graph)
        x = network.add_input("input", trt.bfloat16, (1, 1))
        return {
            "input": torch.tensor([[3.546875]], dtype=torch.bfloat16, device="cuda")
        }, graph.scale_query(x)

    engine, inputs = _engine(trt, build)
    result = _execute(torch, engine, inputs, (1, 1), torch.bfloat16)
    assert result.item() == 0.314453125


@pytest.mark.gpu
@pytest.mark.parametrize("emit_caches", [False, True])
def test_vae_first_frame_exports_only_needed_caches(emit_caches):
    import tensorrt as trt

    from families.anyflow.vae_builder import _VaeGraph

    class TestGraph(_VaeGraph):
        def weights(self, name, shape):
            return np.ones(shape, dtype=np.float32)

    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    graph = TestGraph(network, {}, decode_first=True, emit_caches=emit_caches)
    source = network.add_input("input", trt.float32, (1, 1, 1, 4, 4))
    decoded = graph.cached_conv(source, "conv", 1, (3, 3, 3))
    assert tuple(decoded.shape) == (1, 1, 1, 4, 4)
    assert network.num_outputs == int(emit_caches)
    if emit_caches:
        assert network.get_output(0).name == "next_cache_0"

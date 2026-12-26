# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the native strongly typed arithmetic with BF16 storage."""

import numpy as np
import pytest

from tools.variant_coverage import covers_variant


pytestmark = pytest.mark.trt


def _execute(source, define, precision="fp32"):
    import tensorrt as trt
    import torch

    from ..graph import Graph

    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.clear_flag(trt.BuilderFlag.TF32)
    graph = Graph(network, precision)
    input_tensor = network.add_input("input", trt.bfloat16, source.shape)
    graph.output("output", define(graph, input_tensor))
    serialized = builder.build_serialized_network(network, options)
    assert serialized is not None
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(serialized)
    context = engine.create_execution_context()
    x = torch.as_tensor(source, dtype=torch.bfloat16, device="cuda")
    shape = tuple(engine.get_tensor_shape("output"))
    y = torch.empty(shape, dtype=torch.float32, device="cuda")
    assert context.set_tensor_address("input", x.data_ptr())
    assert context.set_tensor_address("output", y.data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    return y.cpu().numpy()


def test_rms_does_not_square_large_values_before_scaling():
    from ..checkpoint import BF16

    x = np.array([[2.0**72, -(2.0**72), 2.0**72, -(2.0**72)]], dtype=np.float32)
    gamma = np.ones(4, dtype=BF16)
    with np.errstate(over="ignore"):
        assert np.isinf(np.square(x).mean())
    actual = _execute(x, lambda graph, tensor: graph.rms(tensor, gamma, 1e-6))
    np.testing.assert_array_equal(actual, np.sign(x))


@covers_variant(precision="fp32")
def test_projected_swiglu_product_keeps_fraction_through_down_projection():
    from ..checkpoint import BF16

    x = np.ones((1, 1), dtype=np.float32)
    gates = np.array([[258], [256]], dtype=BF16)
    ups = np.array([[258], [256]], dtype=BF16)
    down = np.array([[1, -1]], dtype=BF16)
    fp32_products = (gates.astype(np.float32) * ups.astype(np.float32)).flatten()
    expected = fp32_products[0] - fp32_products[1]
    rounded = fp32_products.astype(BF16).astype(np.float32)
    assert rounded[0] - rounded[1] != expected

    def define(graph, tensor):
        return graph.linear(
            graph.swiglu(graph.linear(tensor, gates), graph.linear(tensor, ups)), down
        )

    actual = _execute(x, define)
    np.testing.assert_array_equal(actual, [[expected]])


def test_attention_projection_retains_cancellation_before_reduction():
    from ..checkpoint import BF16

    x = np.array([[258, 256]], dtype=np.float32)
    weight = np.array([[258, -256]], dtype=BF16)
    products = x * weight.astype(np.float32)
    expected = products.sum()
    assert products.astype(BF16).astype(np.float32).sum() != expected
    actual = _execute(x, lambda graph, tensor: graph.linear(tensor, weight))
    np.testing.assert_array_equal(actual, [[expected]])


@covers_variant(precision="bf16")
def test_bf16_projection_rounds_the_product_to_bf16_and_returns_fp32():
    from ..checkpoint import BF16

    x = np.array([[258, 256]], dtype=np.float32)
    weight = np.array([[258, -256]], dtype=BF16)
    exact = (x * weight.astype(np.float32)).sum()
    rounded = np.float32(exact).astype(BF16).astype(np.float32)
    assert rounded != exact
    actual = _execute(x, lambda graph, tensor: graph.linear(tensor, weight), "bf16")
    assert actual.dtype == np.float32
    np.testing.assert_array_equal(actual, [[rounded]])


def _window_engine(logger, window, capacity):
    from types import SimpleNamespace

    import tensorrt as trt

    from ..checkpoint import BF16
    from ..config import SLIDING
    from ..graph import Graph, _attention

    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.clear_flag(trt.BuilderFlag.TF32)
    graph = Graph(network)
    cfg = SimpleNamespace(
        heads=2,
        kv_heads=1,
        head_dim=2,
        kv_width=2,
        attention_width=4,
        layer_types=(SLIDING,),
        sliding_window=window,
        uses_rope=lambda _index: False,
    )
    values = {
        "q_proj": np.zeros((4, 2), dtype=BF16),
        "k_proj": np.zeros((2, 2), dtype=BF16),
        "v_proj": np.eye(2, dtype=BF16),
        "o_proj": np.eye(4, dtype=BF16),
    }

    def weight(name):
        return values[name.split(".")[-2]]

    hidden = network.add_input("hidden", trt.float32, (1, 2))
    position = network.add_input("position", trt.int32, (1,))
    result = _attention(
        graph,
        cfg,
        0,
        SimpleNamespace(tensor=weight),
        hidden,
        capacity,
        graph.constant(np.arange(capacity, dtype=np.int32)),
        position,
        None,
    )
    graph.output("output", result)
    plan = builder.build_serialized_network(network, options)
    assert plan is not None
    return plan


def _window_rows(engine, source):
    import torch

    capacity = len(source)
    context = engine.create_execution_context()
    dtype = torch.bfloat16
    # The last slot stays outside the prefill/decode range and carries a masked infinity.
    history = torch.full((capacity, 2), torch.inf, device="cuda", dtype=dtype)
    keys = torch.zeros_like(history)
    present = {
        "present_k_0": torch.empty((1, 2), device="cuda", dtype=dtype),
        "present_v_0": torch.empty((1, 2), device="cuda", dtype=dtype),
    }
    hidden = torch.empty((1, 2), device="cuda", dtype=torch.float32)
    position = torch.empty(1, device="cuda", dtype=torch.int32)
    result = torch.empty((1, 4), device="cuda", dtype=torch.float32)
    bindings = {
        "cache_k_0": keys,
        "cache_v_0": history,
        "hidden": hidden,
        "position": position,
        "output": result,
        **present,
    }
    for name, tensor in bindings.items():
        assert context.set_tensor_address(name, tensor.data_ptr())
    outputs = []
    for index, row in enumerate(source[:-1]):
        hidden.copy_(row)
        position.fill_(index)
        assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        outputs.append(result.cpu().numpy().copy())
        history[index : index + 1].copy_(present["present_v_0"])
        keys[index : index + 1].copy_(present["present_k_0"])
    return np.concatenate(outputs)


def test_sliding_attention_matches_each_reference_row_and_rejects_neighbor_windows():
    import tensorrt as trt
    import torch

    window, capacity = 3, 8
    source = torch.tensor([[i * i, 2 * i] for i in range(capacity)], dtype=torch.float32)
    means = np.stack(
        [source[max(0, i + 1 - window) : i + 1].mean(dim=0).numpy() for i in range(capacity - 1)]
    )
    expected = np.tile(means, (1, 2))
    logger = trt.Logger(trt.Logger.ERROR)
    runtime = trt.Runtime(logger)
    for candidate in (window, window - 1, window + 1):
        engine = runtime.deserialize_cuda_engine(_window_engine(logger, candidate, capacity))
        assert engine is not None
        actual = _window_rows(engine, source)
        assert np.isfinite(actual).all()
        if candidate == window:
            np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=0)
        else:
            assert np.any(np.max(np.abs(actual - expected), axis=1) > 0.5)

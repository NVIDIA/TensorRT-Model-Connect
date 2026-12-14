# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math

import pytest


@pytest.mark.gpu
def test_mixed_scale_state_and_normalization():
    np = pytest.importorskip("numpy")
    trt = pytest.importorskip("tensorrt")
    torch = pytest.importorskip("torch")
    from families.xlstm.network import Graph

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    settings = builder.create_builder_config()
    settings.clear_flag(trt.BuilderFlag.TF32)
    graph = Graph(network)
    values = {
        "query": [[[1.0, -1.0]]],
        "key": [[[800.0], [200.0]]],
        "value": [[[100.0, 1000.0]]],
        "input_gate": [[[-1.0]]],
        "forget_gate": [[[2.0]]],
        "matrix": [[[100.0, 50.0], [12.0, -600.0]]],
        "normalizer": [[[2.0], [1.0]]],
        "scale": [[[-10.0]]],
        "residual": [[256.0, -256.0, 512.0, -512.0]],
    }
    inputs = {
        name: network.add_input(name, trt.float32, np.shape(value))
        for name, value in values.items()
    }
    hidden, state = graph.recurrence(
        *(
            inputs[name]
            for name in (
                "query",
                "key",
                "value",
                "input_gate",
                "forget_gate",
                "matrix",
                "normalizer",
                "scale",
            )
        ),
        query_head=2,
        eps=1e-6,
    )
    rms = graph.normalize(inputs["residual"], 1e-6)
    for name, result in zip(("hidden", "C", "N", "M", "rms"), (hidden, *state, rms), strict=True):
        result.name = name
        network.mark_output(result)
    plan = builder.build_serialized_network(network, settings)
    assert plan is not None
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    tensors = {
        name: torch.tensor(value, dtype=torch.float32, device="cuda")
        for name, value in values.items()
    }
    outputs = {
        name: torch.empty(tuple(engine.get_tensor_shape(name)), dtype=torch.float32, device="cuda")
        for name in ("hidden", "C", "N", "M", "rms")
    }
    for name, tensor in (tensors | outputs).items():
        assert context.set_tensor_address(name, tensor.data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()

    q, k, v, i, f, c, n, m, x = (np.asarray(value, dtype=np.float64) for value in values.values())
    log_f = -np.logaddexp(0, -f) + m
    next_m = np.maximum(log_f, i)
    next_c = np.exp(log_f - next_m) * c + np.exp(i - next_m) * (k @ v)
    next_n = np.exp(log_f - next_m) * n + np.exp(i - next_m) * k
    q = q / math.sqrt(2)
    expected = (q @ next_c) / (np.maximum(np.abs(q @ next_n), np.exp(-next_m)) + 1e-6)
    np.testing.assert_allclose(outputs["hidden"].cpu(), expected, rtol=2e-5)
    np.testing.assert_allclose(outputs["C"].cpu(), next_c, rtol=2e-5)
    np.testing.assert_allclose(outputs["N"].cpu(), next_n, rtol=2e-5)
    np.testing.assert_allclose(outputs["M"].cpu(), next_m, rtol=2e-5)
    np.testing.assert_allclose(outputs["rms"].cpu(), x / np.sqrt(np.mean(x**2) + 1e-6), rtol=2e-5)
    assert next_c.max() > np.finfo(np.float16).max
    assert x.max() ** 2 > np.finfo(np.float16).max

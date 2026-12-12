# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from families.cpmant.checkpoint import Config
from families.cpmant.positions import relative_buckets
from families.cpmant.tests.test_checkpoint import CONFIG


def test_signed_exact_and_saturated_buckets():
    config = Config.from_dict(CONFIG)
    offsets = np.array([-31, -16, -3, -2, -1, 0, 1, 2, 3, 16, 31])
    np.testing.assert_array_equal(
        relative_buckets(config, 32)[31 + offsets],
        [3, 3, 2, 2, 1, 0, 5, 6, 6, 7, 7],
    )


@pytest.mark.gpu
def test_inactive_cache_rows_have_zero_attention_probability():
    trt = pytest.importorskip("tensorrt")
    torch = pytest.importorskip("torch", minversion="2.6")
    if not torch.cuda.is_available():
        pytest.skip("requires a CUDA device")

    from families.cpmant.graph import _attention, _Network

    config = Config.from_dict({**CONFIG, "dim_head": 1})
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.clear_flag(trt.BuilderFlag.TF32)
    net = _Network(network)
    query = network.add_input("query", trt.float32, (1, 1, 1, 1))
    values = network.add_input("values", trt.float32, (1, 1, 3, 1))
    keys = net.constant(np.zeros((1, 1, 3, 1), dtype=np.float32))
    active = np.array([True, True, False])
    bias = net.constant(np.array([[[[-1e31, -1e31, 0]]]], dtype=np.float32))
    output = _attention(
        net,
        config,
        query,
        keys,
        values,
        (net.constant(active.reshape(1, 1, 1, 3)), net.constant(active.reshape(1, 1, 3, 1))),
        bias,
    )
    output.name = "output"
    network.mark_output(output)
    plan = builder.build_serialized_network(network, options)
    assert plan is not None
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    assert engine is not None
    execution = engine.create_execution_context()
    assert execution is not None
    tensors = {
        "query": torch.zeros((1, 1, 1, 1), device="cuda"),
        "values": torch.tensor([2.0, 4.0, float("nan")], device="cuda").reshape(1, 1, 3, 1),
        "output": torch.empty((1, 1, 1, 1), device="cuda"),
    }
    for name, tensor in tensors.items():
        assert execution.set_tensor_address(name, tensor.data_ptr())
    stream = torch.cuda.current_stream()
    assert execution.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    assert tensors["output"].item() == 3.0

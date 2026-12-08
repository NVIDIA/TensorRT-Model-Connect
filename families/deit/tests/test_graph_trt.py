# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise layer normalization where narrow statistics overflow or lose epsilon."""

import numpy as np
import pytest

from tools.variant_coverage import covers_variant

pytestmark = [pytest.mark.gpu, pytest.mark.trt]


@covers_variant(precision="fp32")
def test_layer_norm_preserves_variance_and_epsilon():
    import tensorrt as trt
    import torch
    from torch.nn.functional import layer_norm

    from families.deit.graph import _layer_norm

    # The first row's squared deviations overflow FP16. The second row's
    # variance is zero, where an FP16 epsilon would underflow to zero.
    values = np.array([[1024, -1024, 512, -512], [1, 1, 1, 1]], dtype=np.float32)
    weights = {
        "norm.weight": np.array([1, 2, 0.5, 3], dtype=np.float32),
        "norm.bias": np.array([1, 2, 3, 4], dtype=np.float32),
    }
    epsilon = 1e-12
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    config = builder.create_builder_config()
    config.builder_optimization_level = 3
    source = network.add_input("source", trt.float32, values.shape)
    output = _layer_norm(network, source, weights, "norm", epsilon)
    output.name = "normalized"
    network.mark_output(output)
    plan = builder.build_serialized_network(network, config)
    assert plan is not None
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    assert engine is not None
    context = engine.create_execution_context()
    assert context is not None

    cpu_source = torch.from_numpy(values)
    gpu_source = cpu_source.to(device="cuda")
    gpu_result = torch.empty_like(gpu_source)
    assert context.set_tensor_address("source", gpu_source.data_ptr())
    assert context.set_tensor_address("normalized", gpu_result.data_ptr())
    stream = torch.cuda.current_stream()
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()

    expected = layer_norm(
        cpu_source,
        (values.shape[-1],),
        torch.from_numpy(weights["norm.weight"]),
        torch.from_numpy(weights["norm.bias"]),
        epsilon,
    )
    torch.testing.assert_close(gpu_result.cpu(), expected, rtol=1e-6, atol=1e-6)

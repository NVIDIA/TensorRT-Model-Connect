# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from tools.variant_coverage import covers_variant


@pytest.mark.gpu
@covers_variant(precision="fp32")
def test_global_response_norm_keeps_the_full_spatial_sum_and_channel_resolution():
    import tensorrt as trt
    import torch

    from families.convnextv2.graph import global_response_norm

    # The largest spatial grid in the checkpoint has 9,216 samples. These
    # inputs overflow an FP16 sum of squares and share the same BF16 value.
    shape = (1, 2, 96, 96)
    source = torch.empty(shape, dtype=torch.float32, device="cuda")
    source[:, 0].fill_(8.0)
    source[:, 1].fill_(8.015625)
    gain = np.ones(2, dtype=np.float32)
    bias = np.zeros(2, dtype=np.float32)
    norm = torch.linalg.vector_norm(source, dim=(2, 3), keepdim=True)
    expected = source * (1 + norm / (norm.mean(dim=1, keepdim=True) + 1e-6))
    assert torch.isinf(source.half().square().sum(dim=(2, 3))).all()
    assert torch.equal(source.bfloat16()[:, 0], source.bfloat16()[:, 1])

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network()
    value = network.add_input("value", trt.float32, shape)
    result = global_response_norm(network, value, gain, bias)
    result.name = "result"
    network.mark_output(result)
    config = builder.create_builder_config()
    serialized = builder.build_serialized_network(network, config)
    assert serialized is not None
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(serialized)
    assert engine is not None
    context = engine.create_execution_context()
    actual = torch.empty_like(source)
    assert context.set_tensor_address("value", source.data_ptr())
    assert context.set_tensor_address("result", actual.data_ptr())
    stream = torch.cuda.current_stream()
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)

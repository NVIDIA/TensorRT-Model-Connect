# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from tools.variant_coverage import covers_variant


def _run_global_response_norm(source, gain, bias):
    import tensorrt as trt
    import torch

    from families.convnextv2.graph import global_response_norm

    dtype = trt.float16 if source.dtype == torch.float16 else trt.float32
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network()
    value = network.add_input("value", dtype, tuple(source.shape))
    result = global_response_norm(network, value, gain, bias)
    assert result.dtype == dtype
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
    return actual


def _overflowing_input(dtype):
    import torch

    # The largest spatial grid in the checkpoint has 9,216 samples. These
    # inputs overflow an FP16 sum of squares and share the same BF16 value.
    source = torch.empty((1, 2, 96, 96), dtype=dtype, device="cuda")
    source[:, 0].fill_(8.0)
    source[:, 1].fill_(8.015625)
    return source


def _expected(source):
    import torch

    wide = source.float()
    norm = torch.linalg.vector_norm(wide, dim=(2, 3), keepdim=True)
    return wide * (1 + norm / (norm.mean(dim=1, keepdim=True) + 1e-6))


@pytest.mark.gpu
@covers_variant(precision="fp32")
def test_global_response_norm_keeps_the_full_spatial_sum_and_channel_resolution():
    import torch

    source = _overflowing_input(torch.float32)
    assert torch.isinf(source.half().square().sum(dim=(2, 3))).all()
    assert torch.equal(source.bfloat16()[:, 0], source.bfloat16()[:, 1])
    gain = np.ones(2, dtype=np.float32)
    bias = np.zeros(2, dtype=np.float32)
    actual = _run_global_response_norm(source, gain, bias)
    torch.testing.assert_close(actual, _expected(source), rtol=1e-6, atol=1e-6)


@pytest.mark.gpu
@covers_variant(precision="fp16")
def test_fp16_global_response_norm_takes_its_statistics_in_fp32():
    import torch

    # The same inputs as fp16 values: an fp16 sum of squares would be infinite.
    source = _overflowing_input(torch.float16)
    assert torch.isinf(source.square().sum(dim=(2, 3))).all()
    gain = np.full(2, 0.5, dtype=np.float32)
    bias = np.full(2, 0.25, dtype=np.float32)
    actual = _run_global_response_norm(source, gain, bias)
    wide = source.float()
    norm = torch.linalg.vector_norm(wide, dim=(2, 3), keepdim=True)
    expected = 0.5 * wide * norm / (norm.mean(dim=1, keepdim=True) + 1e-6) + 0.25 + wide
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual.float(), expected, rtol=2e-3, atol=2e-3)

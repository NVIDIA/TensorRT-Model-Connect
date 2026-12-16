# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Qualification of the FP32 UNet transformer's low-variance normalization."""

import pytest


def _residual_only_weights():
    import numpy as np

    width = 64
    weights = {}
    for name in ("norm", "transformer_blocks.0.norm1", "transformer_blocks.0.norm2", "transformer_blocks.0.norm3"):
        weights[f"test.{name}.weight"] = np.ones(width, dtype=np.float32)
        weights[f"test.{name}.bias"] = np.zeros(width, dtype=np.float32)
    for name in ("proj_in", "proj_out"):
        weights[f"test.{name}.weight"] = np.eye(width, dtype=np.float32)
    for number in (1, 2):
        for projection in ("to_q", "to_k", "to_v", "to_out.0"):
            weights[f"test.transformer_blocks.0.attn{number}.{projection}.weight"] = np.zeros(
                (width, width), dtype=np.float32
            )
    weights["test.transformer_blocks.0.ff.net.0.proj.weight"] = np.zeros((8 * width, width), dtype=np.float32)
    weights["test.transformer_blocks.0.ff.net.2.weight"] = np.zeros((width, 4 * width), dtype=np.float32)
    return weights


@pytest.mark.gpu
@pytest.mark.trt
def test_transformer_groupnorm_against_low_variance_reference():
    import numpy as np
    import tensorrt as trt
    import torch

    from families.marigold import graph, unet
    from families.marigold.model import _compile

    shape = (1, 64, 2, 2)
    weights = _residual_only_weights()

    def populate(network):
        x = network.add_input("x", trt.float32, shape)
        condition = graph.add_constant(network, (1, 2, 64), np.zeros((1, 2, 64), dtype=np.float32))
        out = unet._transformer(network, x, condition, weights, "test", heads=1)
        out.name = "out"
        network.mark_output(out)

    # Identity projections and zero residual branches isolate the spatial GroupNorm.
    plan = _compile(populate, {"x": shape}, {"out": shape}, verbose=False)
    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    assert engine is not None
    context = engine.create_execution_context()
    assert context is not None
    source = torch.tensor([-0.001, 0.001], dtype=torch.float32).repeat(128).reshape(shape)
    reference = source + torch.nn.functional.group_norm(source, num_groups=32, eps=1e-6)
    x = source.to("cuda")
    actual = torch.empty_like(x)
    assert context.set_tensor_address("x", x.data_ptr())
    assert context.set_tensor_address("out", actual.data_ptr())
    stream = torch.cuda.current_stream()
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    torch.testing.assert_close(actual.cpu(), reference, rtol=1e-5, atol=1e-6)

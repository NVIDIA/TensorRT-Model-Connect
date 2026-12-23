# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Qualification of the UNet transformer: FP32 low-variance normalization and the fp16 block."""

import pytest

from tools.variant_coverage import covers_variant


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


def _random_transformer_weights(width, seed=0):
    import numpy as np

    rng = np.random.default_rng(seed)
    weights = {}
    for name in ("norm", "transformer_blocks.0.norm1", "transformer_blocks.0.norm2", "transformer_blocks.0.norm3"):
        weights[f"test.{name}.weight"] = (1 + 0.1 * rng.standard_normal(width)).astype(np.float32)
        weights[f"test.{name}.bias"] = (0.1 * rng.standard_normal(width)).astype(np.float32)

    def dense(name, out, inp):
        weights[f"test.{name}.weight"] = (rng.standard_normal((out, inp)) / np.sqrt(inp)).astype(np.float32)
        weights[f"test.{name}.bias"] = (0.1 * rng.standard_normal(out)).astype(np.float32)

    dense("proj_in", width, width)
    dense("proj_out", width, width)
    for number in (1, 2):
        for projection in ("to_q", "to_k", "to_v"):
            weights[f"test.transformer_blocks.0.attn{number}.{projection}.weight"] = (
                rng.standard_normal((width, width)) / np.sqrt(width)
            ).astype(np.float32)
        dense(f"transformer_blocks.0.attn{number}.to_out.0", width, width)
    dense("transformer_blocks.0.ff.net.0.proj", 8 * width, width)
    dense("transformer_blocks.0.ff.net.2", width, 4 * width)
    return weights


def _run(plan, name, source):
    import tensorrt as trt
    import torch

    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(plan)
    assert engine is not None
    context = engine.create_execution_context()
    x = source.to("cuda")
    actual = torch.empty_like(x)
    assert context.set_tensor_address(name, x.data_ptr())
    assert context.set_tensor_address("out", actual.data_ptr())
    stream = torch.cuda.current_stream()
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    return actual.cpu()


@pytest.mark.gpu
@pytest.mark.trt
@covers_variant(precision="fp16")
def test_fp16_transformer_block_matches_fp32():
    """An fp16 UNet transformer block (FP32 input and output) stays close to the FP32 block."""
    import numpy as np
    import tensorrt as trt
    import torch

    from families.marigold import graph, unet
    from families.marigold.model import _compile

    width, shape = 64, (1, 64, 8, 8)
    weights = _random_transformer_weights(width)
    condition = np.random.default_rng(1).standard_normal((1, 2, width)).astype(np.float32)

    def populate(work_type):
        def define(network):
            x = network.add_input("x", trt.float32, shape)
            h = x if work_type == trt.float32 else network.add_cast(x, work_type).get_output(0)
            context = graph.add_constant(network, (1, 2, width), condition, dtype=graph.weight_type(h))
            out = unet._transformer(network, h, context, weights, "test", heads=1)
            if out.dtype != trt.float32:
                out = network.add_cast(out, trt.float32).get_output(0)
            out.name = "out"
            network.mark_output(out)

        return define

    source = torch.randn(shape, generator=torch.Generator().manual_seed(2))
    results = {
        work_type: _run(_compile(populate(work_type), {"x": shape}, {"out": shape}, verbose=False), "x", source)
        for work_type in (trt.float32, trt.float16)
    }
    assert torch.isfinite(results[trt.float16]).all()
    torch.testing.assert_close(results[trt.float16], results[trt.float32], rtol=2e-2, atol=2e-2)

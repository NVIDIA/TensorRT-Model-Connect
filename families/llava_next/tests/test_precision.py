# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The strongly typed graphs keep FP32 range where FP16 overflows.

RMS normalization, attention scores and the logits run in FP32; the projections
are FP16 GEMMs (FP32 accumulation), like the Hugging Face FP16 model, and the
SwiGLU gate product is formed in FP32.
"""

import numpy as np
import pytest


@pytest.mark.gpu
def test_fp32_arithmetic_avoids_half_overflow():
    trt = pytest.importorskip("tensorrt")
    torch = pytest.importorskip("torch")

    from families.llava_next import graph as g

    if not torch.cuda.is_available():
        pytest.skip("The precision regression requires CUDA")
    logger, builder, net, options = g.network_builder(False)
    source = net.add_input("source", trt.float16, (1, 2))
    one = np.ones((1, 2), dtype=np.float16)
    half = np.array([[1 / 1024]], dtype=np.float16)
    tensors = {
        "rms": g.rms_norm(net, source, one.reshape(2), 1e-5),
        "swiglu": g.swiglu(net, source, one / 8, one / 8, half),
        "logit": g.project_fp32(net, source, np.array([[256, 256]], dtype=np.float16)),
    }
    q = g.reshape(net, source, (1, 1, 2))
    keys = g.constant(net, [[[512, 512], [512, 511]]], np.float16)
    values = g.constant(net, [[[5, 7], [2, 3]]], np.float16)
    tensors["attention"] = g.attention(net, q, keys, values, 2)
    for name, tensor in tensors.items():
        tensor.name = name
        net.mark_output(tensor)

    plan = g.serialize(builder, net, options, "precision regression")
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    src = torch.full((1, 2), 512, dtype=torch.float16, device="cuda")
    assert context.set_tensor_address("source", src.data_ptr())
    results = {}
    for name in tensors:
        dtype = torch.float32 if name == "logit" else torch.float16
        results[name] = torch.empty(
            tuple(engine.get_tensor_shape(name)), dtype=dtype, device="cuda"
        )
        assert context.set_tensor_address(name, results[name].data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    # Check that conversion to the old all-half intermediate behavior fails
    # on these same fixtures.
    assert torch.isinf(src.square()).all()
    assert torch.isinf(src.sum().square())
    assert torch.isinf((src * 256).sum())
    torch.testing.assert_close(results["rms"], torch.ones_like(results["rms"]), rtol=0, atol=0)
    # gate = up = 2 * 512 / 8 = 128, silu(128) * 128 = 16384, down: 16384 / 1024.
    torch.testing.assert_close(
        results["swiglu"], torch.full_like(results["swiglu"], 16), rtol=0, atol=0
    )
    torch.testing.assert_close(
        results["logit"], torch.full_like(results["logit"], 262144), rtol=0, atol=0
    )
    torch.testing.assert_close(
        results["attention"],
        torch.tensor([[[5, 7]]], dtype=torch.float16, device="cuda"),
        rtol=0,
        atol=0,
    )

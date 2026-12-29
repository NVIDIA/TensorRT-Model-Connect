# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pi 0 16-bit graph pieces: weights and products in fp16 or bf16, float32 at the edges."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

ROWS, WIDTH, OUT, HEADS, HEAD_DIM, KEYS = 6, 32, 48, 4, 8, 5


def _request(precision):
    return SimpleNamespace(
        task="images_state_text_to_action_chunk",
        backend="trt",
        precision=precision,
        max_batch_size=1,
        tensor_parallel_size=1,
        context_parallel_size=1,
        dynamic_kv_cache=False,
    )


@pytest.mark.parametrize("precision", ["int8", "fp8", "tf32"])
def test_build_refuses_other_precisions(precision):
    pytest.importorskip("tensorrt")
    from families.pi0.model import build

    with pytest.raises(ValueError, match="precision fp32, fp16 or bf16"):
        build(_request(precision), writer=None)


def _softmax(x):
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


def _run(declare, inputs):
    torch = pytest.importorskip("torch")
    trt = pytest.importorskip("tensorrt")
    from families.pi0 import graph

    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    tensors = {
        name: network.add_input(name, trt.float32, value.shape) for name, value in inputs.items()
    }
    try:
        output = declare(network, tensors)
        output.name = "out"
        network.mark_output(output)
        plan = builder.build_serialized_network(network, builder.create_builder_config())
    finally:
        graph._TYPED_CONSTANTS.clear()
    assert plan is not None
    assert output.dtype == trt.float32
    engine = trt.Runtime(logger).deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    keep = {name: torch.from_numpy(value).cuda() for name, value in inputs.items()}
    for name, tensor in keep.items():
        context.set_tensor_address(name, tensor.data_ptr())
    out = torch.empty(tuple(engine.get_tensor_shape("out")), dtype=torch.float32, device="cuda")
    context.set_tensor_address("out", out.data_ptr())
    context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    return out.cpu().numpy()


@pytest.mark.gpu
@pytest.mark.parametrize("name", ["float16", "bfloat16"])
def test_16_bit_linear_and_attention_track_float32(name):
    trt = pytest.importorskip("tensorrt")
    from families.pi0 import graph

    dtype = getattr(trt, name)
    rng = np.random.default_rng(0)
    x = rng.normal(size=(ROWS, WIDTH)).astype(np.float32)
    weight = rng.normal(scale=0.2, size=(OUT, WIDTH)).astype(np.float32)
    bias = rng.normal(size=(OUT,)).astype(np.float32)
    query = rng.normal(size=(ROWS, HEADS * HEAD_DIM)).astype(np.float32)
    key = rng.normal(size=(KEYS, HEAD_DIM)).astype(np.float32)
    value = rng.normal(size=(KEYS, HEAD_DIM)).astype(np.float32)
    mask = np.where(rng.random((ROWS, KEYS)) < 0.3, -1e9, 0.0).astype(np.float32)
    mask[:, 0] = 0.0
    tolerance = {"float16": 1e-2, "bfloat16": 4e-2}[name]

    linear = _run(lambda net, t: graph.linear(net, t["x"], weight, bias, dtype=dtype), {"x": x})
    np.testing.assert_allclose(linear, x @ weight.T + bias, rtol=tolerance, atol=tolerance * 4)

    def mqa(net, t):
        return graph.attention_mqa(
            net,
            t["q"],
            t["k"],
            t["v"],
            t["mask"],
            heads=HEADS,
            head_dim=HEAD_DIM,
            dtype=dtype,
        )

    rows = query.reshape(ROWS, HEADS, HEAD_DIM).transpose(1, 0, 2)
    probs = _softmax(rows @ key.T * HEAD_DIM**-0.5 + mask)
    expected = (probs @ value).transpose(1, 0, 2).reshape(ROWS, HEADS * HEAD_DIM)
    got = _run(mqa, {"q": query, "k": key, "v": value, "mask": mask})
    np.testing.assert_allclose(got, expected, rtol=tolerance, atol=tolerance)

    batch = np.stack([query, query[::-1]])
    keys = rng.normal(size=batch.shape).astype(np.float32)
    values = rng.normal(size=batch.shape).astype(np.float32)

    def mha(net, t):
        return graph.attention_mha(
            net, t["q"], t["k"], t["v"], heads=HEADS, head_dim=HEAD_DIM, dtype=dtype
        )

    def heads(a):
        return a.reshape(2, ROWS, HEADS, HEAD_DIM).transpose(0, 2, 1, 3)

    probs = _softmax(heads(batch) @ heads(keys).transpose(0, 1, 3, 2) * HEAD_DIM**-0.5)
    expected = (probs @ heads(values)).transpose(0, 2, 1, 3).reshape(batch.shape)
    got = _run(mha, {"q": batch, "k": keys, "v": values})
    np.testing.assert_allclose(got, expected, rtol=tolerance, atol=tolerance)

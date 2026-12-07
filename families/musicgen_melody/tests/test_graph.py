# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import gc
from types import SimpleNamespace
from unittest.mock import MagicMock
import weakref

import numpy as np
import pytest

from families.musicgen_melody.model import weight_norm_conv_weight


def test_lstm_trip_count_remains_live_until_build(monkeypatch):
    pytest.importorskip("tensorrt")
    from families.musicgen_melody.graph import Graph

    graph = Graph.__new__(Graph)
    graph.net = MagicMock()
    graph.weights = []
    graph.linear = MagicMock()
    graph.op = MagicMock()
    constants = []

    def constant(shape, weights):
        tensor = SimpleNamespace(shape=shape, weights=weights)
        constants.append(tensor)
        return SimpleNamespace(get_output=lambda index: tensor)

    monkeypatch.setattr("families.musicgen_melody.graph.trt.Weights", weakref.ref)
    graph.net.add_constant.side_effect = constant
    weights = np.zeros((8, 2), dtype=np.float32)
    bias = np.zeros(8, dtype=np.float32)
    graph.lstm(SimpleNamespace(shape=(1, 3, 2)), weights, weights, bias, bias)
    gc.collect()
    count = constants[0]
    assert count.shape == ()
    assert count.weights() is not None
    assert count.weights().dtype == np.int32
    assert count.weights().item() == 3
    assert any(value is count.weights() for value in graph.weights)
    loop = graph.net.add_loop.return_value
    assert loop.add_trip_limit.call_args.args[0] is count
    loop.add_loop_output.return_value.set_input.assert_called_once_with(1, count)


def test_weight_norm_rejects_zero_norm_and_preserves_fp64_precision():
    # Large FP32 values whose squares overflow float32 (>3.4e38) must still normalize cleanly in FP64.
    big = np.full((2, 4, 3), 1e20, dtype=np.float32)
    scale = np.ones((2, 1, 1), dtype=np.float32)
    out = weight_norm_conv_weight(big, scale)
    assert np.isfinite(out).all()
    assert np.allclose(np.linalg.norm(out.reshape(2, -1), axis=1), 1.0, atol=1e-6)

    zeros = np.zeros((2, 4, 3), dtype=np.float32)
    with pytest.raises(ValueError, match="zero or non-finite"):
        weight_norm_conv_weight(zeros, scale)


def test_typed_const_rejects_fp16_overflow():
    trt = pytest.importorskip("tensorrt")
    from families.musicgen_melody.graph import Graph

    g = Graph(verbose=False)
    with pytest.raises(ValueError, match="FP16 constant overflowed"):
        g.typed_const(np.array([[70000.0]], dtype=np.float32), trt.float16)


@pytest.mark.gpu
@pytest.mark.trt
def test_trt_graph_fp32_attention_mask_and_select_prevent_leakage_and_nan():
    """Execute actual TensorRT engines proving FP32 causal mask and add_select behavior."""
    trt = pytest.importorskip("tensorrt")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    from families.musicgen_melody.graph import Graph

    def run_plan(plan, inputs):
        runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
        engine = runtime.deserialize_cuda_engine(plan)
        assert engine is not None
        ctx = engine.create_execution_context()
        outputs = {}
        for idx in range(engine.num_io_tensors):
            name = engine.get_tensor_name(idx)
            if engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT:
                shape = tuple(engine.get_tensor_shape(name))
                t = outputs[name] = torch.empty(shape, dtype=torch.float32, device="cuda")
            else:
                t = inputs[name] = inputs[name].contiguous()
            ctx.set_tensor_address(name, t.data_ptr())
        stream = torch.cuda.current_stream()
        assert ctx.execute_async_v3(stream.cuda_stream)
        stream.synchronize()
        return outputs

    # 1) Attention with masked future score = +35000 must output exact past value (no leak).
    g = Graph(verbose=False, tf32=True)
    q = g.net.add_input("q", trt.float16, (1, 2, 2))
    k = g.net.add_input("k", trt.float16, (1, 2, 2))
    v = g.net.add_input("v", trt.float16, (1, 2, 2))
    causal = np.array([[[[0.0, np.finfo(np.float32).min], [0.0, 0.0]]]], dtype=np.float32)
    out = g.attention(q, k, v, heads=1, mask=g.const(causal), scale=1.0, fp32_math=True)
    plan = g.finish(out, "out")
    res = run_plan(
        plan,
        {
            "q": torch.tensor([[[100.0, 100.0], [1.0, 0.0]]], dtype=torch.float16, device="cuda"),
            "k": torch.tensor([[[0.0, 0.0], [175.0, 175.0]]], dtype=torch.float16, device="cuda"),
            "v": torch.tensor([[[1.0, 2.0], [99.0, 99.0]]], dtype=torch.float16, device="cuda"),
        },
    )["out"].cpu().numpy()
    assert np.isfinite(res).all()
    assert np.allclose(res[0, 0], [1.0, 2.0], atol=1e-4)

    # 2) add_select on masked text prefix avoids 0 * inf = NaN when audio_emb is inf.
    g2 = Graph(verbose=False, tf32=False)
    mask_in = g2.net.add_input("audio_mask", trt.int32, (1, 2, 1))
    aud_in = g2.net.add_input("audio_emb", trt.float32, (1, 2, 2))
    txt_in = g2.net.add_input("text_padded", trt.float32, (1, 2, 2))
    zero_i32 = g2.const(np.zeros((1, 1, 1), dtype=np.int32), np.int32)
    cond = g2.op(mask_in, zero_i32, trt.ElementWiseOperation.GREATER)
    sel = g2.net.add_select(cond, aud_in, txt_in).get_output(0)
    plan2 = g2.finish(sel, "tail")
    res2 = run_plan(
        plan2,
        {
            "audio_mask": torch.tensor([[[0], [1]]], dtype=torch.int32, device="cuda"),
            "audio_emb": torch.tensor(
                [[[float("inf"), float("inf")], [3.0, 4.0]]], dtype=torch.float32, device="cuda"
            ),
            "text_padded": torch.tensor(
                [[[1.5, -2.5], [0.0, 0.0]]], dtype=torch.float32, device="cuda"
            ),
        },
    )["tail"].cpu().numpy()
    assert np.isfinite(res2).all()
    assert np.allclose(res2[0, 0], [1.5, -2.5])
    assert np.allclose(res2[0, 1], [3.0, 4.0])

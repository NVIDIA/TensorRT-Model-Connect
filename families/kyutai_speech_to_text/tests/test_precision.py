# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest


@pytest.mark.gpu
@pytest.mark.trt
def test_large_rms_reduction_stays_finite():
    torch = pytest.importorskip("torch")
    trt = pytest.importorskip("tensorrt")
    if not torch.cuda.is_available():
        pytest.skip("TensorRT arithmetic regression requires CUDA")

    from families.kyutai_speech_to_text.graph import compile_plan

    def configure(graph):
        hidden = graph.net.add_input("hidden", trt.float32, (1, 2048))
        graph.output("normalized", graph.rms_norm(hidden, "scale", 1e-8))

    logger = trt.Logger(trt.Logger.ERROR)
    plan = compile_plan({"scale.weight": np.ones(2048, dtype=np.float32)}, False, configure)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    assert engine is not None
    context = engine.create_execution_context()
    hidden = torch.full((1, 2048), 512.0, dtype=torch.float32, device="cuda")
    hidden[0, 1::2] *= -1
    normalized = torch.empty_like(hidden)
    assert not torch.isfinite(hidden.to(torch.float16).square()).all().item()
    assert context.set_tensor_address("hidden", hidden.data_ptr())
    assert context.set_tensor_address("normalized", normalized.data_ptr())
    stream = torch.cuda.current_stream()
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    torch.testing.assert_close(normalized, torch.sign(hidden), rtol=0, atol=1e-6)


@pytest.mark.gpu
@pytest.mark.trt
def test_decoder_cache_excludes_exactly_one_expired_frame():
    torch = pytest.importorskip("torch")
    trt = pytest.importorskip("tensorrt")
    if not torch.cuda.is_available():
        pytest.skip("TensorRT window regression requires CUDA")

    from families.kyutai_speech_to_text.config import TEXT_WINDOW
    from families.kyutai_speech_to_text.decoder import append_cache, cache_mask
    from families.kyutai_speech_to_text.graph import compile_plan

    def run_window(window):
        def configure(graph):
            net = graph.net
            step = net.add_input("step", trt.int32, (1,))
            current = net.add_input("current", trt.float32, (1, 1))
            old = net.add_input("past", trt.float32, (window - 1, 1))
            joined, shifted = append_cache(graph, old, current)
            logits = graph.constant(np.zeros((1, 1, window), dtype=np.float32))
            softmax = net.add_softmax(graph.op(logits, cache_mask(graph, step, window), "SUM"))
            softmax.axes = 1 << 2
            weights = softmax.get_output(0)
            graph.output("mean", graph.matmul(weights, graph.reshape(joined, (1, window, 1))))
            graph.output("present", shifted)

        logger = trt.Logger(trt.Logger.ERROR)
        runtime = trt.Runtime(logger)
        engine = runtime.deserialize_cuda_engine(compile_plan({}, False, configure))
        assert engine is not None
        context = engine.create_execution_context()
        position = torch.zeros(1, dtype=torch.int32, device="cuda")
        current = torch.zeros((1, 1), device="cuda")
        past = torch.zeros((window - 1, 1), device="cuda")
        present = torch.empty_like(past)
        mean = torch.zeros((1, 1, 1), device="cuda")
        for name, value in (("step", position), ("current", current), ("mean", mean)):
            assert context.set_tensor_address(name, value.data_ptr())
        stream = torch.cuda.current_stream()
        means = []
        for step in range(378):
            position.fill_(step)
            current.fill_(step)
            assert context.set_tensor_address("past", past.data_ptr())
            assert context.set_tensor_address("present", present.data_ptr())
            assert context.execute_async_v3(stream.cuda_stream)
            stream.synchronize()
            means.append(mean.item())
            past, present = present, past
        return np.array(means)

    positions = np.arange(378, dtype=np.float64)
    expected = (positions + np.maximum(positions - 374, 0)) / 2
    np.testing.assert_allclose(run_window(TEXT_WINDOW), expected, rtol=0, atol=2e-4)
    for wrong_window in (374, 376):
        assert np.max(np.abs(run_window(wrong_window) - expected)) > 0.4


def test_build_refuses_other_precisions(tmp_path):
    from tensorrt_model_connect import BuildRequest

    from families.kyutai_speech_to_text import model

    request = BuildRequest(model_dir=tmp_path, output_path=tmp_path / "b",
                           family="kyutai_speech_to_text", task="speech_transcription",
                           precision="fp16")
    with pytest.raises(ValueError, match="bf16 and fp32"):
        model.build(request, None)


@pytest.mark.gpu
@pytest.mark.trt
def test_bf16_linear_keeps_fp32_io_and_tracks_fp32():
    torch = pytest.importorskip("torch")
    trt = pytest.importorskip("tensorrt")
    if not torch.cuda.is_available():
        pytest.skip("TensorRT precision regression requires CUDA")

    from families.kyutai_speech_to_text.graph import compile_plan

    rng = np.random.default_rng(5)
    weights = {"p.weight": rng.normal(0.0, 0.05, (64, 128)).astype(np.float32)}
    rows = rng.normal(0.0, 1.0, (4, 128)).astype(np.float32)
    outputs = []
    for work in (trt.float32, trt.bfloat16):
        def configure(graph):
            source = graph.net.add_input("rows", trt.float32, rows.shape)
            graph.output("out", graph.linear(source, "p"))

        engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(
            compile_plan(weights, False, configure, work))
        assert engine.get_tensor_dtype("out") == trt.float32
        context = engine.create_execution_context()
        source = torch.from_numpy(rows).cuda()
        out = torch.empty((4, 64), device="cuda")
        assert context.set_tensor_address("rows", source.data_ptr())
        assert context.set_tensor_address("out", out.data_ptr())
        assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        outputs.append(out)
    torch.testing.assert_close(outputs[1], outputs[0], rtol=0, atol=0.02)

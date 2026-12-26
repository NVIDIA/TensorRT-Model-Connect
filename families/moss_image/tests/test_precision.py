# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for MOSS-Image strongly typed graph math and precision boundaries."""

from __future__ import annotations

import numpy as np
import pytest

pytestmark = [pytest.mark.gpu, pytest.mark.trt]


def _run_trt(
    build_fn, inputs: dict[str, np.ndarray], *, precision: str = "bf16"
) -> dict[str, np.ndarray]:
    import tensorrt as trt
    import torch

    from families.moss_image.graph import Graph

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    graph = Graph(network, precision)
    config = builder.create_builder_config()
    config.clear_flag(trt.BuilderFlag.TF32)
    build_fn(graph, builder, config)
    plan = builder.build_serialized_network(network, config)
    assert plan is not None
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    context = engine.create_execution_context()

    device_bufs = {}
    for name, array in inputs.items():
        tensor = torch.from_numpy(np.ascontiguousarray(array)).cuda()
        device_bufs[name] = tensor
        if -1 in tuple(engine.get_tensor_shape(name)):
            context.set_input_shape(name, tuple(array.shape))
        context.set_tensor_address(name, tensor.data_ptr())

    outputs = {}
    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        if engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT:
            shape = tuple(context.get_tensor_shape(name))
            dtype = engine.get_tensor_dtype(name)
            torch_dtype = torch.float32 if dtype == trt.float32 else torch.int32
            buf = torch.empty(shape, dtype=torch_dtype, device="cuda")
            device_bufs[name] = buf
            context.set_tensor_address(name, buf.data_ptr())
            outputs[name] = buf

    stream = torch.cuda.current_stream()
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    return {name: buf.cpu().numpy() for name, buf in outputs.items()}


def test_situ_matches_fp32_reference() -> None:
    import tensorrt as trt

    rng = np.random.default_rng(7)
    hidden = rng.standard_normal((1, 16, 64), dtype=np.float32) * 8.0
    gate = rng.standard_normal((1, 16, 64), dtype=np.float32) * 3.0

    def define(g, builder, config):
        h_in = g.network.add_input("hidden", trt.float32, hidden.shape)
        g_in = g.network.add_input("gate", trt.float32, gate.shape)
        out = g.situ(g.cast(h_in, g.dtype), g.cast(g_in, g.dtype))
        g.output(out, "out")

    actual = _run_trt(define, {"hidden": hidden, "gate": gate})["out"]
    expected = (4.0 * np.tanh(gate / 4.0) / (1.0 + np.exp(-gate))) * (25.0 * np.tanh(hidden / 25.0))
    np.testing.assert_allclose(actual, expected, rtol=2e-2, atol=2e-2)


def _sequential_delta_rule(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    decay_g: np.ndarray,
    beta: np.ndarray,
    state0: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    state = state0.astype(np.float64).copy()
    ref_out = np.zeros_like(v, dtype=np.float64)
    for t in range(q.shape[1]):
        state = state * np.exp(decay_g[:, t].astype(np.float64))[:, None, None]
        kv_mem = np.einsum("hdk,hd->hk", state, k[:, t].astype(np.float64))
        delta = (v[:, t].astype(np.float64) - kv_mem) * beta[:, t].astype(np.float64)[:, None]
        state = state + np.einsum("hd,hk->hdk", k[:, t].astype(np.float64), delta)
        ref_out[:, t] = np.einsum("hdk,hd->hk", state, q[:, t].astype(np.float64))
    return ref_out.astype(np.float32), state.astype(np.float32)


def test_chunked_delta_rule_matches_sequential_recurrence() -> None:
    import tensorrt as trt

    from families.moss_image.deltanet_rows import add_chunked_delta_rule

    rng = np.random.default_rng(11)
    heads, seq_len, dim = 4, 19, 16
    q = rng.standard_normal((heads, seq_len, dim), dtype=np.float32) * 0.25
    k = rng.standard_normal((heads, seq_len, dim), dtype=np.float32)
    k /= np.linalg.norm(k, axis=-1, keepdims=True) + 1e-6
    v = rng.standard_normal((heads, seq_len, dim), dtype=np.float32)
    decay_g = -np.abs(rng.standard_normal((heads, seq_len), dtype=np.float32)) * 0.2
    beta = 1.0 / (1.0 + np.exp(-rng.standard_normal((heads, seq_len), dtype=np.float32)))
    state0 = rng.standard_normal((heads, dim, dim), dtype=np.float32) * 0.1

    def define(g, builder, config):
        profile = builder.create_optimization_profile()
        qi = g.network.add_input("q", trt.float32, (heads, -1, dim))
        ki = g.network.add_input("k", trt.float32, (heads, -1, dim))
        vi = g.network.add_input("v", trt.float32, (heads, -1, dim))
        gi = g.network.add_input("g", trt.float32, (heads, -1))
        bi = g.network.add_input("b", trt.float32, (heads, -1))
        si = g.network.add_input("s", trt.float32, (heads, dim, dim))
        for name in ("q", "k", "v"):
            profile.set_shape(name, (heads, 1, dim), (heads, 16, dim), (heads, 64, dim))
        for name in ("g", "b"):
            profile.set_shape(name, (heads, 1), (heads, 16), (heads, 64))
        config.add_optimization_profile(profile)
        out, st = add_chunked_delta_rule(
            g, q=qi, k=ki, v=vi, decay_g=gi, beta=bi, state=si, num_heads=heads
        )
        g.output(out, "out")
        g.output(st, "state")

    res = _run_trt(
        define,
        {"q": q, "k": k, "v": v, "g": decay_g, "b": beta, "s": state0},
        precision="fp32",
    )
    ref_out, state = _sequential_delta_rule(q, k, v, decay_g, beta, state0)
    np.testing.assert_allclose(res["out"], ref_out, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(res["state"], state, rtol=1e-4, atol=1e-4)


def test_chunked_delta_rule_mixed_decay_magnitudes() -> None:
    import tensorrt as trt

    from families.moss_image.deltanet_rows import add_chunked_delta_rule

    rng = np.random.default_rng(29)
    heads, seq_len, dim = 2, 8, 8
    q = rng.standard_normal((heads, seq_len, dim), dtype=np.float32) * 0.25
    k = rng.standard_normal((heads, seq_len, dim), dtype=np.float32)
    k /= np.linalg.norm(k, axis=-1, keepdims=True) + 1e-6
    v = rng.standard_normal((heads, seq_len, dim), dtype=np.float32)
    decay_g = np.full((heads, seq_len), -0.25, dtype=np.float32)
    decay_g[:, 0] = -1.0e6
    beta = np.full((heads, seq_len), 0.5, dtype=np.float32)
    state0 = rng.standard_normal((heads, dim, dim), dtype=np.float32) * 0.1

    def define(g, builder, config):
        profile = builder.create_optimization_profile()
        qi = g.network.add_input("q", trt.float32, (heads, -1, dim))
        ki = g.network.add_input("k", trt.float32, (heads, -1, dim))
        vi = g.network.add_input("v", trt.float32, (heads, -1, dim))
        gi = g.network.add_input("g", trt.float32, (heads, -1))
        bi = g.network.add_input("b", trt.float32, (heads, -1))
        si = g.network.add_input("s", trt.float32, (heads, dim, dim))
        for name in ("q", "k", "v"):
            profile.set_shape(name, (heads, 1, dim), (heads, seq_len, dim), (heads, 64, dim))
        for name in ("g", "b"):
            profile.set_shape(name, (heads, 1), (heads, seq_len), (heads, 64))
        config.add_optimization_profile(profile)
        out, st = add_chunked_delta_rule(
            g, q=qi, k=ki, v=vi, decay_g=gi, beta=bi, state=si, num_heads=heads
        )
        g.output(out, "out")
        g.output(st, "state")

    res = _run_trt(
        define,
        {"q": q, "k": k, "v": v, "g": decay_g, "b": beta, "s": state0},
        precision="fp32",
    )
    ref_out, state = _sequential_delta_rule(q, k, v, decay_g, beta, state0)
    np.testing.assert_allclose(res["out"], ref_out, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(res["state"], state, rtol=1e-4, atol=1e-4)


def test_softplus_negative_tail_precision() -> None:
    import math

    import tensorrt as trt

    values = np.array([-25.0, -18.0, -10.5, -5.0, 0.0, 5.0, 18.0], dtype=np.float32)

    def define(g, builder, config):
        x_in = g.network.add_input("x", trt.float32, values.shape)
        g.output(g.softplus_fp32(x_in), "out")

    actual = _run_trt(define, {"x": values}, precision="fp32")["out"]
    expected = np.array(
        [math.log1p(math.exp(v)) if v < 0 else v + math.log1p(math.exp(-v)) for v in values],
        dtype=np.float32,
    )
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=0.0)


def test_short_conv_fp32_accumulation_across_history() -> None:
    import tensorrt as trt

    from families.moss_image.deltanet_rows import add_short_conv_rows

    channels, kernel = 4, 4
    conv_state = np.array(
        [
            [0.0, 1.0, 1.0 / 256.0, -1.0],
            [0.5, -0.25, 0.75, 1.25],
            [-1.5, 0.25, 0.5, -0.75],
            [0.125, 0.375, -0.625, 0.875],
        ],
        dtype=np.float32,
    )
    chunk1 = np.array(
        [
            [0.0, 0.25, -0.5, 1.0],
            [0.5, -0.75, 1.25, -0.25],
        ],
        dtype=np.float32,
    )
    chunk2 = np.array(
        [
            [-0.25, 1.5, 0.125, -0.75],
            [0.75, -0.5, 0.875, 0.375],
        ],
        dtype=np.float32,
    )
    weights = np.array(
        [
            [1.0, 1.0, 1.0, 1.0],
            [0.25, -0.5, 1.5, 0.75],
            [-0.75, 1.25, -0.25, 0.5],
            [0.5, 0.25, -1.0, 1.5],
        ],
        dtype=np.float32,
    )

    def define(g, builder, config):
        profile = builder.create_optimization_profile()
        x_in = g.network.add_input("x", trt.float32, (-1, channels))
        s_in = g.network.add_input("state", trt.float32, (channels, kernel))
        profile.set_shape("x", (1, channels), (2, channels), (8, channels))
        config.add_optimization_profile(profile)
        out, next_state = add_short_conv_rows(
            g,
            inputs=g.cast(x_in, trt.bfloat16),
            conv_state=s_in,
            weight=g.constant(weights, trt.float32),
            channels=channels,
            kernel=kernel,
        )
        g.output(out, "out")
        g.output(next_state, "next_state")

    res1 = _run_trt(define, {"x": chunk1, "state": conv_state}, precision="bf16")
    res2 = _run_trt(define, {"x": chunk2, "state": res1["next_state"]}, precision="bf16")

    stream = np.concatenate((conv_state[:, 1:], chunk1.T, chunk2.T), axis=1).astype(np.float64)
    expected_rows = np.stack(
        [np.sum(stream[:, t : t + kernel] * weights, axis=1) for t in range(4)],
        axis=0,
    ).astype(np.float32)
    expected_state1 = np.concatenate((conv_state[:, 2:], chunk1.T), axis=1)
    expected_state2 = np.concatenate((expected_state1[:, 2:], chunk2.T), axis=1)

    np.testing.assert_allclose(res1["out"], expected_rows[:2], rtol=1e-2, atol=1e-6)
    np.testing.assert_allclose(res1["next_state"], expected_state1, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(res2["out"], expected_rows[2:], rtol=1e-2, atol=1e-6)
    np.testing.assert_allclose(res2["next_state"], expected_state2, rtol=1e-6, atol=1e-6)


def test_biased_bf16_linear_preserves_residual() -> None:
    import tensorrt as trt

    x = np.array([[1.0, 1.0 / 256.0]], dtype=np.float32)
    w = np.array([[1.0, 1.0]], dtype=np.float32)
    b = np.array([-1.0], dtype=np.float32)

    def define(g, builder, config):
        x_in = g.network.add_input("x", trt.float32, x.shape)
        out = g.linear(g.cast(x_in, trt.bfloat16), w, bias=b, dtype=trt.bfloat16)
        g.output(out, "out")

    actual = _run_trt(define, {"x": x}, precision="bf16")["out"]
    np.testing.assert_allclose(
        actual, np.array([[1.0 / 256.0]], dtype=np.float32), rtol=1e-2, atol=1e-6
    )


def test_conditional_skip_switch_bypasses_residual_branch() -> None:
    import tensorrt as trt

    from families.moss_image.checkpoint import DIT_DEFAULT_SKIP_LAYER
    from families.moss_image.transformer import apply_optional_skip_layer

    assert DIT_DEFAULT_SKIP_LAYER == 22
    rng = np.random.default_rng(19)
    x = rng.standard_normal((1, 8, 16), dtype=np.float32)
    delta_21 = np.full((1, 8, 16), 2.0, dtype=np.float32)
    delta_22 = np.full((1, 8, 16), 3.0, dtype=np.float32)

    def define(g, builder, config):
        x_in = g.network.add_input("x", trt.float32, x.shape)
        skip = g.network.add_input("skip", trt.int32, (1,))
        zero = g.constant(np.array([0], dtype=np.int32), trt.int32)
        cond_flag = g.reshape(
            g.network.add_elementwise(skip, zero, trt.ElementWiseOperation.GREATER).get_output(0),
            (),
        )
        h = apply_optional_skip_layer(
            g,
            DIT_DEFAULT_SKIP_LAYER - 1,
            x_in,
            cond_flag,
            (),
            lambda cur: g.add(cur, g.constant(delta_21, trt.float32)),
        )
        out = apply_optional_skip_layer(
            g,
            DIT_DEFAULT_SKIP_LAYER,
            h,
            cond_flag,
            (),
            lambda cur: g.add(cur, g.constant(delta_22, trt.float32)),
        )
        g.output(out, "out")

    kept = _run_trt(define, {"x": x, "skip": np.array([1], dtype=np.int32)}, precision="fp32")[
        "out"
    ]
    ran = _run_trt(define, {"x": x, "skip": np.array([0], dtype=np.int32)}, precision="fp32")["out"]
    np.testing.assert_allclose(kept, x + delta_21, atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(ran, x + delta_21 + delta_22, atol=1e-6, rtol=1e-6)


def _attention_reference(q, k, v, rope):
    half = rope.shape[-1] // 2
    sin = np.concatenate((rope[..., :half], rope[..., :half]), -1)[:, :, None]
    cos = np.concatenate((rope[..., half:], rope[..., half:]), -1)[:, :, None]

    def rotate(x):
        a, b = np.split(x, 2, axis=-1)
        return x * cos + np.concatenate((-b, a), -1) * sin

    q, k = rotate(q).transpose(0, 2, 1, 3), rotate(k).transpose(0, 2, 1, 3)
    scores = q @ k.transpose(0, 1, 3, 2) / np.sqrt(q.shape[-1])
    scores = np.exp(scores - scores.max(-1, keepdims=True))
    context = (scores / scores.sum(-1, keepdims=True)) @ v.transpose(0, 2, 1, 3)
    return context.transpose(0, 2, 1, 3).reshape(1, q.shape[2], -1)


@pytest.mark.parametrize("fused", [True, False])
def test_dit_self_attention_matches_reference(fused: bool) -> None:
    """The fused BF16 attention and the FP32 graph kept for block 22 both match FP32 math."""
    import tensorrt as trt

    from families.moss_image.checkpoint import DIT_HEAD_DIM, DIT_NUM_HEADS
    from families.moss_image.transformer import _self_attention

    rng = np.random.default_rng(23)
    length = 40
    shape = (1, length, DIT_NUM_HEADS, DIT_HEAD_DIM)
    q, k, v = (rng.standard_normal(shape, dtype=np.float32) for _ in range(3))
    angles = rng.uniform(0, 2 * np.pi, (1, length, DIT_HEAD_DIM // 2)).astype(np.float32)
    rope = np.concatenate((np.sin(angles), np.cos(angles)), -1)

    def define(g, builder, config):
        inputs = [g.network.add_input(name, trt.float32, shape) for name in ("q", "k", "v")]
        rope_in = g.network.add_input("rope", trt.float32, rope.shape)
        q_in, k_in, v_in = (g.cast(item, trt.bfloat16) for item in inputs)
        out = _self_attention(g, q_in, k_in, v_in, g.cast(rope_in, trt.bfloat16), fused)
        g.output(out, "out")

    actual = _run_trt(define, {"q": q, "k": k, "v": v, "rope": rope}, precision="bf16")["out"]
    expected = _attention_reference(q, k, v, rope)
    error = np.linalg.norm(actual - expected) / np.linalg.norm(expected)
    assert error < 2e-2, error

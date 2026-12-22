# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit and GPU parity tests for Qwen3.5-MoE TVM-FFI BYOK dynamic Gated DeltaNet."""

from __future__ import annotations

import json

import numpy as np
import pytest

from families.qwen3_5_moe import native_kernels
from families.qwen3_5_moe.config import ModelConfig


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x64 = x.astype(np.float64)
    return np.where(x64 >= 0.0, 1.0 / (1.0 + np.exp(-x64)), np.exp(x64) / (1.0 + np.exp(x64)))


def _silu(x: np.ndarray) -> np.ndarray:
    x64 = x.astype(np.float64)
    return x64 * _sigmoid(x64)


def _softplus(x: np.ndarray) -> np.ndarray:
    x64 = x.astype(np.float64)
    return np.where(x64 > 20.0, x64, np.log1p(np.exp(x64)))


def _reference_gdn_forward(
    qkv: np.ndarray,
    z: np.ndarray,
    a_raw: np.ndarray,
    b_raw: np.ndarray,
    conv_state_in: np.ndarray,
    conv_w: np.ndarray,
    conv_bias: np.ndarray,
    A: np.ndarray,
    dt_bias: np.ndarray,
    norm_w: np.ndarray,
    ssm_state_in: np.ndarray,
    *,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact sequential FP64 reference matching Qwen3.5-MoE Gated DeltaNet."""
    seq_len = qkv.shape[0]
    qk_dim = num_kv_heads * head_dim
    d_inner = num_heads * head_dim
    heads_per_group = num_heads // num_kv_heads

    conv_state = conv_state_in.astype(np.float64).copy()
    ssm_state = ssm_state_in.astype(np.float64).copy()
    cw = conv_w.astype(np.float64)
    cb = conv_bias.astype(np.float64)
    a64 = A.astype(np.float64)
    dt64 = dt_bias.astype(np.float64)
    nw = norm_w.astype(np.float64).reshape(num_heads, head_dim)
    out = np.zeros((seq_len, d_inner), dtype=np.float64)

    for t in range(seq_len):
        conv_state = np.concatenate([conv_state[:, 1:], qkv[t : t + 1].astype(np.float64).T], axis=1)
        conv_out = ((conv_state * cw).sum(axis=1) + cb).astype(qkv.dtype).astype(np.float64)
        qkv_act = _silu(conv_out).astype(qkv.dtype).astype(np.float64)

        q = qkv_act[:qk_dim].reshape(num_kv_heads, head_dim)
        k = qkv_act[qk_dim : 2 * qk_dim].reshape(num_kv_heads, head_dim)
        v = qkv_act[2 * qk_dim :].reshape(num_heads, head_dim)

        q = (q / np.sqrt(np.sum(q * q, axis=-1, keepdims=True) + eps)).astype(qkv.dtype).astype(np.float64)
        k = (k / np.sqrt(np.sum(k * k, axis=-1, keepdims=True) + eps)).astype(qkv.dtype).astype(np.float64)
        q = np.repeat(q, heads_per_group, axis=0) * (head_dim ** -0.5)
        k = np.repeat(k, heads_per_group, axis=0)

        g = a64 * _softplus(a_raw[t].astype(np.float64) + dt64)
        decay = np.exp(g)[:, None, None]
        beta = _sigmoid(b_raw[t].astype(np.float64)).astype(qkv.dtype).astype(np.float64)[:, None]

        decayed = ssm_state * decay
        kv_mem = np.einsum("hkv,hk->hv", decayed, k)
        delta = (v - kv_mem) * beta
        ssm_state = decayed + np.einsum("hk,hv->hkv", k, delta)
        raw = np.einsum("hkv,hk->hv", ssm_state, q).astype(qkv.dtype).astype(np.float64)

        rms = np.sqrt(np.mean(raw * raw, axis=-1, keepdims=True) + eps)
        normed = (raw / rms) * nw
        z_t = z[t].astype(np.float64).reshape(num_heads, head_dim)
        out[t] = (normed * _silu(z_t)).reshape(d_inner)

    return out.astype(qkv.dtype), conv_state.astype(qkv.dtype), ssm_state.astype(np.float32)


_TRT_LOGGER = None
_TRT_RUNTIME = None


def _trt_logger():
    global _TRT_LOGGER
    if _TRT_LOGGER is None:
        import tensorrt as trt

        _TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
    return _TRT_LOGGER


def _trt_runtime():
    global _TRT_RUNTIME
    if _TRT_RUNTIME is None:
        import tensorrt as trt

        _TRT_RUNTIME = trt.Runtime(_trt_logger())
    return _TRT_RUNTIME


def _build_byok_gdn_engine(
    *,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    d_conv: int,
    max_tokens: int,
    np_dtype: np.dtype,
):
    trt = pytest.importorskip("tensorrt")
    trt_dtype = trt.float16 if np_dtype == np.float16 else trt.float32
    conv_dim = (2 * num_kv_heads + num_heads) * head_dim
    d_inner = num_heads * head_dim

    builder = trt.Builder(_trt_logger())
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    config = builder.create_builder_config()
    profile = builder.create_optimization_profile()

    qkv = network.add_input("qkv", trt_dtype, (-1, conv_dim))
    z = network.add_input("z", trt_dtype, (-1, d_inner))
    a_raw = network.add_input("a_raw", trt_dtype, (-1, num_heads))
    b_raw = network.add_input("b_raw", trt_dtype, (-1, num_heads))
    conv_state = network.add_input("conv_state", trt_dtype, (conv_dim, d_conv))
    conv_w = network.add_input("conv_w", trt_dtype, (conv_dim, d_conv))
    conv_bias = network.add_input("conv_bias", trt_dtype, (conv_dim,))
    a_in = network.add_input("A", trt.float32, (num_heads,))
    dt_bias = network.add_input("dt_bias", trt.float32, (num_heads,))
    norm_w = network.add_input("norm_w", trt.float32, (d_inner,))
    ssm_state = network.add_input("ssm_state", trt.float32, (num_heads, head_dim, head_dim))

    opt_t = min(32, max_tokens)
    profile.set_shape("qkv", (1, conv_dim), (opt_t, conv_dim), (max_tokens, conv_dim))
    profile.set_shape("z", (1, d_inner), (opt_t, d_inner), (max_tokens, d_inner))
    profile.set_shape("a_raw", (1, num_heads), (opt_t, num_heads), (max_tokens, num_heads))
    profile.set_shape("b_raw", (1, num_heads), (opt_t, num_heads), (max_tokens, num_heads))
    config.add_optimization_profile(profile)

    out, present_conv, present_ssm = native_kernels.add_gdn_forward(
        network,
        qkv=qkv,
        z=z,
        a_raw=a_raw,
        b_raw=b_raw,
        conv_state_in=conv_state,
        conv_w=conv_w,
        conv_bias=conv_bias,
        A=a_in,
        dt_bias=dt_bias,
        norm_w=norm_w,
        ssm_state_in=ssm_state,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        max_tokens=max_tokens,
        gate_type="silu",
        eps=1e-6,
    )
    out.name = "out"
    present_conv.name = "present_conv"
    present_ssm.name = "present_ssm"
    network.mark_output(out)
    network.mark_output(present_conv)
    network.mark_output(present_ssm)

    plan = builder.build_serialized_network(network, config)
    assert plan is not None
    return _trt_runtime().deserialize_cuda_engine(plan)


def _run_engine(engine, inputs: dict[str, np.ndarray], outputs: list[str]) -> dict[str, np.ndarray]:
    import tensorrt as trt
    import torch

    ctx = engine.create_execution_context()
    bound = {}
    for name, arr in inputs.items():
        tensor = torch.from_numpy(np.ascontiguousarray(arr)).cuda()
        bound[name] = tensor
        ctx.set_input_shape(name, tuple(arr.shape))
        ctx.set_tensor_address(name, tensor.data_ptr())
    out_tensors = {}
    dtype_map = {
        trt.float16: torch.float16,
        trt.bfloat16: torch.bfloat16,
        trt.float32: torch.float32,
        trt.int32: torch.int32,
    }
    for name in outputs:
        shape = tuple(ctx.get_tensor_shape(name))
        t_dtype = dtype_map[engine.get_tensor_dtype(name)]
        tensor = torch.empty(shape, dtype=t_dtype, device="cuda")
        out_tensors[name] = tensor
        ctx.set_tensor_address(name, tensor.data_ptr())
    assert ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    return {name: t.cpu().numpy() for name, t in out_tensors.items()}


def test_prefill_limits_follow_byok_availability():
    pytest.importorskip("tensorrt")
    from families.qwen3_5_moe import deltanet_rows, native_model

    assert native_model._prefill_limits(True) == (
        native_model.PREFILL_MAX_TOKENS,
        native_model.PREFILL_OPT_TOKENS,
    )
    assert native_model.PREFILL_MAX_TOKENS >= 256
    assert native_model._prefill_limits(False) == (deltanet_rows.SOLVE_ROWS, 32)


def test_fallback_rejects_prefill_rows_above_solve_rows():
    pytest.importorskip("tensorrt")
    from families.qwen3_5_moe import deltanet_rows, native_model

    model = native_model._Qwen35MoeModel()
    cfg = ModelConfig.from_json(
        json.dumps(
            {
                "model_type": "qwen3_5_moe",
                "hidden_size": 64,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 16,
                "moe_intermediate_size": 64,
                "vocab_size": 64,
                "max_position_embeddings": 256,
            }
        )
    )
    with pytest.raises(ValueError, match="must be in 1..64"):
        model.build_engine(cfg, {}, 256, prefill_rows=deltanet_rows.SOLVE_ROWS + 1, use_byok_gdn=False)


@pytest.mark.gpu
@pytest.mark.trt
@pytest.mark.parametrize("np_dtype", [np.float32, np.float16])
@pytest.mark.parametrize("seq_len", [1, 5, 32, 33, 65, 130])
def test_byok_gdn_matches_reference_across_dynamic_lengths(np_dtype, seq_len):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or not native_kernels.gdn_kernels_available():
        pytest.skip("requires CUDA and built Qwen3.5-MoE BYOK GDN kernels")

    rng = np.random.default_rng(100 + seq_len)
    num_heads, num_kv_heads, head_dim, d_conv = 4, 2, 128, 4
    conv_dim = (2 * num_kv_heads + num_heads) * head_dim
    d_inner = num_heads * head_dim
    engine = _build_byok_gdn_engine(
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        d_conv=d_conv,
        max_tokens=160,
        np_dtype=np_dtype,
    )

    inputs = {
        "qkv": (rng.standard_normal((seq_len, conv_dim)) * 0.3).astype(np_dtype),
        "z": (rng.standard_normal((seq_len, d_inner)) * 0.3).astype(np_dtype),
        "a_raw": (rng.standard_normal((seq_len, num_heads)) * 0.5).astype(np_dtype),
        "b_raw": (rng.standard_normal((seq_len, num_heads)) * 0.5).astype(np_dtype),
        "conv_state": (rng.standard_normal((conv_dim, d_conv)) * 0.2).astype(np_dtype),
        "conv_w": (rng.standard_normal((conv_dim, d_conv)) * 0.2).astype(np_dtype),
        "conv_bias": (rng.standard_normal((conv_dim,)) * 0.05).astype(np_dtype),
        "A": (-np.exp(rng.uniform(-2.0, -0.5, size=(num_heads,)))).astype(np.float32),
        "dt_bias": rng.uniform(-1.0, 1.0, size=(num_heads,)).astype(np.float32),
        "norm_w": rng.uniform(0.5, 1.5, size=(d_inner,)).astype(np.float32),
        "ssm_state": (rng.standard_normal((num_heads, head_dim, head_dim)) * 0.1).astype(np.float32),
    }

    got = _run_engine(engine, inputs, ["out", "present_conv", "present_ssm"])
    want_out, want_conv, want_ssm = _reference_gdn_forward(
        inputs["qkv"],
        inputs["z"],
        inputs["a_raw"],
        inputs["b_raw"],
        inputs["conv_state"],
        inputs["conv_w"],
        inputs["conv_bias"],
        inputs["A"],
        inputs["dt_bias"],
        inputs["norm_w"],
        inputs["ssm_state"],
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
    )

    atol_out = 5e-3 if np_dtype == np.float16 else 2e-4
    atol_ssm = 5e-3 if np_dtype == np.float16 else 2e-4
    np.testing.assert_allclose(got["out"], want_out, rtol=1e-2, atol=atol_out)
    np.testing.assert_allclose(got["present_conv"], want_conv, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(got["present_ssm"], want_ssm, rtol=1e-2, atol=atol_ssm)


@pytest.mark.gpu
@pytest.mark.trt
def test_byok_gdn_cross_chunk_continuity_and_extreme_values():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or not native_kernels.gdn_kernels_available():
        pytest.skip("requires CUDA and built Qwen3.5-MoE BYOK GDN kernels")

    rng = np.random.default_rng(77)
    num_heads, num_kv_heads, head_dim, d_conv = 4, 2, 128, 4
    conv_dim = (2 * num_kv_heads + num_heads) * head_dim
    d_inner = num_heads * head_dim
    engine = _build_byok_gdn_engine(
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        d_conv=d_conv,
        max_tokens=128,
        np_dtype=np.float32,
    )

    total = 80
    split = 47
    base = {
        "conv_w": (rng.standard_normal((conv_dim, d_conv)) * 0.2).astype(np.float32),
        "conv_bias": (rng.standard_normal((conv_dim,)) * 0.05).astype(np.float32),
        "A": (-np.exp(rng.uniform(-2.0, -0.5, size=(num_heads,)))).astype(np.float32),
        "dt_bias": rng.uniform(-1.0, 1.0, size=(num_heads,)).astype(np.float32),
        "norm_w": rng.uniform(0.5, 1.5, size=(d_inner,)).astype(np.float32),
    }
    seq = {
        "qkv": (rng.standard_normal((total, conv_dim)) * 0.3).astype(np.float32),
        "z": (rng.standard_normal((total, d_inner)) * 0.3).astype(np.float32),
        "a_raw": (rng.standard_normal((total, num_heads)) * 0.5).astype(np.float32),
        "b_raw": (rng.standard_normal((total, num_heads)) * 0.5).astype(np.float32),
    }
    init_conv = (rng.standard_normal((conv_dim, d_conv)) * 0.2).astype(np.float32)
    init_ssm = (rng.standard_normal((num_heads, head_dim, head_dim)) * 0.1).astype(np.float32)

    whole = _run_engine(
        engine, {**base, **seq, "conv_state": init_conv, "ssm_state": init_ssm},
        ["out", "present_conv", "present_ssm"],
    )
    part1 = _run_engine(
        engine,
        {**base, **{k: v[:split] for k, v in seq.items()}, "conv_state": init_conv, "ssm_state": init_ssm},
        ["out", "present_conv", "present_ssm"],
    )
    part2 = _run_engine(
        engine,
        {
            **base,
            **{k: v[split:] for k, v in seq.items()},
            "conv_state": part1["present_conv"],
            "ssm_state": part1["present_ssm"],
        },
        ["out", "present_conv", "present_ssm"],
    )

    np.testing.assert_allclose(np.concatenate([part1["out"], part2["out"]], axis=0), whole["out"], atol=1e-4)
    np.testing.assert_allclose(part2["present_conv"], whole["present_conv"], atol=0.0)
    np.testing.assert_allclose(part2["present_ssm"], whole["present_ssm"], atol=1e-4)

    # Extreme decay/beta/activation values must stay finite.
    extreme = _run_engine(
        engine,
        {
            **base,
            "qkv": np.full((35, conv_dim), 10.0, dtype=np.float32),
            "z": np.full((35, d_inner), -40.0, dtype=np.float32),
            "a_raw": np.full((35, num_heads), 60.0, dtype=np.float32),
            "b_raw": np.full((35, num_heads), -60.0, dtype=np.float32),
            "conv_state": np.zeros((conv_dim, d_conv), dtype=np.float32),
            "ssm_state": np.zeros((num_heads, head_dim, head_dim), dtype=np.float32),
        },
        ["out", "present_conv", "present_ssm"],
    )
    for arr in extreme.values():
        assert np.all(np.isfinite(arr))


@pytest.mark.gpu
@pytest.mark.trt
@pytest.mark.parametrize("seq_len", [1, 35])
def test_byok_gdn_low_norm_and_fp16_conv_silu_rounding(seq_len):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or not native_kernels.gdn_kernels_available():
        pytest.skip("requires CUDA and built Qwen3.5-MoE BYOK GDN kernels")

    num_heads, num_kv_heads, head_dim, d_conv = 4, 2, 128, 4
    conv_dim = (2 * num_kv_heads + num_heads) * head_dim
    d_inner = num_heads * head_dim
    engine = _build_byok_gdn_engine(
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        d_conv=d_conv,
        max_tokens=64,
        np_dtype=np.float16,
    )

    conv_w = np.zeros((conv_dim, d_conv), dtype=np.float16)
    conv_w[:, -1] = np.float16(1.0)
    conv_bias = np.zeros((conv_dim,), dtype=np.float16)
    qkv = np.zeros((seq_len, conv_dim), dtype=np.float16)
    qk_dim = num_kv_heads * head_dim
    # Strongly negative conv outputs round to zero in FP16 after SiLU.
    qkv[:, :qk_dim] = np.float16(-21.0)
    # Low-norm K exercises sqrt(sum_sq + eps) vs max(sqrt(sum_sq), eps).
    qkv[:, qk_dim : 2 * qk_dim] = np.float16(2e-4)
    qkv[:, 2 * qk_dim :] = np.float16(0.5)

    inputs = {
        "qkv": qkv,
        "z": np.full((seq_len, d_inner), 0.5, dtype=np.float16),
        "a_raw": np.zeros((seq_len, num_heads), dtype=np.float16),
        "b_raw": np.full((seq_len, num_heads), 9.0, dtype=np.float16),
        "conv_state": np.zeros((conv_dim, d_conv), dtype=np.float16),
        "conv_w": conv_w,
        "conv_bias": conv_bias,
        "A": np.full((num_heads,), -0.5, dtype=np.float32),
        "dt_bias": np.zeros((num_heads,), dtype=np.float32),
        "norm_w": np.ones((d_inner,), dtype=np.float32),
        "ssm_state": np.full((num_heads, head_dim, head_dim), 0.1, dtype=np.float32),
    }

    got = _run_engine(engine, inputs, ["out", "present_conv", "present_ssm"])
    want_out, want_conv, want_ssm = _reference_gdn_forward(
        inputs["qkv"],
        inputs["z"],
        inputs["a_raw"],
        inputs["b_raw"],
        inputs["conv_state"],
        inputs["conv_w"],
        inputs["conv_bias"],
        inputs["A"],
        inputs["dt_bias"],
        inputs["norm_w"],
        inputs["ssm_state"],
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        eps=1e-6,
    )
    np.testing.assert_allclose(got["present_conv"], want_conv, atol=0.0)
    np.testing.assert_allclose(got["present_ssm"], want_ssm, rtol=1e-3, atol=2e-3)
    np.testing.assert_allclose(got["out"], want_out, rtol=1e-3, atol=2e-3)

    # Pre-SiLU FP16 conv rounding: acc = -2^-12 * 1126*2^-22 = -6.554e-8 rounds to -2^-24 in
    # FP16, whose SiLU (-2.98023215e-8) rounds to exact 0.0 in FP16; omitting pre-SiLU rounding
    # yields silu(-6.554e-8) = -3.277e-8 -> -2^-24 != 0, producing nonzero Q and output.
    pre_w = np.zeros((conv_dim, d_conv), dtype=np.float16)
    pre_w[:, -1] = np.float16(1126.0 * (2.0**-22))
    pre_qkv = np.zeros((seq_len, conv_dim), dtype=np.float16)
    pre_qkv[:, :qk_dim] = np.float16(-(2.0**-12))
    pre_inputs = {
        **inputs,
        "qkv": pre_qkv,
        "conv_w": pre_w,
        "ssm_state": np.full((num_heads, head_dim, head_dim), 1.0, dtype=np.float32),
    }
    pre_got = _run_engine(engine, pre_inputs, ["out", "present_conv", "present_ssm"])
    assert float(np.abs(pre_got["out"]).max()) == 0.0

    # Mixed-magnitude decay within a 32-token chunk must not suffer FP32 prefix subtraction
    # cancellation (large initial decay followed by small subsequent decays).
    if seq_len == 35:
        qkv_dec = np.zeros((32, conv_dim), dtype=np.float16)
        qkv_dec[0, qk_dim:] = np.float16(1.0)
        a_dec = np.full((32, num_heads), -12.0, dtype=np.float16)
        a_dec[0, :] = np.float16(128.0)
        dec_inputs = {
            **inputs,
            "qkv": qkv_dec,
            "z": np.ones((32, d_inner), dtype=np.float16),
            "a_raw": a_dec,
            "b_raw": np.zeros((32, num_heads), dtype=np.float16),
            "A": np.full((num_heads,), -128.0, dtype=np.float32),
            "ssm_state": np.zeros((num_heads, head_dim, head_dim), dtype=np.float32),
        }
        dec_got = _run_engine(engine, dec_inputs, ["out", "present_conv", "present_ssm"])
        _, _, want_dec_ssm = _reference_gdn_forward(
            dec_inputs["qkv"],
            dec_inputs["z"],
            dec_inputs["a_raw"],
            dec_inputs["b_raw"],
            dec_inputs["conv_state"],
            dec_inputs["conv_w"],
            dec_inputs["conv_bias"],
            dec_inputs["A"],
            dec_inputs["dt_bias"],
            dec_inputs["norm_w"],
            dec_inputs["ssm_state"],
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            eps=1e-6,
        )
        np.testing.assert_allclose(dec_got["present_ssm"], want_dec_ssm, rtol=1e-3, atol=1e-4)


def _tiny_gptq(rng, k: int, n: int):
    from families.qwen3_5_moe.quantization import gptq_projection

    qweight = rng.integers(0, 2**32, size=(k // 8, n), dtype=np.uint64).astype(np.uint32).view(np.int32)
    qzeros = np.full((k // 128, n // 8), 0x88888888, np.uint32).view(np.int32)
    scales = (rng.uniform(0.5, 1.5, (k // 128, n)) / 64).astype(np.float16)
    return gptq_projection(qweight, qzeros, scales, (np.arange(k) // 128).astype(np.int32))


def _tiny_moe_weights(rng, hidden: int, width: int, experts: int, top_k: int):
    from families.qwen3_5_moe.moe import ExpertWeights, MoEWeights

    routed = tuple(
        ExpertWeights(_tiny_gptq(rng, hidden, width), _tiny_gptq(rng, hidden, width), _tiny_gptq(rng, width, hidden))
        for _ in range(experts)
    )
    shared = ExpertWeights(
        (rng.standard_normal((hidden, width)) * 0.05).astype(np.float16),
        (rng.standard_normal((hidden, width)) * 0.05).astype(np.float16),
        (rng.standard_normal((width, hidden)) * 0.05).astype(np.float16),
    )
    return MoEWeights(
        router=(rng.standard_normal((hidden, experts)) * 0.5).astype(np.float32),
        experts=routed,
        shared=shared,
        shared_gate=(rng.standard_normal((hidden, 1)) * 0.05).astype(np.float16),
        top_k=top_k,
    )


def _make_tiny_hybrid_model(rng):
    hidden, vocab, max_cache = 256, 128, 160
    num_heads, num_kv_heads, head_dim = 4, 2, 64
    dn_heads, dn_kv_heads, dn_head_dim, d_conv = 4, 2, 128, 4
    d_inner = dn_heads * dn_head_dim
    conv_dim = (2 * dn_kv_heads + dn_heads) * dn_head_dim
    attn_size = num_heads * head_dim
    kv_size = num_kv_heads * head_dim

    cfg = ModelConfig.from_json(
        json.dumps(
            {
                "model_type": "qwen3_5_moe",
                "hidden_size": hidden,
                "num_hidden_layers": 2,
                "num_attention_heads": num_heads,
                "num_key_value_heads": num_kv_heads,
                "head_dim": head_dim,
                "moe_intermediate_size": 128,
                "vocab_size": vocab,
                "max_position_embeddings": max_cache,
                "rms_norm_eps": 1e-6,
                "rope_theta": 10000.0,
            }
        )
    )
    cfg.raw["_resolved_build_precision"] = "fp16"
    cfg.raw["_fp32_layers"] = []
    w = {
        "_layer_types": ["deltanet", "attention"],
        "_d_inner": d_inner,
        "_d_conv": d_conv,
        "_conv_dim": conv_dim,
        "_deltanet_num_heads": dn_heads,
        "_deltanet_num_kv_heads": dn_kv_heads,
        "_deltanet_head_dim": dn_head_dim,
        "_num_mamba_layers": 1,
        "_num_attention_layers": 1,
        "_attn_size": attn_size,
        "_mlp_size": 128,
        "_partial_rotary_factor": 0.25,
        "_rope_theta": 10000.0,
        "embedding": (rng.standard_normal((vocab, hidden)) * 0.5).astype(np.float16),
        "final_norm": np.ones(hidden, dtype=np.float32),
        "w_lm_head": (rng.standard_normal((hidden, vocab)) * 0.05).astype(np.float16),
        # Layer 0: DeltaNet
        "layer.0.input_norm": np.ones(hidden, dtype=np.float32),
        "layer.0.post_attn_norm": np.ones(hidden, dtype=np.float32),
        "layer.0.deltanet_in_proj_qkv": (rng.standard_normal((hidden, conv_dim)) * 0.05).astype(np.float16),
        "layer.0.deltanet_z_proj": (rng.standard_normal((hidden, d_inner)) * 0.05).astype(np.float16),
        "layer.0.deltanet_a_proj": (rng.standard_normal((hidden, dn_heads)) * 0.05).astype(np.float16),
        "layer.0.deltanet_b_proj": (rng.standard_normal((hidden, dn_heads)) * 0.05).astype(np.float16),
        "layer.0.A": (-np.exp(rng.uniform(-2.0, -0.5, size=(dn_heads,)))).astype(np.float32),
        "layer.0.dt_bias": rng.uniform(-0.5, 0.5, size=(dn_heads,)).astype(np.float32),
        "layer.0.conv1d_weight": (rng.standard_normal((conv_dim, d_conv)) * 0.1).astype(np.float32),
        "layer.0.conv1d_bias": np.zeros(conv_dim, dtype=np.float32),
        "layer.0.deltanet_norm": np.ones(d_inner, dtype=np.float32),
        "layer.0.deltanet_out_proj": (rng.standard_normal((d_inner, hidden)) * 0.05).astype(np.float16),
        "layer.0.moe": _tiny_moe_weights(rng, hidden, 128, 4, 2),
        # Layer 1: Full attention
        "layer.1.input_norm": np.ones(hidden, dtype=np.float32),
        "layer.1.post_attn_norm": np.ones(hidden, dtype=np.float32),
        "layer.1.w_q": (rng.standard_normal((hidden, attn_size)) * 0.05).astype(np.float16),
        "layer.1.w_k": (rng.standard_normal((hidden, kv_size)) * 0.05).astype(np.float16),
        "layer.1.w_v": (rng.standard_normal((hidden, kv_size)) * 0.05).astype(np.float16),
        "layer.1.w_o": (rng.standard_normal((attn_size, hidden)) * 0.05).astype(np.float16),
        "layer.1.q_norm": np.ones(head_dim, dtype=np.float32),
        "layer.1.k_norm": np.ones(head_dim, dtype=np.float32),
        "layer.1.moe": _tiny_moe_weights(rng, hidden, 128, 4, 2),
        "layer.1.w_gate_attn": (rng.standard_normal((hidden, attn_size)) * 0.05).astype(np.float16),
    }
    return cfg, w, max_cache


@pytest.mark.gpu
@pytest.mark.trt
def test_tiny_split_engine_exceeds_64_rows_and_matches_token_by_token():
    torch = pytest.importorskip("torch")
    pytest.importorskip("tensorrt")
    if not torch.cuda.is_available() or not native_kernels.gdn_kernels_available():
        pytest.skip("requires CUDA and built Qwen3.5-MoE BYOK GDN kernels")

    rng = np.random.default_rng(2026)
    from families.qwen3_5_moe import native_model

    cfg, w, max_cache = _make_tiny_hybrid_model(rng)
    model = native_model._Qwen35MoeModel()
    runtime = _trt_runtime()

    decode_plan = model.build_engine(cfg, w, max_cache, precision="fp16", use_byok_gdn=True)
    prefill_plan = model.build_engine(
        cfg, w, max_cache, precision="fp16", prefill_rows=128, use_byok_gdn=True
    )
    fallback_prefill_plan = model.build_engine(
        cfg, w, max_cache, precision="fp16", prefill_rows=64, use_byok_gdn=False
    )
    decode_engine = runtime.deserialize_cuda_engine(decode_plan)
    prefill_engine = runtime.deserialize_cuda_engine(prefill_plan)
    fallback_prefill_engine = runtime.deserialize_cuda_engine(fallback_prefill_plan)

    prompt_len = 80  # Exceeds the old SOLVE_ROWS=64 limit.
    tokens = rng.integers(0, cfg.vocab_size, size=(prompt_len,), dtype=np.int32)
    conv_shape = (w["_conv_dim"], w["_d_conv"])
    ssm_shape = (w["_deltanet_num_heads"], w["_deltanet_head_dim"], w["_deltanet_head_dim"])
    kv_shape = (max_cache, cfg.num_key_value_heads * cfg.head_dim)

    # First verify BYOK prefill matches the fallback TRT prefill engine tightly at T=64.
    mask_64 = np.full((64, max_cache + 64), -1.0e4, dtype=np.float32)
    for i in range(64):
        mask_64[i, max_cache : max_cache + i + 1] = 0.0
    inp_64 = {
        "token_id": tokens[:64],
        "position_id": np.arange(64, dtype=np.int32),
        "attention_mask": mask_64,
        "conv_state_0": np.zeros(conv_shape, dtype=np.float32),
        "ssm_state_0": np.zeros(ssm_shape, dtype=np.float32),
        "cache_k_0": np.zeros(kv_shape, dtype=np.float16),
        "cache_v_0": np.zeros(kv_shape, dtype=np.float16),
    }
    outs = ["logits", "present_conv_0", "present_ssm_0", "present_k_0", "present_v_0"]
    byok_64 = _run_engine(prefill_engine, inp_64, outs)
    orig_64 = _run_engine(fallback_prefill_engine, inp_64, outs)
    # FP16 tactic differences between dynamic-profile and fallback engines can drift ~3e-3.
    np.testing.assert_allclose(byok_64["present_conv_0"], orig_64["present_conv_0"], atol=5e-3)
    np.testing.assert_allclose(byok_64["present_ssm_0"], orig_64["present_ssm_0"], atol=2e-3)
    np.testing.assert_allclose(byok_64["logits"], orig_64["logits"], atol=2e-2)

    # Single 80-row dynamic prefill launch.
    mask = np.full((prompt_len, max_cache + prompt_len), -1.0e4, dtype=np.float32)
    for i in range(prompt_len):
        mask[i, max_cache : max_cache + i + 1] = 0.0
    prefill_out = _run_engine(
        prefill_engine,
        {
            "token_id": tokens,
            "position_id": np.arange(prompt_len, dtype=np.int32),
            "attention_mask": mask,
            "conv_state_0": np.zeros(conv_shape, dtype=np.float32),
            "ssm_state_0": np.zeros(ssm_shape, dtype=np.float32),
            "cache_k_0": np.zeros(kv_shape, dtype=np.float16),
            "cache_v_0": np.zeros(kv_shape, dtype=np.float16),
        },
        ["logits", "present_conv_0", "present_ssm_0", "present_k_0", "present_v_0"],
    )

    # Reference: 80 sequential T=1 decode steps.
    conv_s = np.zeros(conv_shape, dtype=np.float32)
    ssm_s = np.zeros(ssm_shape, dtype=np.float32)
    ck = np.zeros(kv_shape, dtype=np.float16)
    cv = np.zeros(kv_shape, dtype=np.float16)
    step_out = None
    for pos in range(prompt_len):
        step_mask = np.full((1, max_cache + 1), -1.0e4, dtype=np.float32)
        step_mask[0, :pos] = 0.0
        step_mask[0, max_cache] = 0.0
        step_out = _run_engine(
            decode_engine,
            {
                "token_id": np.array([tokens[pos]], dtype=np.int32),
                "position_id": np.array([pos], dtype=np.int32),
                "attention_mask": step_mask,
                "conv_state_0": conv_s,
                "ssm_state_0": ssm_s,
                "cache_k_0": ck,
                "cache_v_0": cv,
            },
            ["logits", "present_conv_0", "present_ssm_0", "present_k_0", "present_v_0"],
        )
        conv_s = step_out["present_conv_0"]
        ssm_s = step_out["present_ssm_0"]
        ck[pos] = step_out["present_k_0"][0]
        cv[pos] = step_out["present_v_0"][0]

    assert step_out is not None
    np.testing.assert_allclose(prefill_out["logits"], step_out["logits"], rtol=2e-2, atol=2e-2)
    np.testing.assert_allclose(prefill_out["present_conv_0"], conv_s, rtol=1e-2, atol=1e-2)
    np.testing.assert_allclose(prefill_out["present_ssm_0"], ssm_s, rtol=2e-2, atol=2e-2)
    # Layer-1 input_norm/k_norm amplify tiny FP16 dense-vs-sparse W4A16 MoE rounding on small synthetic vectors.
    np.testing.assert_allclose(prefill_out["present_k_0"], ck[:prompt_len], rtol=5e-2, atol=8e-2)
    np.testing.assert_allclose(prefill_out["present_v_0"], cv[:prompt_len], rtol=5e-2, atol=8e-2)


@pytest.mark.gpu
@pytest.mark.trt
def test_trt_l2_norm_matches_sqrt_sum_sq_plus_eps_on_low_norm() -> None:
    """Fallback TRT add_l2_norm matches BYOK x / sqrt(sum(x^2) + eps) on tiny-norm inputs."""
    torch = pytest.importorskip("torch")
    trt = pytest.importorskip("tensorrt")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from families.qwen3_5_moe import graph_ops

    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    inp = network.add_input("x", trt.float32, (1, 16))
    out = graph_ops.add_l2_norm(network, inp, reduce_axis=1, eps=1e-6, dtype=np.float32)
    out.name = "y"
    network.mark_output(out)
    cfg = builder.create_builder_config()
    cfg.clear_flag(trt.BuilderFlag.TF32)
    plan = builder.build_serialized_network(network, cfg)
    assert plan is not None
    engine = trt.Runtime(logger).deserialize_cuda_engine(plan)
    assert engine is not None

    x = np.zeros((1, 16), dtype=np.float32)
    x[0, 0] = 1e-4
    got = _run_engine(engine, {"x": x}, ["y"])["y"]
    want = x / np.sqrt(np.sum(x * x, axis=-1, keepdims=True) + 1e-6)
    np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5)
    assert abs(float(got[0, 0]) - 0.09950372) < 1e-4


def test_native_kernels_discovers_cli_prefix_and_distinguishes_bridge_vs_init(
    tmp_path, monkeypatch
) -> None:
    from pathlib import Path
    from types import SimpleNamespace

    prefix = tmp_path / "opt_trtmc"
    bin_dir = prefix / "bin"
    lib_dir = prefix / "lib"
    bin_dir.mkdir(parents=True)
    lib_dir.mkdir(parents=True)
    cli = bin_dir / "trtmc"
    cli.write_text("", encoding="utf-8")
    family_lib = lib_dir / "libtrtmc_model_qwen3_5_moe.so"
    bridge_lib = lib_dir / "libtrtmc_byok_tvm_ffi.so"
    family_lib.write_bytes(b"")
    bridge_lib.write_bytes(b"")

    monkeypatch.setattr(native_kernels, "cmake_prefixes", lambda: [])
    monkeypatch.setattr(native_kernels.byok, "__file__", str(tmp_path / "pkg" / "byok.py"))
    monkeypatch.setattr(native_kernels.shutil, "which", lambda _name: str(cli))
    monkeypatch.setattr(native_kernels.sysconfig, "get_path", lambda _name: None)

    got_family, got_bridge = native_kernels._resolve_libraries()
    assert got_family == family_lib
    assert got_bridge == bridge_lib

    # Missing bridge transitive dependency (e.g. libtvm_ffi.so) -> unavailable (fallback).
    native_kernels._libraries.cache_clear()
    monkeypatch.setattr(native_kernels, "_resolve_libraries", lambda: (family_lib, bridge_lib))

    def _cdll_bridge_oserror(path, mode=None):
        if Path(path) == bridge_lib:
            raise OSError("libtvm_ffi.so: cannot open shared object file")
        return SimpleNamespace(
            trtmc_qwen3_5_moe_has_gdn_kernels=lambda: 1,
            trtmc_qwen3_5_moe_initialize_gdn_kernels=lambda: None,
            trtmc_qwen3_5_moe_gdn_workspace_bytes=object(),
            __tvm_ffi_qwen3_5_moe_gdn_forward=object(),
        )

    monkeypatch.setattr(native_kernels.ctypes, "CDLL", _cdll_bridge_oserror)
    assert native_kernels.gdn_kernels_available() is False

    # Actual kernel-registration failure after bridge loads -> still hard RuntimeError.
    native_kernels._libraries.cache_clear()

    def _cdll_init_error(path, mode=None):
        if Path(path) == bridge_lib:
            return SimpleNamespace(
                trtmc_load_byok_kernel=object(),
                TVMFFIEnvGetStream=object(),
                TVMFFIErrorSetRaisedFromCStr=object(),
            )
        return SimpleNamespace(
            trtmc_qwen3_5_moe_has_gdn_kernels=lambda: 1,
            trtmc_qwen3_5_moe_initialize_gdn_kernels=lambda: b"kernel registration failed",
            trtmc_qwen3_5_moe_gdn_workspace_bytes=object(),
            __tvm_ffi_qwen3_5_moe_gdn_forward=object(),
        )

    monkeypatch.setattr(native_kernels.ctypes, "CDLL", _cdll_init_error)
    with pytest.raises(RuntimeError, match="kernel registration failed"):
        native_kernels.gdn_kernels_available()
    native_kernels._libraries.cache_clear()

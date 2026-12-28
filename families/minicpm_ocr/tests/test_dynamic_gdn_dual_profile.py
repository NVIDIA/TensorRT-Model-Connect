# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for MiniCPM-OCR TVM-FFI BYOK dynamic GDN kernel and dual-profile decoder."""

from __future__ import annotations

import numpy as np
import pytest

pytestmark = [pytest.mark.gpu, pytest.mark.trt]


def _reference_gdn_sequential(
    qkv: np.ndarray,
    z: np.ndarray,
    a_raw: np.ndarray,
    b_raw: np.ndarray,
    conv_state_in: np.ndarray,
    conv_w: np.ndarray,
    conv_bias: np.ndarray,
    a_vec: np.ndarray,
    dt_bias: np.ndarray,
    norm_w: np.ndarray,
    ssm_state_in: np.ndarray,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact sequential FP32 Gated DeltaNet reference matching modeling_qwen3_5."""
    seq_len, conv_dim = qkv.shape
    d_conv = conv_state_in.shape[1]
    qk_dim = num_kv_heads * head_dim
    heads_per_group = num_heads // num_kv_heads

    history = np.concatenate([conv_state_in.astype(np.float32), qkv.astype(np.float32).T], axis=1)
    present_conv = history[:, -d_conv:].copy()

    qkv_conv = np.empty((seq_len, conv_dim), dtype=np.float32)
    w_f = conv_w.astype(np.float32)
    b_f = conv_bias.astype(np.float32)
    for t in range(seq_len):
        window = history[:, t + 1 : t + 1 + d_conv]
        qkv_conv[t] = np.sum(window * w_f, axis=1) + b_f
    qkv_act = qkv_conv * (1.0 / (1.0 + np.exp(-np.clip(qkv_conv, -80.0, 80.0))))

    state = ssm_state_in.astype(np.float32).copy()
    out_raw = np.empty((seq_len, num_heads, head_dim), dtype=np.float32)
    scale = head_dim**-0.5

    for t in range(seq_len):
        row = qkv_act[t]
        q_all = row[:qk_dim].reshape(num_kv_heads, head_dim)
        k_all = row[qk_dim : 2 * qk_dim].reshape(num_kv_heads, head_dim)
        v_all = row[2 * qk_dim :].reshape(num_heads, head_dim)

        q_norm = q_all / np.sqrt(np.sum(q_all * q_all, axis=-1, keepdims=True) + 1e-6) * scale
        k_norm = k_all / np.sqrt(np.sum(k_all * k_all, axis=-1, keepdims=True) + 1e-6)

        q_h = np.repeat(q_norm, heads_per_group, axis=0)
        k_h = np.repeat(k_norm, heads_per_group, axis=0)

        a_in = a_raw[t].astype(np.float32) + dt_bias.astype(np.float32)
        sp = np.where(a_in > 20.0, a_in, np.log1p(np.exp(np.clip(a_in, -80.0, 20.0))))
        decay = np.exp(a_vec.astype(np.float32) * sp)
        b_in = b_raw[t].astype(np.float32)
        beta = 1.0 / (1.0 + np.exp(-np.clip(b_in, -80.0, 80.0)))

        state = state * decay[:, None, None]
        kv_mem = np.einsum("hkv,hk->hv", state, k_h)
        delta = (v_all - kv_mem) * beta[:, None]
        state = state + k_h[:, :, None] * delta[:, None, :]
        out_raw[t] = np.einsum("hkv,hk->hv", state, q_h)

    inv_rms = 1.0 / np.sqrt(np.mean(out_raw * out_raw, axis=-1, keepdims=True) + eps)
    normed = out_raw * inv_rms * norm_w.astype(np.float32)[None, None, :]
    z_f = z.astype(np.float32).reshape(seq_len, num_heads, head_dim)
    gate = z_f * (1.0 / (1.0 + np.exp(-np.clip(z_f, -80.0, 80.0))))
    out = (normed * gate).reshape(seq_len, num_heads * head_dim)
    return out, present_conv, state


def _run_trt_gdn(
    act_dtype: str,
    max_tokens: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    d_conv: int,
    eps: float,
    inputs_list: list[dict[str, np.ndarray]],
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    import tensorrt as trt
    import torch

    from families.minicpm_ocr.native_kernels import add_gdn_forward

    trt_dtype = trt.float16 if act_dtype == "fp16" else trt.float32
    torch_dtype = torch.float16 if act_dtype == "fp16" else torch.float32
    np_dtype = np.float16 if act_dtype == "fp16" else np.float32

    conv_dim = (2 * num_kv_heads + num_heads) * head_dim
    d_inner = num_heads * head_dim

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    config = builder.create_builder_config()
    if act_dtype == "fp32":
        config.clear_flag(trt.BuilderFlag.TF32)

    qkv = network.add_input("qkv", trt_dtype, (-1, conv_dim))
    z = network.add_input("z", trt_dtype, (-1, d_inner))
    a_raw = network.add_input("a_raw", trt_dtype, (-1, num_heads))
    b_raw = network.add_input("b_raw", trt_dtype, (-1, num_heads))
    conv_state_in = network.add_input("conv_state_in", trt_dtype, (conv_dim, d_conv))
    conv_w = network.add_input("conv_w", trt_dtype, (conv_dim, d_conv))
    conv_bias = network.add_input("conv_bias", trt_dtype, (conv_dim,))
    a_vec = network.add_input("A", trt.float32, (num_heads,))
    dt_bias = network.add_input("dt_bias", trt.float32, (num_heads,))
    norm_w = network.add_input("norm_w", trt.float32, (head_dim,))
    ssm_state_in = network.add_input("ssm_state_in", trt.float32, (num_heads, head_dim, head_dim))

    p0 = builder.create_optimization_profile()
    opt_t = min(32, max_tokens)
    p0.set_shape("qkv", (1, conv_dim), (opt_t, conv_dim), (max_tokens, conv_dim))
    p0.set_shape("z", (1, d_inner), (opt_t, d_inner), (max_tokens, d_inner))
    p0.set_shape("a_raw", (1, num_heads), (opt_t, num_heads), (max_tokens, num_heads))
    p0.set_shape("b_raw", (1, num_heads), (opt_t, num_heads), (max_tokens, num_heads))
    config.add_optimization_profile(p0)

    out, present_conv, present_ssm = add_gdn_forward(
        network,
        qkv=qkv,
        z=z,
        a_raw=a_raw,
        b_raw=b_raw,
        conv_state_in=conv_state_in,
        conv_w=conv_w,
        conv_bias=conv_bias,
        A=a_vec,
        dt_bias=dt_bias,
        norm_w=norm_w,
        ssm_state_in=ssm_state_in,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        max_tokens=max_tokens,
        eps=eps,
    )
    out.name = "out"
    present_conv.name = "present_conv"
    present_ssm.name = "present_ssm"
    network.mark_output(out)
    network.mark_output(present_conv)
    network.mark_output(present_ssm)

    plan = builder.build_serialized_network(network, config)
    assert plan is not None
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(bytes(plan))
    assert engine is not None
    context = engine.create_execution_context()

    results = []
    stream = torch.cuda.current_stream()
    for feed in inputs_list:
        t = feed["qkv"].shape[0]
        dev = {}
        for name, arr in feed.items():
            dt = (
                torch.float32 if name in {"A", "dt_bias", "norm_w", "ssm_state_in"} else torch_dtype
            )
            dev[name] = torch.as_tensor(arr, device="cuda").to(dt).contiguous()
            context.set_input_shape(name, tuple(dev[name].shape))
            context.set_tensor_address(name, dev[name].data_ptr())
        out_t = torch.empty((t, d_inner), device="cuda", dtype=torch_dtype)
        pc_t = torch.empty((conv_dim, d_conv), device="cuda", dtype=torch_dtype)
        ps_t = torch.empty((num_heads, head_dim, head_dim), device="cuda", dtype=torch.float32)
        context.set_tensor_address("out", out_t.data_ptr())
        context.set_tensor_address("present_conv", pc_t.data_ptr())
        context.set_tensor_address("present_ssm", ps_t.data_ptr())
        assert context.execute_async_v3(stream.cuda_stream)
        stream.synchronize()
        results.append(
            (
                out_t.cpu().numpy().astype(np_dtype),
                pc_t.cpu().numpy().astype(np_dtype),
                ps_t.cpu().numpy().astype(np.float32),
            )
        )
    return results


@pytest.mark.parametrize("act_dtype", ["fp32", "fp16"])
@pytest.mark.parametrize("seq_len", [1, 7, 32, 33, 65])
def test_gdn_byok_parity(act_dtype: str, seq_len: int) -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for BYOK GDN kernel test")
    from families.minicpm_ocr.native_kernels import gdn_kernels_available

    if not gdn_kernels_available():
        pytest.skip("Native libtrtmc_model_minicpm_ocr.so with BYOK not built")

    rng = np.random.default_rng(1234 + seq_len)
    num_heads = 4
    num_kv_heads = 4
    head_dim = 64
    d_conv = 4
    conv_dim = (2 * num_kv_heads + num_heads) * head_dim
    d_inner = num_heads * head_dim
    np_act = np.float16 if act_dtype == "fp16" else np.float32

    feed = {
        "qkv": (rng.standard_normal((seq_len, conv_dim)) * 0.25).astype(np_act),
        "z": (rng.standard_normal((seq_len, d_inner)) * 0.5).astype(np_act),
        "a_raw": (rng.standard_normal((seq_len, num_heads)) * 0.5).astype(np_act),
        "b_raw": (rng.standard_normal((seq_len, num_heads)) * 0.5).astype(np_act),
        "conv_state_in": (rng.standard_normal((conv_dim, d_conv)) * 0.25).astype(np_act),
        "conv_w": (rng.standard_normal((conv_dim, d_conv)) * 0.2).astype(np_act),
        "conv_bias": (rng.standard_normal((conv_dim,)) * 0.05).astype(np_act),
        "A": (-np.exp(rng.uniform(-1.5, 0.2, size=(num_heads,)))).astype(np.float32),
        "dt_bias": rng.uniform(-0.5, 0.5, size=(num_heads,)).astype(np.float32),
        "norm_w": rng.uniform(0.5, 1.5, size=(head_dim,)).astype(np.float32),
        "ssm_state_in": (rng.standard_normal((num_heads, head_dim, head_dim)) * 0.1).astype(
            np.float32
        ),
    }

    (out, p_conv, p_ssm) = _run_trt_gdn(
        act_dtype, 128, num_heads, num_kv_heads, head_dim, d_conv, 1e-6, [feed]
    )[0]
    ref_out, ref_conv, ref_ssm = _reference_gdn_sequential(
        feed["qkv"],
        feed["z"],
        feed["a_raw"],
        feed["b_raw"],
        feed["conv_state_in"],
        feed["conv_w"],
        feed["conv_bias"],
        feed["A"],
        feed["dt_bias"],
        feed["norm_w"],
        feed["ssm_state_in"],
        num_heads,
        num_kv_heads,
        head_dim,
    )

    out_tol = 2e-4 if act_dtype == "fp32" else 2e-2
    ssm_tol = 2e-4 if act_dtype == "fp32" else 2e-2
    np.testing.assert_allclose(
        p_conv.astype(np.float32), ref_conv, atol=1e-5 if act_dtype == "fp32" else 1e-3
    )
    np.testing.assert_allclose(out.astype(np.float32), ref_out, atol=out_tol, rtol=out_tol)
    np.testing.assert_allclose(p_ssm, ref_ssm, atol=ssm_tol, rtol=ssm_tol)


def test_gdn_byok_multichunk_continuity_and_extremes() -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for BYOK GDN kernel test")
    from families.minicpm_ocr.native_kernels import gdn_kernels_available

    if not gdn_kernels_available():
        pytest.skip("Native libtrtmc_model_minicpm_ocr.so with BYOK not built")

    rng = np.random.default_rng(77)
    num_heads = 4
    num_kv_heads = 4
    head_dim = 128
    d_conv = 4
    conv_dim = (2 * num_kv_heads + num_heads) * head_dim
    d_inner = num_heads * head_dim
    total_t = 70

    base = {
        "qkv": (rng.standard_normal((total_t, conv_dim)) * 0.2).astype(np.float32),
        "z": (rng.standard_normal((total_t, d_inner)) * 0.4).astype(np.float32),
        "a_raw": (rng.standard_normal((total_t, num_heads)) * 0.5).astype(np.float32),
        "b_raw": (rng.standard_normal((total_t, num_heads)) * 0.5).astype(np.float32),
        "conv_state_in": np.zeros((conv_dim, d_conv), dtype=np.float32),
        "conv_w": (rng.standard_normal((conv_dim, d_conv)) * 0.2).astype(np.float32),
        "conv_bias": np.zeros((conv_dim,), dtype=np.float32),
        "A": (-np.exp(rng.uniform(-1.0, 0.0, size=(num_heads,)))).astype(np.float32),
        "dt_bias": rng.uniform(-0.3, 0.3, size=(num_heads,)).astype(np.float32),
        "norm_w": rng.uniform(0.8, 1.2, size=(head_dim,)).astype(np.float32),
        "ssm_state_in": np.zeros((num_heads, head_dim, head_dim), dtype=np.float32),
    }

    (full_out, full_conv, full_ssm) = _run_trt_gdn(
        "fp32", 128, num_heads, num_kv_heads, head_dim, d_conv, 1e-6, [base]
    )[0]

    # Split into chunks (32, 37, 1) and chain states
    cs = base["conv_state_in"].copy()
    ss = base["ssm_state_in"].copy()
    outs = []
    pos = 0
    for sz in (32, 37, 1):
        chunk = dict(base)
        chunk["qkv"] = base["qkv"][pos : pos + sz]
        chunk["z"] = base["z"][pos : pos + sz]
        chunk["a_raw"] = base["a_raw"][pos : pos + sz]
        chunk["b_raw"] = base["b_raw"][pos : pos + sz]
        chunk["conv_state_in"] = cs
        chunk["ssm_state_in"] = ss
        o, cs, ss = _run_trt_gdn(
            "fp32", 128, num_heads, num_kv_heads, head_dim, d_conv, 1e-6, [chunk]
        )[0]
        outs.append(o)
        pos += sz
    chained_out = np.concatenate(outs, axis=0)
    np.testing.assert_allclose(chained_out, full_out, atol=2e-4, rtol=2e-4)
    np.testing.assert_allclose(cs, full_conv, atol=1e-6)
    np.testing.assert_allclose(ss, full_ssm, atol=2e-4, rtol=2e-4)

    # Extreme values: zero Q/K + saturated a_raw/b_raw/z must stay finite
    extreme = dict(base)
    extreme["qkv"] = np.zeros((3, conv_dim), dtype=np.float32)
    extreme["z"] = np.full((3, d_inner), 50.0, dtype=np.float32)
    extreme["a_raw"] = np.array(
        [[-50.0] * num_heads, [50.0] * num_heads, [0.0] * num_heads], dtype=np.float32
    )
    extreme["b_raw"] = np.array(
        [[-50.0] * num_heads, [50.0] * num_heads, [0.0] * num_heads], dtype=np.float32
    )
    eo, ec, es = _run_trt_gdn(
        "fp32", 128, num_heads, num_kv_heads, head_dim, d_conv, 1e-6, [extreme]
    )[0]
    assert np.all(np.isfinite(eo)) and np.all(np.isfinite(ec)) and np.all(np.isfinite(es))


@pytest.mark.parametrize("precision", ["fp32", "fp16", "fp8"])
def test_tiny_dual_profile_decoder_prefill_matches_step_by_step(
    precision: str, monkeypatch
) -> None:
    torch = pytest.importorskip("torch")
    trt = pytest.importorskip("tensorrt")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for TensorRT dual-profile test")
    if precision == "fp8" and torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("FP8 dual-profile test requires Ada/Hopper/Blackwell GPU")
    from families.minicpm_ocr.checkpoint import ModelConfig, TextConfig, VisionConfig
    from families.minicpm_ocr.decoder import build_decoder_engine
    from families.minicpm_ocr.native_kernels import gdn_kernels_available

    if not gdn_kernels_available():
        pytest.skip("Native libtrtmc_model_minicpm_ocr.so with BYOK not built")

    rng = np.random.default_rng(2026)
    hidden = 64
    inter = 128
    vocab = 128
    num_heads = 4
    num_kv_heads = 2
    head_dim = 16
    rotary_dim = 8
    lin_heads = 4
    lin_dim = 16
    d_conv = 4
    conv_dim = 3 * lin_heads * lin_dim
    capacity = 32

    text = TextConfig(
        hidden_size=hidden,
        intermediate_size=inter,
        num_layers=2,
        layer_types=("full_attention", "linear_attention"),
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        rotary_dim=rotary_dim,
        rope_theta=10000.0,
        rms_norm_eps=1e-6,
        linear_conv_kernel=d_conv,
        linear_key_heads=lin_heads,
        linear_value_heads=lin_heads,
        linear_key_dim=lin_dim,
        linear_value_dim=lin_dim,
        vocab_size=vocab,
        max_position_embeddings=128,
    )
    vision = VisionConfig(64, 128, 1, 4, 14, 224, 1e-6)
    cfg = ModelConfig(text, vision, 1, (2, 2), (2,), {})

    weights: dict[str, np.ndarray] = {
        "model.language_model.embed_tokens.weight": (
            rng.standard_normal((vocab, hidden)) * 0.05
        ).astype(np.float32),
        "model.language_model.norm.weight": (rng.standard_normal((hidden,)) * 0.05).astype(
            np.float32
        ),
    }
    for layer, kind in enumerate(text.layer_types):
        p = f"model.language_model.layers.{layer}"
        weights[f"{p}.input_layernorm.weight"] = (rng.standard_normal((hidden,)) * 0.05).astype(
            np.float32
        )
        weights[f"{p}.post_attention_layernorm.weight"] = (
            rng.standard_normal((hidden,)) * 0.05
        ).astype(np.float32)
        weights[f"{p}.mlp.gate_proj.weight"] = (rng.standard_normal((inter, hidden)) * 0.05).astype(
            np.float32
        )
        weights[f"{p}.mlp.up_proj.weight"] = (rng.standard_normal((inter, hidden)) * 0.05).astype(
            np.float32
        )
        weights[f"{p}.mlp.down_proj.weight"] = (rng.standard_normal((hidden, inter)) * 0.05).astype(
            np.float32
        )
        if kind == "linear_attention":
            lp = f"{p}.linear_attn"
            weights[f"{lp}.in_proj_qkv.weight"] = (
                rng.standard_normal((conv_dim, hidden)) * 0.05
            ).astype(np.float32)
            weights[f"{lp}.in_proj_z.weight"] = (
                rng.standard_normal((lin_heads * lin_dim, hidden)) * 0.05
            ).astype(np.float32)
            weights[f"{lp}.in_proj_b.weight"] = (
                rng.standard_normal((lin_heads, hidden)) * 0.05
            ).astype(np.float32)
            weights[f"{lp}.in_proj_a.weight"] = (
                rng.standard_normal((lin_heads, hidden)) * 0.05
            ).astype(np.float32)
            weights[f"{lp}.conv1d.weight"] = (
                rng.standard_normal((conv_dim, 1, d_conv)) * 0.05
            ).astype(np.float32)
            weights[f"{lp}.A_log"] = rng.uniform(-1.0, 0.0, size=(lin_heads,)).astype(np.float32)
            weights[f"{lp}.dt_bias"] = rng.uniform(-0.2, 0.2, size=(lin_heads,)).astype(np.float32)
            weights[f"{lp}.norm.weight"] = rng.uniform(0.8, 1.2, size=(lin_dim,)).astype(np.float32)
            weights[f"{lp}.out_proj.weight"] = (
                rng.standard_normal((hidden, lin_heads * lin_dim)) * 0.05
            ).astype(np.float32)
        else:
            ap = f"{p}.self_attn"
            weights[f"{ap}.q_proj.weight"] = (
                rng.standard_normal((2 * num_heads * head_dim, hidden)) * 0.05
            ).astype(np.float32)
            weights[f"{ap}.k_proj.weight"] = (
                rng.standard_normal((num_kv_heads * head_dim, hidden)) * 0.05
            ).astype(np.float32)
            weights[f"{ap}.v_proj.weight"] = (
                rng.standard_normal((num_kv_heads * head_dim, hidden)) * 0.05
            ).astype(np.float32)
            weights[f"{ap}.q_norm.weight"] = (rng.standard_normal((head_dim,)) * 0.05).astype(
                np.float32
            )
            weights[f"{ap}.k_norm.weight"] = (rng.standard_normal((head_dim,)) * 0.05).astype(
                np.float32
            )
            weights[f"{ap}.o_proj.weight"] = (
                rng.standard_normal((hidden, num_heads * head_dim)) * 0.05
            ).astype(np.float32)

    class _FakeCheckpoint:
        def has(self, name: str) -> bool:
            return name in weights

        def tensor(self, name: str, shape=None) -> np.ndarray:
            arr = weights[name]
            if shape is not None:
                assert tuple(arr.shape) == tuple(shape), (name, arr.shape, shape)
            return arr

    quant = None
    build_precision = precision
    if precision == "fp8":
        from families.minicpm_ocr import quantization

        build_precision = "fp16"
        q_names = quantization.projection_names(text.layer_types)
        q_scales = {name: 4.0 / 448 for name in q_names}
        q_scales[q_names[-1]] = None
        monkeypatch.setattr(
            quantization, "load_activation_scales", lambda text_, norm_, path=None: q_scales
        )
        quant = quantization.decoder_quantization(
            text, weights["model.language_model.norm.weight"], "fp8"
        )
    plan = build_decoder_engine(
        _FakeCheckpoint(), cfg, build_precision, capacity, verbose=False, quant=quant
    )
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    engine = runtime.deserialize_cuda_engine(plan)
    assert engine is not None
    assert engine.num_optimization_profiles == 2
    assert tuple(engine.get_tensor_profile_shape("token_id", 0)[2]) == (capacity,)
    assert tuple(engine.get_tensor_profile_shape("token_id", 1)[2]) == (1,)

    torch_work = torch.float16 if build_precision == "fp16" else torch.float32
    stream = torch.cuda.current_stream()

    def run_sequence(chunks: list[int]) -> tuple[dict[int, np.ndarray], np.ndarray, np.ndarray]:
        ctx_p = engine.create_execution_context()
        ctx_d = engine.create_execution_context()
        assert ctx_p.set_optimization_profile_async(0, stream.cuda_stream)
        assert ctx_d.set_optimization_profile_async(1, stream.cuda_stream)
        stream.synchronize()
        assert ctx_p.active_optimization_profile == 0
        assert ctx_d.active_optimization_profile == 1

        conv_s = torch.zeros((conv_dim, d_conv), device="cuda", dtype=torch_work)
        conv_p = torch.empty_like(conv_s)
        ssm_s = torch.zeros((lin_heads, lin_dim, lin_dim), device="cuda", dtype=torch.float32)
        ssm_p = torch.empty_like(ssm_s)
        ck = torch.full(
            (1, num_kv_heads, capacity, head_dim), float("nan"), device="cuda", dtype=torch_work
        )
        cv = torch.full(
            (1, num_kv_heads, capacity, head_dim), float("nan"), device="cuda", dtype=torch_work
        )
        logits = torch.empty((1, vocab), device="cuda", dtype=torch.float32)

        tokens_all = np.array([5, 11, 23, 7, 19, 31], dtype=np.int32)
        vis_all = (rng.standard_normal((6, hidden)) * 0.1).astype(np.float32)
        use_vis_all = np.array([[0], [1], [1], [0], [1], [0]], dtype=np.int32)
        pos = 0
        logits_by_pos: dict[int, np.ndarray] = {}
        for sz in chunks:
            ctx = ctx_d if sz == 1 else ctx_p
            tok = torch.as_tensor(tokens_all[pos : pos + sz], device="cuda", dtype=torch.int32)
            pid = torch.arange(pos, pos + sz, device="cuda", dtype=torch.int32)
            vis = (
                torch.as_tensor(vis_all[pos : pos + sz], device="cuda").to(torch_work).contiguous()
            )
            uvis = torch.as_tensor(use_vis_all[pos : pos + sz], device="cuda", dtype=torch.int32)
            widx = torch.tensor([pos], device="cuda", dtype=torch.int32)
            kvl = torch.tensor([pos + sz], device="cuda", dtype=torch.int32)
            for name, tensor in (
                ("token_id", tok),
                ("position_id", pid),
                ("visual_embedding", vis),
                ("use_visual_embedding", uvis),
                ("cache_write_idx", widx),
                ("kv_len", kvl),
                ("conv_state_0", conv_s),
                ("ssm_state_0", ssm_s),
                ("cache_k_0", ck),
                ("cache_v_0", cv),
                ("logits", logits),
                ("present_conv_0", conv_p),
                ("present_ssm_0", ssm_p),
                ("cache_k_out_0", ck),
                ("cache_v_out_0", cv),
            ):
                if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                    ctx.set_input_shape(name, tuple(tensor.shape))
                ctx.set_tensor_address(name, tensor.data_ptr())
            assert ctx.execute_async_v3(stream.cuda_stream)
            conv_s.copy_(conv_p)
            ssm_s.copy_(ssm_p)
            stream.synchronize()
            pos += sz
            assert torch.isfinite(ck[:, :, :pos, :]).all()
            assert torch.isfinite(cv[:, :, :pos, :]).all()
            logits_by_pos[pos] = logits.cpu().numpy().copy()
        return logits_by_pos, conv_s.cpu().numpy().astype(np.float32), ssm_s.cpu().numpy()

    # Keep vis_all deterministic across runs by resetting RNG seed
    rng = np.random.default_rng(999)
    logits_batched, conv_batched, ssm_batched = run_sequence([5, 1])
    rng = np.random.default_rng(999)
    logits_chunked, conv_chunked, ssm_chunked = run_sequence([3, 2, 1])
    rng = np.random.default_rng(999)
    logits_step, conv_step, ssm_step = run_sequence([1, 1, 1, 1, 1, 1])

    tol = 2e-4 if precision == "fp32" else (5e-2 if precision == "fp8" else 2e-2)
    for boundary, got_logits in logits_batched.items():
        assert np.isfinite(got_logits).all()
        assert np.isfinite(logits_step[boundary]).all()
        np.testing.assert_allclose(got_logits, logits_step[boundary], atol=tol, rtol=tol)
    for boundary, got_logits in logits_chunked.items():
        assert np.isfinite(got_logits).all()
        np.testing.assert_allclose(got_logits, logits_step[boundary], atol=tol, rtol=tol)
    np.testing.assert_allclose(conv_batched, conv_step, atol=tol, rtol=tol)
    np.testing.assert_allclose(ssm_batched, ssm_step, atol=tol, rtol=tol)
    np.testing.assert_allclose(conv_chunked, conv_step, atol=tol, rtol=tol)
    np.testing.assert_allclose(ssm_chunked, ssm_step, atol=tol, rtol=tol)

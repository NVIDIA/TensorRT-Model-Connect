# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Numerical parity and dual-profile contract tests for Olmo Hybrid dynamic GDN."""

from __future__ import annotations

import math

import numpy as np
import pytest

from families.olmo_hybrid.checkpoint import BF16, expected_tensors
from families.olmo_hybrid.config import ModelConfig
from families.olmo_hybrid.native_kernels import (
    add_gdn_forward,
    gdn_kernels_available,
    gdn_workspace_bytes,
)

pytestmark = [pytest.mark.gpu, pytest.mark.trt]


def _ref_gdn_forward(
    qkv,
    gate,
    a_raw,
    b_raw,
    conv_state_in,
    conv_w,
    a_log,
    dt_bias,
    norm_w,
    state_in,
    *,
    num_heads: int,
    key_dim: int,
    value_dim: int,
    scale_beta: bool,
    norm_eps: float = 1e-5,
):
    import torch
    import torch.nn.functional as F

    seq_len = qkv.shape[0]
    kernel_size = conv_w.shape[0]
    key_width = num_heads * key_dim
    value_width = num_heads * value_dim

    window = torch.cat([conv_state_in, qkv], dim=0)
    present_conv = window[seq_len : seq_len + kernel_size - 1].contiguous()

    conv_out = []
    for t in range(seq_len):
        win = window[t : t + kernel_size].float()
        acc = (win * conv_w.float()).sum(dim=0)
        y = acc.to(torch.bfloat16).float()
        conv_out.append(F.silu(y).to(torch.bfloat16))
    qkv_act = torch.stack(conv_out, dim=0)

    q = qkv_act[:, :key_width].reshape(seq_len, num_heads, key_dim)
    k = qkv_act[:, key_width : 2 * key_width].reshape(seq_len, num_heads, key_dim)
    v = qkv_act[:, 2 * key_width : 2 * key_width + value_width].reshape(
        seq_len, num_heads, value_dim
    ).float()

    def _l2_norm(x):
        xf = x.float()
        scale = xf.abs().amax(dim=-1, keepdim=True).clamp(min=1.0)
        xs = xf / scale
        root_eps = math.sqrt(1e-6) / scale
        denom = (xs.square().sum(dim=-1, keepdim=True) + root_eps.square()).sqrt()
        return (xs / denom).to(torch.bfloat16).float()

    q = _l2_norm(q) * (1.0 / math.sqrt(key_dim))
    k = _l2_norm(k)

    beta = torch.sigmoid(b_raw.float()).to(torch.bfloat16).float()
    if scale_beta:
        beta = beta * 2.0

    a = a_raw.float() + dt_bias.float().unsqueeze(0)
    sp = F.softplus(a)
    tiny = a < -8.0
    log_small = a + torch.log(1.0 - 0.5 * torch.exp(a.clamp(max=-8.0)))
    log_sp = torch.where(tiny, log_small, torch.log(sp.clamp(min=1e-8)))
    log_decay = (log_sp + a_log.float().unsqueeze(0)).clamp(max=5.0)
    decay = torch.exp(-torch.exp(log_decay))

    state = state_in.float().clone()
    outs = []
    for t in range(seq_len):
        d = decay[t].view(num_heads, 1, 1)
        bt = beta[t].view(num_heads, 1, 1)
        kt = k[t].unsqueeze(1)
        qt = q[t].unsqueeze(1)
        vt = v[t].unsqueeze(1)
        history = state * d
        residual = vt - torch.bmm(kt, history)
        update = residual * bt
        state = history + torch.bmm(kt.transpose(1, 2), update)
        ot = torch.bmm(qt, state).squeeze(1)
        outs.append(ot)

    recurrent = torch.stack(outs, dim=0).to(torch.bfloat16).float()
    scale = recurrent.abs().amax(dim=-1, keepdim=True).clamp(min=1.0)
    rs = recurrent / scale
    root_eps = math.sqrt(norm_eps) / scale
    denom = (rs.square().mean(dim=-1, keepdim=True) + root_eps.square()).sqrt()
    normed = (rs / denom).to(torch.bfloat16).float()
    scaled = (normed * norm_w.float().view(1, 1, value_dim)).to(torch.bfloat16).float()
    gated = (scaled * F.silu(gate.float().reshape(seq_len, num_heads, value_dim))).to(torch.bfloat16)
    return gated.reshape(seq_len, value_width), present_conv, state


def _run_byok_gdn(
    qkv,
    gate,
    a_raw,
    b_raw,
    conv_state_in,
    conv_w,
    a_log,
    dt_bias,
    norm_w,
    state_in,
    *,
    num_heads: int,
    key_dim: int,
    value_dim: int,
    scale_beta: bool,
    max_tokens: int,
    norm_eps: float = 1e-5,
):
    import tensorrt as trt
    import torch

    if not gdn_kernels_available():
        pytest.skip("Olmo Hybrid native BYOK GDN kernel library is not available")

    conv_width = num_heads * (2 * key_dim + value_dim)
    value_width = num_heads * value_dim
    kernel_size = conv_w.shape[0]

    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    cfg = builder.create_builder_config()
    cfg.clear_flag(trt.BuilderFlag.TF32)

    qkv_in = net.add_input("qkv", trt.bfloat16, (-1, conv_width))
    gate_in = net.add_input("gate", trt.bfloat16, (-1, value_width))
    a_in = net.add_input("a_raw", trt.bfloat16, (-1, num_heads))
    b_in = net.add_input("b_raw", trt.bfloat16, (-1, num_heads))
    conv_s_in = net.add_input("conv_state_in", trt.bfloat16, (kernel_size - 1, conv_width))
    conv_w_in = net.add_input("conv_w", trt.bfloat16, (kernel_size, conv_width))
    a_log_in = net.add_input("a_log", trt.float32, (num_heads,))
    dt_bias_in = net.add_input("dt_bias", trt.float32, (num_heads,))
    norm_w_in = net.add_input("norm_w", trt.float32, (value_dim,))
    s_in = net.add_input("state_in", trt.float32, (num_heads, key_dim, value_dim))

    out, present_conv, present_state = add_gdn_forward(
        net,
        qkv=qkv_in,
        gate=gate_in,
        a_raw=a_in,
        b_raw=b_in,
        conv_state_in=conv_s_in,
        conv_w=conv_w_in,
        a_log=a_log_in,
        dt_bias=dt_bias_in,
        norm_w=norm_w_in,
        state_in=s_in,
        num_heads=num_heads,
        key_dim=key_dim,
        value_dim=value_dim,
        kernel_size=kernel_size,
        scale_beta=scale_beta,
        max_tokens=max_tokens,
        norm_eps=norm_eps,
    )
    out.name = "out"
    present_conv.name = "present_conv"
    present_state.name = "present_state"
    net.mark_output(out)
    net.mark_output(present_conv)
    net.mark_output(present_state)

    profile = builder.create_optimization_profile()
    profile.set_shape("qkv", (1, conv_width), (min(32, max_tokens), conv_width), (max_tokens, conv_width))
    profile.set_shape("gate", (1, value_width), (min(32, max_tokens), value_width), (max_tokens, value_width))
    profile.set_shape("a_raw", (1, num_heads), (min(32, max_tokens), num_heads), (max_tokens, num_heads))
    profile.set_shape("b_raw", (1, num_heads), (min(32, max_tokens), num_heads), (max_tokens, num_heads))
    cfg.add_optimization_profile(profile)

    plan = builder.build_serialized_network(net, cfg)
    assert plan is not None
    engine = trt.Runtime(logger).deserialize_cuda_engine(plan)
    assert engine is not None
    ctx = engine.create_execution_context()

    def run_once(qkv_t, gate_t, a_t, b_t, cs_t, st_t):
        seq_len = qkv_t.shape[0]
        assert ctx.set_input_shape("qkv", (seq_len, conv_width))
        assert ctx.set_input_shape("gate", (seq_len, value_width))
        assert ctx.set_input_shape("a_raw", (seq_len, num_heads))
        assert ctx.set_input_shape("b_raw", (seq_len, num_heads))
        out_t = torch.empty((seq_len, value_width), device="cuda", dtype=torch.bfloat16)
        pc_t = torch.empty_like(cs_t)
        ps_t = torch.empty_like(st_t)
        bindings = {
            "qkv": qkv_t,
            "gate": gate_t,
            "a_raw": a_t,
            "b_raw": b_t,
            "conv_state_in": cs_t,
            "conv_w": conv_w,
            "a_log": a_log,
            "dt_bias": dt_bias,
            "norm_w": norm_w,
            "state_in": st_t,
            "out": out_t,
            "present_conv": pc_t,
            "present_state": ps_t,
        }
        for name, tensor in bindings.items():
            assert ctx.set_tensor_address(name, tensor.data_ptr())
        assert ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        return out_t, pc_t, ps_t

    return run_once


@pytest.mark.parametrize("seq_len", [1, 7, 32, 65])
@pytest.mark.parametrize("scale_beta", [False, True])
def test_byok_gdn_matches_reference_nonsquare(seq_len: int, scale_beta: bool) -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")

    torch.manual_seed(1234 + seq_len + int(scale_beta))
    num_heads, key_dim, value_dim, kernel_size = 4, 16, 32, 4
    conv_width = num_heads * (2 * key_dim + value_dim)
    value_width = num_heads * value_dim

    qkv = (torch.randn(seq_len, conv_width, device="cuda") * 0.5).to(torch.bfloat16)
    gate = (torch.randn(seq_len, value_width, device="cuda") * 0.5).to(torch.bfloat16)
    a_raw = (torch.randn(seq_len, num_heads, device="cuda") * 0.5).to(torch.bfloat16)
    b_raw = (torch.randn(seq_len, num_heads, device="cuda") * 0.5).to(torch.bfloat16)
    conv_state_in = (torch.randn(kernel_size - 1, conv_width, device="cuda") * 0.25).to(torch.bfloat16)
    conv_w = (torch.randn(kernel_size, conv_width, device="cuda") * 0.25).to(torch.bfloat16)
    a_log = torch.randn(num_heads, device="cuda", dtype=torch.float32) * 0.5 - 1.0
    dt_bias = torch.randn(num_heads, device="cuda", dtype=torch.float32) * 0.25
    norm_w = torch.randn(value_dim, device="cuda", dtype=torch.float32) * 0.5 + 1.0
    state_in = torch.randn(num_heads, key_dim, value_dim, device="cuda", dtype=torch.float32) * 0.1

    runner = _run_byok_gdn(
        qkv,
        gate,
        a_raw,
        b_raw,
        conv_state_in,
        conv_w,
        a_log,
        dt_bias,
        norm_w,
        state_in,
        num_heads=num_heads,
        key_dim=key_dim,
        value_dim=value_dim,
        scale_beta=scale_beta,
        max_tokens=128,
    )
    out, present_conv, present_state = runner(qkv, gate, a_raw, b_raw, conv_state_in, state_in)
    ref_out, ref_conv, ref_state = _ref_gdn_forward(
        qkv,
        gate,
        a_raw,
        b_raw,
        conv_state_in,
        conv_w,
        a_log,
        dt_bias,
        norm_w,
        state_in,
        num_heads=num_heads,
        key_dim=key_dim,
        value_dim=value_dim,
        scale_beta=scale_beta,
    )

    torch.testing.assert_close(present_conv, ref_conv, rtol=0, atol=0)
    torch.testing.assert_close(present_state, ref_state, rtol=1e-3, atol=5e-4)
    torch.testing.assert_close(out.float(), ref_out.float(), rtol=1.5e-2, atol=1.5e-2)


def test_byok_gdn_extreme_decay_and_streaming_continuity() -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")

    torch.manual_seed(42)
    num_heads, key_dim, value_dim, kernel_size = 4, 96, 48, 4
    conv_width = num_heads * (2 * key_dim + value_dim)
    value_width = num_heads * value_dim
    total = 50

    qkv = (torch.randn(total, conv_width, device="cuda") * 0.4).to(torch.bfloat16)
    gate = (torch.randn(total, value_width, device="cuda") * 0.4).to(torch.bfloat16)
    a_raw = (torch.randn(total, num_heads, device="cuda") * 0.5).to(torch.bfloat16)
    a_raw[0] = torch.tensor([-100.0, 100.0, -90.0, -10.0], device="cuda", dtype=torch.bfloat16)
    b_raw = (torch.randn(total, num_heads, device="cuda") * 0.5).to(torch.bfloat16)
    conv_state_in = torch.zeros(kernel_size - 1, conv_width, device="cuda", dtype=torch.bfloat16)
    conv_w = (torch.randn(kernel_size, conv_width, device="cuda") * 0.2).to(torch.bfloat16)
    a_log = torch.tensor([100.0, -10.0, 91.0, 10.0], device="cuda", dtype=torch.float32)
    dt_bias = torch.zeros(num_heads, device="cuda", dtype=torch.float32)
    norm_w = torch.ones(value_dim, device="cuda", dtype=torch.float32)
    state_in = torch.randn(num_heads, key_dim, value_dim, device="cuda", dtype=torch.float32) * 0.25

    assert gdn_workspace_bytes(1024, 30, 96, 192) > 0
    runner = _run_byok_gdn(
        qkv,
        gate,
        a_raw,
        b_raw,
        conv_state_in,
        conv_w,
        a_log,
        dt_bias,
        norm_w,
        state_in,
        num_heads=num_heads,
        key_dim=key_dim,
        value_dim=value_dim,
        scale_beta=True,
        max_tokens=64,
    )

    full_out, full_conv, full_state = runner(qkv, gate, a_raw, b_raw, conv_state_in, state_in)
    assert torch.isfinite(full_out).all()
    assert torch.isfinite(full_state).all()
    ref_full_out, ref_full_conv, ref_full_state = _ref_gdn_forward(
        qkv,
        gate,
        a_raw,
        b_raw,
        conv_state_in,
        conv_w,
        a_log,
        dt_bias,
        norm_w,
        state_in,
        num_heads=num_heads,
        key_dim=key_dim,
        value_dim=value_dim,
        scale_beta=True,
    )
    torch.testing.assert_close(full_conv, ref_full_conv, rtol=0, atol=0)
    torch.testing.assert_close(full_state, ref_full_state, rtol=1e-3, atol=5e-4)
    torch.testing.assert_close(full_out.float(), ref_full_out.float(), rtol=1.5e-2, atol=1.5e-2)

    # Large cumulative decay followed by 17 small decays within the same 32-token chunk must not
    # suffer FP32 prefix-sum cancellation. At t=0..14, g_t = -exp(3) * 8 = -160.68, so prefix sum
    # reaches ~-2410. At t=14 we write a controlled rank-1 state (k & v), at t=20 we probe that
    # state with unit q (testing intra-chunk interval decay (14, 20]), and for t=15..31 we keep
    # small decays g_t ~ -9.6e-5 per step (testing suffix decay (14, 31] into present_state).
    t_cancel = 32
    key_width = num_heads * key_dim
    conv_w_id = torch.zeros((kernel_size, conv_width), device="cuda", dtype=torch.bfloat16)
    conv_w_id[kernel_size - 1] = 1.0
    qkv_cancel = torch.zeros((t_cancel, conv_width), device="cuda", dtype=torch.bfloat16)
    qkv_cancel[14] = 20.0
    qkv_cancel[20, :key_width] = 1.0
    gate_cancel = torch.ones((t_cancel, num_heads * value_dim), device="cuda", dtype=torch.bfloat16)
    b_cancel = torch.zeros((t_cancel, num_heads), device="cuda", dtype=torch.bfloat16)
    a_cancel = torch.full((t_cancel, num_heads), -12.25, device="cuda", dtype=torch.bfloat16)
    a_cancel[:15] = 8.0
    a_log_cancel = torch.full((num_heads,), 3.0, device="cuda", dtype=torch.float32)
    dt_bias_zero = torch.zeros((num_heads,), device="cuda", dtype=torch.float32)
    conv_zero = torch.zeros((kernel_size - 1, conv_width), device="cuda", dtype=torch.bfloat16)
    state_zero = torch.zeros((num_heads, key_dim, value_dim), device="cuda", dtype=torch.float32)
    runner_cancel = _run_byok_gdn(
        qkv_cancel,
        gate_cancel,
        a_cancel,
        b_cancel,
        conv_zero,
        conv_w_id,
        a_log_cancel,
        dt_bias_zero,
        norm_w,
        state_zero,
        num_heads=num_heads,
        key_dim=key_dim,
        value_dim=value_dim,
        scale_beta=True,
        max_tokens=t_cancel,
    )
    cancel_out, cancel_conv, cancel_state = runner_cancel(
        qkv_cancel, gate_cancel, a_cancel, b_cancel, conv_zero, state_zero
    )
    ref_cancel_out, ref_cancel_conv, ref_cancel_state = _ref_gdn_forward(
        qkv_cancel,
        gate_cancel,
        a_cancel,
        b_cancel,
        conv_zero,
        conv_w_id,
        a_log_cancel,
        dt_bias_zero,
        norm_w,
        state_zero,
        num_heads=num_heads,
        key_dim=key_dim,
        value_dim=value_dim,
        scale_beta=True,
    )
    # Negative control: dropping the t=15..31 decays (what FP32 prefix subtraction produces) must
    # diverge well past the assertion tolerance.
    _, _, ref_state_at_14 = _ref_gdn_forward(
        qkv_cancel[:15],
        gate_cancel[:15],
        a_cancel[:15],
        b_cancel[:15],
        conv_zero,
        conv_w_id,
        a_log_cancel,
        dt_bias_zero,
        norm_w,
        state_zero,
        num_heads=num_heads,
        key_dim=key_dim,
        value_dim=value_dim,
        scale_beta=True,
    )
    assert float((ref_state_at_14 - ref_cancel_state).abs().max().item()) > 1e-3
    torch.testing.assert_close(cancel_conv, ref_cancel_conv, rtol=0, atol=0)
    torch.testing.assert_close(cancel_state, ref_cancel_state, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(cancel_out[20].float(), ref_cancel_out[20].float(), rtol=1.5e-2, atol=1.5e-2)
    torch.testing.assert_close(cancel_out.float(), ref_cancel_out.float(), rtol=1.5e-2, atol=1.5e-2)

    # Overflow safety when scale_beta=True (beta -> 2.0) and v is near BF16 max (2e38):
    # beta * v = 4e38 exceeds FLT_MAX, while k_d * (beta * v) ~ 4.08e37 remains finite in FP32/BF16.
    for t_ovf in (1, 4):
        qkv_ovf = torch.zeros((t_ovf, conv_width), device="cuda", dtype=torch.bfloat16)
        qkv_ovf[:, : 2 * key_width] = 1.0
        qkv_ovf[0, 2 * key_width :] = 2.0e38
        gate_ovf = torch.ones((t_ovf, num_heads * value_dim), device="cuda", dtype=torch.bfloat16)
        a_ovf = torch.zeros((t_ovf, num_heads), device="cuda", dtype=torch.bfloat16)
        b_ovf = torch.full((t_ovf, num_heads), 20.0, device="cuda", dtype=torch.bfloat16)
        a_log_ovf = torch.full((num_heads,), -2.0, device="cuda", dtype=torch.float32)
        ovf_runner = _run_byok_gdn(
            qkv_ovf,
            gate_ovf,
            a_ovf,
            b_ovf,
            conv_zero,
            conv_w_id,
            a_log_ovf,
            dt_bias_zero,
            norm_w,
            state_zero,
            num_heads=num_heads,
            key_dim=key_dim,
            value_dim=value_dim,
            scale_beta=True,
            max_tokens=4,
        )
        ovf_out, _, ovf_state = ovf_runner(
            qkv_ovf, gate_ovf, a_ovf, b_ovf, conv_zero, state_zero
        )
        assert torch.isfinite(ovf_out).all(), f"t_ovf={t_ovf}"
        assert torch.isfinite(ovf_state).all(), f"t_ovf={t_ovf}"
        assert float(ovf_state.abs().max().item()) > 1e35

    with pytest.raises(RuntimeError):
        gdn_workspace_bytes(16, num_heads, 512, value_dim)
    with pytest.raises(ValueError):
        gdn_workspace_bytes(0, num_heads, key_dim, value_dim)

    split = 17
    o1, c1, s1 = runner(
        qkv[:split].clone(),
        gate[:split].clone(),
        a_raw[:split].clone(),
        b_raw[:split].clone(),
        conv_state_in,
        state_in,
    )
    o2, c2, s2 = runner(
        qkv[split:].clone(),
        gate[split:].clone(),
        a_raw[split:].clone(),
        b_raw[split:].clone(),
        c1,
        s1,
    )
    torch.testing.assert_close(c2, full_conv, rtol=0, atol=0)
    torch.testing.assert_close(s2, full_state, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(torch.cat([o1, o2], dim=0).float(), full_out.float(), rtol=1e-2, atol=1e-2)

    # Single-token decode step equivalence from split state.
    o_step, c_step, s_step = runner(
        qkv[split : split + 1].clone(),
        gate[split : split + 1].clone(),
        a_raw[split : split + 1].clone(),
        b_raw[split : split + 1].clone(),
        c1,
        s1,
    )
    torch.testing.assert_close(o_step.float(), o2[:1].float(), rtol=1e-2, atol=1e-2)
    assert torch.isfinite(c_step).all() and torch.isfinite(s_step).all()


def test_dynamic_network_matches_legacy_single_token_logits() -> None:
    torch = pytest.importorskip("torch")
    trt = pytest.importorskip("tensorrt")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    if not gdn_kernels_available():
        pytest.skip("Olmo Hybrid native BYOK GDN kernel library is not available")

    from families.olmo_hybrid.graph import define_dynamic_network, define_network

    cfg = ModelConfig.from_dict(
        {
            "model_type": "olmo_hybrid",
            "architectures": ["OlmoHybridForCausalLM"],
            "hidden_size": 32,
            "intermediate_size": 64,
            "vocab_size": 257,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 4,
            "hidden_act": "silu",
            "max_position_embeddings": 64,
            "attention_bias": False,
            "attention_dropout": 0.0,
            "tie_word_embeddings": False,
            "layer_types": [
                "linear_attention",
                "full_attention",
                "linear_attention",
                "linear_attention",
            ],
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 2,
            "linear_key_head_dim": 8,
            "linear_value_head_dim": 16,
            "linear_conv_kernel_dim": 4,
            "linear_allow_neg_eigval": True,
            "rms_norm_eps": 1e-6,
            "eos_token_id": 256,
            "rope_parameters": {"rope_theta": None},
        }
    )

    rng = np.random.default_rng(7)
    weights = {}
    for name, shape in expected_tensors(cfg).items():
        if name.endswith("A_log"):
            arr = rng.normal(-1.0, 0.2, size=shape).astype(np.float32)
        elif name.endswith("dt_bias") or name.endswith("norm.weight"):
            arr = rng.normal(1.0 if name.endswith("norm.weight") else 0.0, 0.1, size=shape).astype(
                BF16 if not name.endswith("dt_bias") else np.float32
            )
        else:
            arr = (rng.normal(0.0, 0.08, size=shape)).astype(BF16)
        weights[name] = arr

    max_cache = 32
    tokens = [5, 19, 3, 42, 7, 11, 23, 8, 99]

    # Build legacy static single-token network and run sequentially.
    logger = trt.Logger(trt.Logger.ERROR)
    b1 = trt.Builder(logger)
    n1 = b1.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    c1 = b1.create_builder_config()
    c1.clear_flag(trt.BuilderFlag.TF32)
    g1 = define_network(n1, cfg, weights, max_cache)
    p1 = b1.build_serialized_network(n1, c1)
    del g1
    assert p1 is not None
    e1 = trt.Runtime(logger).deserialize_cuda_engine(p1)
    ctx1 = e1.create_execution_context()

    legacy_k = torch.zeros((max_cache, cfg.kv_width), device="cuda", dtype=torch.bfloat16)
    legacy_v = torch.zeros((max_cache, cfg.kv_width), device="cuda", dtype=torch.bfloat16)
    pk = torch.empty((1, cfg.kv_width), device="cuda", dtype=torch.bfloat16)
    pv = torch.empty((1, cfg.kv_width), device="cuda", dtype=torch.bfloat16)
    linear_layers = (0, 2, 3)
    l_convs = {
        i: torch.zeros((cfg.kernel_size - 1, cfg.conv_width), device="cuda", dtype=torch.bfloat16)
        for i in linear_layers
    }
    l_pconvs = {i: torch.empty_like(t) for i, t in l_convs.items()}
    l_states = {
        i: torch.zeros(cfg.recurrent_shape, device="cuda", dtype=torch.float32)
        for i in linear_layers
    }
    l_pstates = {i: torch.empty_like(t) for i, t in l_states.items()}
    mask = torch.zeros((1, 1, 1, max_cache + 1), device="cuda", dtype=torch.float32)
    mask[0, 0, 0, max_cache] = 1.0
    legacy_logits = torch.empty((1, cfg.vocab_size), device="cuda", dtype=torch.float32)
    legacy_prefill_logits = None

    for pos, tok in enumerate(tokens):
        tok_t = torch.tensor([tok], device="cuda", dtype=torch.int32)
        addrs = {
            "token_id": tok_t,
            "attention_mask": mask,
            "cache_k_1": legacy_k,
            "cache_v_1": legacy_v,
            "present_k_1": pk,
            "present_v_1": pv,
            "logits": legacy_logits,
        }
        for i in linear_layers:
            addrs[f"cache_conv_{i}"] = l_convs[i]
            addrs[f"present_conv_{i}"] = l_pconvs[i]
            addrs[f"cache_state_{i}"] = l_states[i]
            addrs[f"present_state_{i}"] = l_pstates[i]
        for name, tensor in addrs.items():
            assert ctx1.set_tensor_address(name, tensor.data_ptr())
        assert ctx1.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        if pos == len(tokens) - 2:
            legacy_prefill_logits = legacy_logits.clone()
        legacy_k[pos] = pk[0]
        legacy_v[pos] = pv[0]
        mask[0, 0, 0, pos] = 1.0
        for i in linear_layers:
            l_convs[i].copy_(l_pconvs[i])
            l_states[i].copy_(l_pstates[i])
    assert legacy_prefill_logits is not None

    # Build dual-profile dynamic network and run prefill (8 tokens) + decode (1 token).
    b2 = trt.Builder(logger)
    n2 = b2.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    c2 = b2.create_builder_config()
    c2.clear_flag(trt.BuilderFlag.TF32)
    g2 = define_dynamic_network(n2, cfg, weights, max_cache, max_cache)
    prof0 = b2.create_optimization_profile()
    prof0.set_shape("token_id", (1,), (8,), (max_cache,))
    c2.add_optimization_profile(prof0)
    prof1 = b2.create_optimization_profile()
    prof1.set_shape("token_id", (1,), (1,), (1,))
    c2.add_optimization_profile(prof1)
    p2 = b2.build_serialized_network(n2, c2)
    del g2
    assert p2 is not None
    e2 = trt.Runtime(logger).deserialize_cuda_engine(p2)
    assert e2.num_optimization_profiles == 2
    ctx_prefill = e2.create_execution_context()
    ctx_decode = e2.create_execution_context()
    assert ctx_prefill.set_optimization_profile_async(0, torch.cuda.current_stream().cuda_stream)
    assert ctx_decode.set_optimization_profile_async(1, torch.cuda.current_stream().cuda_stream)

    dyn_k = torch.zeros((1, cfg.num_attention_heads, max_cache, cfg.head_dim), device="cuda", dtype=torch.bfloat16)
    dyn_v = torch.zeros((1, cfg.num_attention_heads, max_cache, cfg.head_dim), device="cuda", dtype=torch.bfloat16)
    d_convs = {
        i: torch.zeros((cfg.kernel_size - 1, cfg.conv_width), device="cuda", dtype=torch.bfloat16)
        for i in linear_layers
    }
    d_pconvs = {i: torch.empty_like(t) for i, t in d_convs.items()}
    d_states = {
        i: torch.zeros(cfg.recurrent_shape, device="cuda", dtype=torch.float32)
        for i in linear_layers
    }
    d_pstates = {i: torch.empty_like(t) for i, t in d_states.items()}
    dyn_logits = torch.empty((1, cfg.vocab_size), device="cuda", dtype=torch.float32)

    def run_chunk(ctx, chunk_tokens, write_pos):
        tok_t = torch.tensor(chunk_tokens, device="cuda", dtype=torch.int32)
        widx = torch.tensor([write_pos], device="cuda", dtype=torch.int32)
        kvlen = torch.tensor([write_pos + len(chunk_tokens)], device="cuda", dtype=torch.int32)
        assert ctx.set_input_shape("token_id", (len(chunk_tokens),))
        addrs = {
            "token_id": tok_t,
            "cache_write_idx": widx,
            "kv_len": kvlen,
            "cache_k_1": dyn_k,
            "cache_v_1": dyn_v,
            "cache_k_out_1": dyn_k,
            "cache_v_out_1": dyn_v,
            "logits": dyn_logits,
        }
        for i in linear_layers:
            addrs[f"cache_conv_{i}"] = d_convs[i]
            addrs[f"present_conv_{i}"] = d_pconvs[i]
            addrs[f"cache_state_{i}"] = d_states[i]
            addrs[f"present_state_{i}"] = d_pstates[i]
        for name, tensor in addrs.items():
            assert ctx.set_tensor_address(name, tensor.data_ptr())
        assert ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        for i in linear_layers:
            d_convs[i].copy_(d_pconvs[i])
            d_states[i].copy_(d_pstates[i])

    # Step-by-step T=1 through Profile 1 must match legacy single-token tightly.
    for i in linear_layers:
        d_convs[i].zero_()
        d_states[i].zero_()
    dyn_k.zero_()
    dyn_v.zero_()
    for pos, tok in enumerate(tokens):
        run_chunk(ctx_decode, [tok], pos)
    torch.testing.assert_close(dyn_logits, legacy_logits, rtol=1e-2, atol=1e-2)
    assert int(dyn_logits.argmax().item()) == int(legacy_logits.argmax().item())

    # Batched prefill (Profile 0, T=8) + decode (Profile 1, T=1) vs legacy single-token:
    # deliberately poison the entire aliased KV buffers with NaN before the first chunk so that
    # unwritten rows contain NaN; parity proves unused rows never contaminate attention output.
    for i in linear_layers:
        d_convs[i].zero_()
        d_states[i].zero_()
    dyn_k.fill_(float("nan"))
    dyn_v.fill_(float("nan"))
    run_chunk(ctx_prefill, tokens[:-1], 0)
    prefill_logits = dyn_logits.clone()
    assert torch.isfinite(prefill_logits).all()
    torch.testing.assert_close(prefill_logits, legacy_prefill_logits, rtol=8e-2, atol=8e-2)
    assert int(prefill_logits.argmax().item()) == int(legacy_prefill_logits.argmax().item())
    run_chunk(ctx_decode, tokens[-1:], len(tokens) - 1)

    assert torch.isfinite(dyn_logits).all()
    torch.testing.assert_close(dyn_logits, legacy_logits, rtol=8e-2, atol=8e-2)
    assert int(dyn_logits.argmax().item()) == int(legacy_logits.argmax().item())

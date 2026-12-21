# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for Qwen3.8 TVM-FFI BYOK dynamic GDN and dual-profile text/media execution."""

from __future__ import annotations

from dataclasses import dataclass
from unittest.mock import MagicMock

import numpy as np
import pytest

from families.qwen3_8 import model
from families.qwen3_8.build_request import BuildRequest
from families.qwen3_8.config import ModelConfig


def _tiny_config(*, with_vision: bool = False) -> ModelConfig:
    text_cfg = {
        "model_type": "qwen3_5_text",
        "output_gate_type": "swish",
        "hidden_size": 128,
        "intermediate_size": 256,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "vocab_size": 256,
        "max_position_embeddings": 2048,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "partial_rotary_factor": 0.5,
        "rope_parameters": {
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.5,
            "mrope_section": [3, 3, 2],
            "mrope_interleaved": True,
        },
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 32,
        "linear_value_head_dim": 32,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "full_attention_interval": 4,
        "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        "bos_token_id": 1,
        "eos_token_id": 2,
    }
    raw = {"model_type": "qwen3_5", "text_config": text_cfg}
    if with_vision:
        raw["vision_config"] = {"hidden_size": 64, "out_hidden_size": 128}
    return ModelConfig(
        model_type="qwen3_5",
        hidden_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=256,
        intermediate_size=256,
        max_position_embeddings=2048,
        rms_norm_eps=1e-6,
        bos_token_id=1,
        eos_token_id=2,
        raw=raw,
    )


def _tiny_weights(config: ModelConfig, *, seed: int = 7) -> dict:
    rng = np.random.default_rng(seed)
    h = config.hidden_size
    mlp = config.intermediate_size
    vocab = config.vocab_size
    n_heads = config.num_attention_heads
    n_kv = config.num_key_value_heads
    head_dim = 32
    attn_size = n_heads * head_dim
    kv_size = n_kv * head_dim
    dn_heads = 4
    dn_kv = 2
    dn_dim = 32
    d_inner = dn_heads * dn_dim
    conv_dim = (2 * dn_kv + dn_heads) * dn_dim
    d_conv = 4

    def rnd(*shape, scale=0.05):
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    weights = {
        "_layer_types": ["deltanet", "deltanet", "deltanet", "attention"],
        "_d_inner": d_inner,
        "_d_conv": d_conv,
        "_conv_dim": conv_dim,
        "_deltanet_num_heads": dn_heads,
        "_deltanet_num_kv_heads": dn_kv,
        "_deltanet_head_dim": dn_dim,
        "_num_mamba_layers": 3,
        "_num_attention_layers": 1,
        "_attn_size": attn_size,
        "_mlp_size": mlp,
        "_partial_rotary_factor": 0.5,
        "_rope_theta": 10000.0,
        "embedding": rnd(vocab, h, scale=0.2),
        "final_norm": np.ones(h, dtype=np.float32),
        "w_lm_head": rnd(h, vocab, scale=0.08),
    }
    for i, lt in enumerate(weights["_layer_types"]):
        p = f"layer.{i}"
        weights[f"{p}.input_norm"] = np.ones(h, dtype=np.float32)
        weights[f"{p}.post_attn_norm"] = np.ones(h, dtype=np.float32)
        weights[f"{p}.w_gate"] = rnd(h, mlp)
        weights[f"{p}.w_up"] = rnd(h, mlp)
        weights[f"{p}.w_down"] = rnd(mlp, h)
        if lt == "deltanet":
            weights[f"{p}.deltanet_in_proj_qkv"] = rnd(h, conv_dim)
            weights[f"{p}.deltanet_z_proj"] = rnd(h, d_inner)
            weights[f"{p}.deltanet_a_proj"] = rnd(h, dn_heads)
            weights[f"{p}.deltanet_b_proj"] = rnd(h, dn_heads)
            weights[f"{p}.conv1d_weight"] = rnd(conv_dim, d_conv, scale=0.2)
            weights[f"{p}.conv1d_bias"] = rnd(conv_dim, scale=0.05)
            weights[f"{p}.A"] = -np.exp(rng.uniform(-1.5, 0.2, dn_heads)).astype(np.float32)
            weights[f"{p}.dt_bias"] = rnd(dn_heads, scale=0.2)
            weights[f"{p}.deltanet_norm"] = 1.0 + rnd(d_inner, scale=0.05)
            weights[f"{p}.deltanet_out_proj"] = rnd(d_inner, h)
        else:
            weights[f"{p}.w_q"] = rnd(h, attn_size)
            weights[f"{p}.w_k"] = rnd(h, kv_size)
            weights[f"{p}.w_v"] = rnd(h, kv_size)
            weights[f"{p}.w_o"] = rnd(attn_size, h)
            weights[f"{p}.w_gate_attn"] = rnd(h, attn_size)
            weights[f"{p}.q_norm"] = np.ones(head_dim, dtype=np.float32)
            weights[f"{p}.k_norm"] = np.ones(head_dim, dtype=np.float32)
    return weights


def _section_writer():
    from contextlib import contextmanager
    import io

    writer = MagicMock()

    @contextmanager
    def open_section(name):
        buf = io.BytesIO()
        yield buf
        writer.add_bytes(name, buf.getvalue())

    writer.open_section.side_effect = open_section
    return writer


def _streamed(payload: bytes):
    mock = MagicMock()

    def write(*_args, plan_stream=None, **_kwargs):
        if plan_stream is not None:
            plan_stream.write(payload)
            return None
        return payload

    mock.side_effect = write
    return mock


def test_visual_dynamic_bundle_uses_dual_profile_with_media_inputs(monkeypatch, tmp_path) -> None:
    from families.qwen3_8 import native_media, vision
    from families.qwen3_8.native_plugins import gdn_plugin_builder

    @dataclass
    class _FakeVisCfg:
        merge: int = 2

    config = _tiny_config(with_vision=True)
    monkeypatch.setattr(model.ModelConfig, "from_dir", lambda _: config)
    monkeypatch.setattr(model.Qwen38Model, "load_weights", lambda *_a, **_kw: {})
    decode = _streamed(b"target")
    prefill = _streamed(b"prefill")
    monkeypatch.setattr(model.Qwen38Model, "build_engine", decode)
    monkeypatch.setattr(model.Qwen38Model, "build_engine_prefill", prefill)
    monkeypatch.setattr(model, "_runtime_config", lambda *_a, **kw: kw)
    monkeypatch.setattr(gdn_plugin_builder, "prefill_plugin_unavailable_reason", lambda: None)
    monkeypatch.setattr(
        native_media, "native_media_metadata", lambda *_a, **_kw: (_FakeVisCfg(), {"max_tokens": 16})
    )
    monkeypatch.setattr(vision, "load_vision_weights", lambda *_a, **_kw: ({}, None))
    monkeypatch.setattr(vision, "build_vision_engine", lambda *_a, **_kw: b"vis")

    writer = _section_writer()
    model._build_native(
        BuildRequest(tmp_path, tmp_path / "out", "qwen3_8", "vision_language_generation", "fp16"),
        writer,
    )
    decode.assert_not_called()
    prefill.assert_called_once()
    assert prefill.call_args.kwargs["dynamic"] is True
    assert prefill.call_args.kwargs["native_kv"] is True
    assert prefill.call_args.kwargs["decode_profile"] is True
    assert prefill.call_args.kwargs["media_inputs"] is True
    names = [call.args[0] for call in writer.add_bytes.call_args_list]
    assert "prefill_engine.plan" in names
    assert "native_visual.plan" in names
    assert "engine.plan" not in names
    runtime = next(
        call.args[1] for call in writer.add_json.call_args_list if call.args[0] == "runtime.json"
    )
    assert runtime["decoder_engine_layout"] == "dual_profile"
    assert runtime["prefill_dynamic"] is True
    assert runtime["kv_native"] is True
    assert runtime["byok_gdn_kernels"] is True


def test_visual_static_bundle_retains_single_token_decoder(monkeypatch, tmp_path) -> None:
    from families.qwen3_8 import native_media, vision

    @dataclass
    class _FakeVisCfg:
        merge: int = 2

    config = _tiny_config(with_vision=True)
    monkeypatch.setattr(model.ModelConfig, "from_dir", lambda _: config)
    monkeypatch.setattr(model.Qwen38Model, "load_weights", lambda *_a, **_kw: {})
    decode = _streamed(b"target")
    prefill = _streamed(b"prefill")
    monkeypatch.setattr(model.Qwen38Model, "build_engine", decode)
    monkeypatch.setattr(model.Qwen38Model, "build_engine_prefill", prefill)
    monkeypatch.setattr(model, "_runtime_config", lambda *_a, **kw: kw)
    monkeypatch.setattr(
        native_media, "native_media_metadata", lambda *_a, **_kw: (_FakeVisCfg(), {"max_tokens": 16})
    )
    monkeypatch.setattr(vision, "load_vision_weights", lambda *_a, **_kw: ({}, None))
    monkeypatch.setattr(vision, "build_vision_engine", lambda *_a, **_kw: b"vis")

    writer = _section_writer()
    model._build_native(
        BuildRequest(
            tmp_path,
            tmp_path / "out",
            "qwen3_8",
            "vision_language_generation",
            "fp16",
            prefill_engine="static",
        ),
        writer,
    )
    decode.assert_called_once()
    assert decode.call_args.kwargs["media_inputs"] is True
    prefill.assert_not_called()
    runtime = next(
        call.args[1] for call in writer.add_json.call_args_list if call.args[0] == "runtime.json"
    )
    assert runtime["decoder_engine_layout"] == "single"
    assert runtime["prefill_chunk_len"] == 0


def test_build_engine_prefill_media_requires_dynamic() -> None:
    with pytest.raises(ValueError, match="media_inputs"):
        model.Qwen38Model().build_engine_prefill(
            None, {}, 256, 64, dynamic=False, media_inputs=True
        )


def _reference_gdn_forward(
    qkv, z, a_raw, b_raw, conv_state, conv_w, conv_bias, A, dt_bias, norm_w, ssm_state,
    num_heads, num_kv_heads, head_dim, eps=1e-6,
):
    import torch
    import torch.nn.functional as F

    seq_len = qkv.shape[0]
    d_conv = conv_state.shape[1]
    qk_dim = num_kv_heads * head_dim
    d_inner = num_heads * head_dim
    group = num_heads // num_kv_heads

    ext = torch.cat([conv_state.float(), qkv.float().T], dim=1)
    present_conv = ext[:, -d_conv:]
    conv_out = torch.zeros((qkv.shape[1], seq_len), dtype=torch.float32, device=qkv.device)
    for j in range(d_conv):
        conv_out = conv_out + ext[:, 1 + j : 1 + j + seq_len] * conv_w.float()[:, j : j + 1]
    conv_out = (conv_out + conv_bias.float().unsqueeze(1)).to(qkv.dtype).float()
    qkv_act = F.silu(conv_out).to(qkv.dtype).float().T

    q = qkv_act[:, :qk_dim].view(seq_len, num_kv_heads, head_dim)
    k = qkv_act[:, qk_dim : 2 * qk_dim].view(seq_len, num_kv_heads, head_dim)
    v = qkv_act[:, 2 * qk_dim :].view(seq_len, num_heads, head_dim)
    q = (q / torch.sqrt((q * q).sum(dim=-1, keepdim=True) + eps)).to(qkv.dtype).float() * (
        head_dim ** -0.5
    )
    k = (k / torch.sqrt((k * k).sum(dim=-1, keepdim=True) + eps)).to(qkv.dtype).float()
    if group > 1:
        q = q.repeat_interleave(group, dim=1)
        k = k.repeat_interleave(group, dim=1)

    g = A.float().unsqueeze(0) * F.softplus(a_raw.float() + dt_bias.float().unsqueeze(0))
    beta = torch.sigmoid(b_raw.float()).to(qkv.dtype).float()

    state = ssm_state.float().clone()
    outs = []
    for t in range(seq_len):
        state = state * torch.exp(g[t]).view(num_heads, 1, 1)
        kv_mem = torch.einsum("hkv,hk->hv", state, k[t])
        delta = (v[t] - kv_mem) * beta[t].view(num_heads, 1)
        state = state + torch.einsum("hk,hv->hkv", k[t], delta)
        o = torch.einsum("hkv,hk->hv", state, q[t]).to(qkv.dtype).float()
        rms = torch.sqrt((o * o).mean(dim=-1, keepdim=True) + eps)
        o = (o / rms).reshape(d_inner) * norm_w.float() * F.silu(z[t].float())
        outs.append(o)
    return torch.stack(outs, dim=0), present_conv, state


@pytest.mark.gpu
@pytest.mark.parametrize("precision", ["fp16", "bf16"])
def test_byok_gdn_forward_matches_reference(precision: str) -> None:
    torch = pytest.importorskip("torch")
    trt = pytest.importorskip("tensorrt")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from families.qwen3_8.native_kernels import add_gdn_forward, gdn_kernels_available

    if not gdn_kernels_available():
        pytest.skip("Qwen3.8 TVM-FFI BYOK GDN kernel library not built")

    torch_dtype = torch.float16 if precision == "fp16" else torch.bfloat16
    trt_dtype = trt.float16 if precision == "fp16" else trt.bfloat16
    H, NKV, D, d_conv, max_T = 8, 4, 64, 4, 128
    conv_dim = (2 * NKV + H) * D
    d_inner = H * D

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    cfg = builder.create_builder_config()

    qkv_in = net.add_input("qkv", trt_dtype, (-1, conv_dim))
    z_in = net.add_input("z", trt_dtype, (-1, d_inner))
    a_in = net.add_input("a", trt_dtype, (-1, H))
    b_in = net.add_input("b", trt_dtype, (-1, H))
    cs_in = net.add_input("conv_state", trt_dtype, (conv_dim, d_conv))
    cw_in = net.add_input("conv_w", trt_dtype, (conv_dim, d_conv))
    cb_in = net.add_input("conv_b", trt_dtype, (conv_dim,))
    A_in = net.add_input("A", trt.float32, (H,))
    dt_in = net.add_input("dt_bias", trt.float32, (H,))
    nw_in = net.add_input("norm_w", trt.float32, (d_inner,))
    ssm_in = net.add_input("ssm_state", trt.float32, (H, D, D))

    for min_t, opt_t, max_t in ((1, 64, max_T), (1, 1, 1)):
        prof = builder.create_optimization_profile()
        prof.set_shape("qkv", (min_t, conv_dim), (opt_t, conv_dim), (max_t, conv_dim))
        prof.set_shape("z", (min_t, d_inner), (opt_t, d_inner), (max_t, d_inner))
        prof.set_shape("a", (min_t, H), (opt_t, H), (max_t, H))
        prof.set_shape("b", (min_t, H), (opt_t, H), (max_t, H))
        cfg.add_optimization_profile(prof)

    out, pconv, pssm = add_gdn_forward(
        net, qkv=qkv_in, z=z_in, a_raw=a_in, b_raw=b_in, conv_state_in=cs_in,
        conv_w=cw_in, conv_bias=cb_in, A=A_in, dt_bias=dt_in, norm_w=nw_in,
        ssm_state_in=ssm_in, num_heads=H, num_kv_heads=NKV, head_dim=D, max_tokens=max_T,
    )
    out.name, pconv.name, pssm.name = "out", "present_conv", "present_ssm"
    for tensor in (out, pconv, pssm):
        net.mark_output(tensor)

    plan = builder.build_serialized_network(net, cfg)
    assert plan is not None
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    assert engine is not None

    gen = torch.Generator(device="cuda").manual_seed(42)
    conv_w = (torch.randn(conv_dim, d_conv, generator=gen, device="cuda") * 0.2).to(torch_dtype)
    conv_b = (torch.randn(conv_dim, generator=gen, device="cuda") * 0.05).to(torch_dtype)
    A = -torch.exp(torch.empty(H, device="cuda").uniform_(-1.5, 0.2, generator=gen))
    dt_b = torch.randn(H, generator=gen, device="cuda") * 0.2
    norm_w = 1.0 + torch.randn(d_inner, generator=gen, device="cuda") * 0.1

    def run_engine(ctx, profile_idx, qkv, z, a, b, cs, ssm):
        assert ctx.set_optimization_profile_async(
            profile_idx, torch.cuda.current_stream().cuda_stream
        )
        torch.cuda.synchronize()
        assert ctx.active_optimization_profile == profile_idx
        seq = qkv.shape[0]
        ctx.set_input_shape("qkv", (seq, conv_dim))
        ctx.set_input_shape("z", (seq, d_inner))
        ctx.set_input_shape("a", (seq, H))
        ctx.set_input_shape("b", (seq, H))
        y = torch.empty((seq, d_inner), dtype=torch_dtype, device="cuda")
        pc = torch.empty((conv_dim, d_conv), dtype=torch_dtype, device="cuda")
        ps = torch.empty((H, D, D), dtype=torch.float32, device="cuda")
        bindings = {
            "qkv": qkv, "z": z, "a": a, "b": b, "conv_state": cs, "conv_w": conv_w,
            "conv_b": conv_b, "A": A, "dt_bias": dt_b, "norm_w": norm_w, "ssm_state": ssm,
            "out": y, "present_conv": pc, "present_ssm": ps,
        }
        for name, tensor in bindings.items():
            ctx.set_tensor_address(name, tensor.data_ptr())
        assert ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        return y, pc, ps

    ctx = engine.create_execution_context()
    atol = 1e-2 if precision == "fp16" else 3e-2
    for seq, prof_idx in ((1, 1), (1, 0), (17, 0), (64, 0), (100, 0)):
        qkv = (torch.randn(seq, conv_dim, generator=gen, device="cuda") * 0.3).to(torch_dtype)
        z = (torch.randn(seq, d_inner, generator=gen, device="cuda") * 0.3).to(torch_dtype)
        a = (torch.randn(seq, H, generator=gen, device="cuda") * 0.3).to(torch_dtype)
        b = (torch.randn(seq, H, generator=gen, device="cuda") * 0.3).to(torch_dtype)
        cs = (torch.randn(conv_dim, d_conv, generator=gen, device="cuda") * 0.2).to(torch_dtype)
        ssm = torch.randn(H, D, D, generator=gen, device="cuda") * 0.05

        y, pc, ps = run_engine(ctx, prof_idx, qkv, z, a, b, cs, ssm)
        ref_y, ref_pc, ref_ps = _reference_gdn_forward(
            qkv, z, a, b, cs, conv_w, conv_b, A, dt_b, norm_w, ssm, H, NKV, D
        )
        assert torch.allclose(y.float(), ref_y, atol=atol, rtol=atol)
        assert torch.allclose(pc.float(), ref_pc, atol=1e-3, rtol=1e-3)
        assert torch.allclose(ps, ref_ps, atol=atol, rtol=atol)

    # Chunk continuity: T=75 single call == T=40 + T=35 == T=1 step-by-step
    qkv = (torch.randn(75, conv_dim, generator=gen, device="cuda") * 0.3).to(torch_dtype)
    z = (torch.randn(75, d_inner, generator=gen, device="cuda") * 0.3).to(torch_dtype)
    a = (torch.randn(75, H, generator=gen, device="cuda") * 0.3).to(torch_dtype)
    b = (torch.randn(75, H, generator=gen, device="cuda") * 0.3).to(torch_dtype)
    cs0 = torch.zeros(conv_dim, d_conv, dtype=torch_dtype, device="cuda")
    ssm0 = torch.zeros(H, D, D, dtype=torch.float32, device="cuda")

    y_all, pc_all, ps_all = run_engine(ctx, 0, qkv, z, a, b, cs0, ssm0)
    y1, pc1, ps1 = run_engine(ctx, 0, qkv[:40], z[:40], a[:40], b[:40], cs0, ssm0)
    y2, pc2, ps2 = run_engine(ctx, 0, qkv[40:], z[40:], a[40:], b[40:], pc1, ps1)
    assert torch.allclose(torch.cat([y1, y2], dim=0).float(), y_all.float(), atol=atol, rtol=atol)
    assert torch.allclose(pc2.float(), pc_all.float(), atol=1e-3, rtol=1e-3)
    assert torch.allclose(ps2, ps_all, atol=atol, rtol=atol)

    step_ys = []
    cur_cs, cur_ssm = cs0, ssm0
    for t in range(75):
        yt, cur_cs, cur_ssm = run_engine(
            ctx, 1, qkv[t : t + 1], z[t : t + 1], a[t : t + 1], b[t : t + 1], cur_cs, cur_ssm
        )
        step_ys.append(yt)
    assert torch.allclose(torch.cat(step_ys, dim=0).float(), y_all.float(), atol=atol, rtol=atol)
    assert torch.allclose(cur_cs.float(), pc_all.float(), atol=1e-3, rtol=1e-3)
    assert torch.allclose(cur_ssm, ps_all, atol=atol, rtol=atol)

    # Low-norm Q/K (sqrt(sum_sq + eps)), negative conv+SiLU rounding in ActT,
    # and ActT beta rounding (b=9.0 in FP16, b=6.25 in BF16).
    for seq, prof_idx in ((1, 1), (35, 0)):
        conv_w_id = torch.zeros((conv_dim, d_conv), dtype=torch_dtype, device="cuda")
        conv_w_id[:, -1] = 1.0
        conv_b_zero = torch.zeros((conv_dim,), dtype=torch_dtype, device="cuda")
        qkv_edge = torch.zeros((seq, conv_dim), dtype=torch_dtype, device="cuda")
        qk_dim = NKV * D
        qkv_edge[:, :qk_dim] = -21.0
        qkv_edge[:, qk_dim : 2 * qk_dim] = 2e-4
        qkv_edge[:, 2 * qk_dim :] = 0.5
        z_edge = torch.full((seq, d_inner), 0.5, dtype=torch_dtype, device="cuda")
        a_edge = torch.zeros((seq, H), dtype=torch_dtype, device="cuda")
        beta_hi = 9.0 if precision == "fp16" else 6.25
        b_edge = torch.full((seq, H), beta_hi, dtype=torch_dtype, device="cuda")
        b_edge[:, : H // 2] = 0.0
        cs_edge = torch.zeros((conv_dim, d_conv), dtype=torch_dtype, device="cuda")
        ssm_edge = torch.full((H, D, D), 0.1, dtype=torch.float32, device="cuda")

        assert ctx.set_optimization_profile_async(
            prof_idx, torch.cuda.current_stream().cuda_stream
        )
        torch.cuda.synchronize()
        assert ctx.active_optimization_profile == prof_idx
        ctx.set_input_shape("qkv", (seq, conv_dim))
        ctx.set_input_shape("z", (seq, d_inner))
        ctx.set_input_shape("a", (seq, H))
        ctx.set_input_shape("b", (seq, H))
        y_edge = torch.empty((seq, d_inner), dtype=torch_dtype, device="cuda")
        pc_edge = torch.empty((conv_dim, d_conv), dtype=torch_dtype, device="cuda")
        ps_edge = torch.empty((H, D, D), dtype=torch.float32, device="cuda")
        for name, tensor in {
            "qkv": qkv_edge, "z": z_edge, "a": a_edge, "b": b_edge,
            "conv_state": cs_edge, "conv_w": conv_w_id, "conv_b": conv_b_zero,
            "A": A, "dt_bias": dt_b, "norm_w": norm_w, "ssm_state": ssm_edge,
            "out": y_edge, "present_conv": pc_edge, "present_ssm": ps_edge,
        }.items():
            ctx.set_tensor_address(name, tensor.data_ptr())
        assert ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        ref_y, ref_pc, ref_ps = _reference_gdn_forward(
            qkv_edge, z_edge, a_edge, b_edge, cs_edge, conv_w_id, conv_b_zero,
            A, dt_b, norm_w, ssm_edge, H, NKV, D,
        )
        edge_tol = 2e-3 if precision == "fp16" else 1e-2
        assert torch.allclose(y_edge.float(), ref_y, atol=edge_tol, rtol=edge_tol)
        assert torch.allclose(pc_edge.float(), ref_pc, atol=0.0, rtol=0.0)
        assert torch.allclose(ps_edge, ref_ps, atol=edge_tol, rtol=edge_tol)

        # Explicitly isolate ActT beta rounding (b=9.0 in FP16 -> 1.0, b=6.25 in BF16 -> 1.0)
        # with unit Q/K and large V so unrounded FP32 sigmoid(b) would exceed tolerance.
        qkv_beta = torch.zeros((seq, conv_dim), dtype=torch_dtype, device="cuda")
        qkv_beta[:, : 2 * qk_dim] = 1.0
        qkv_beta[:, 2 * qk_dim :] = 100.0
        b_only = torch.full((seq, H), beta_hi, dtype=torch_dtype, device="cuda")
        ssm_zero_b = torch.zeros((H, D, D), dtype=torch.float32, device="cuda")
        y_b = torch.empty((seq, d_inner), dtype=torch_dtype, device="cuda")
        ps_b = torch.empty((H, D, D), dtype=torch.float32, device="cuda")
        for name, tensor in {
            "qkv": qkv_beta, "z": z_edge, "a": a_edge, "b": b_only,
            "conv_state": cs_edge, "conv_w": conv_w_id, "conv_b": conv_b_zero,
            "A": A, "dt_bias": dt_b, "norm_w": norm_w, "ssm_state": ssm_zero_b,
            "out": y_b, "present_conv": pc_edge, "present_ssm": ps_b,
        }.items():
            ctx.set_tensor_address(name, tensor.data_ptr())
        assert ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        _, _, ref_ps_b = _reference_gdn_forward(
            qkv_beta, z_edge, a_edge, b_only, cs_edge, conv_w_id, conv_b_zero,
            A, dt_b, norm_w, ssm_zero_b, H, NKV, D,
        )
        assert torch.allclose(ps_b, ref_ps_b, atol=5e-3, rtol=5e-4)

    # Mixed-magnitude decay within a 32-token chunk must not lose precision to FP32 prefix
    # subtraction cancellation.
    conv_w_id = torch.zeros((conv_dim, d_conv), dtype=torch_dtype, device="cuda")
    conv_w_id[:, -1] = 1.0
    conv_b_zero = torch.zeros((conv_dim,), dtype=torch_dtype, device="cuda")
    qkv_dec = torch.zeros((32, conv_dim), dtype=torch_dtype, device="cuda")
    qkv_dec[0, NKV * D :] = 1.0
    z_dec = torch.ones((32, d_inner), dtype=torch_dtype, device="cuda")
    a_dec = torch.full((32, H), -12.0, dtype=torch_dtype, device="cuda")
    a_dec[0, :] = 128.0
    b_dec = torch.zeros((32, H), dtype=torch_dtype, device="cuda")
    A_dec = torch.full((H,), -128.0, dtype=torch.float32, device="cuda")
    dt_zero = torch.zeros((H,), dtype=torch.float32, device="cuda")
    nw_one = torch.ones((d_inner,), dtype=torch.float32, device="cuda")
    cs_zero = torch.zeros((conv_dim, d_conv), dtype=torch_dtype, device="cuda")
    ssm_zero = torch.zeros((H, D, D), dtype=torch.float32, device="cuda")

    assert ctx.set_optimization_profile_async(0, torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    ctx.set_input_shape("qkv", (32, conv_dim))
    ctx.set_input_shape("z", (32, d_inner))
    ctx.set_input_shape("a", (32, H))
    ctx.set_input_shape("b", (32, H))
    y_dec = torch.empty((32, d_inner), dtype=torch_dtype, device="cuda")
    pc_dec = torch.empty((conv_dim, d_conv), dtype=torch_dtype, device="cuda")
    ps_dec = torch.empty((H, D, D), dtype=torch.float32, device="cuda")
    for name, tensor in {
        "qkv": qkv_dec, "z": z_dec, "a": a_dec, "b": b_dec,
        "conv_state": cs_zero, "conv_w": conv_w_id, "conv_b": conv_b_zero,
        "A": A_dec, "dt_bias": dt_zero, "norm_w": nw_one, "ssm_state": ssm_zero,
        "out": y_dec, "present_conv": pc_dec, "present_ssm": ps_dec,
    }.items():
        ctx.set_tensor_address(name, tensor.data_ptr())
    assert ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    _, _, ref_ps_dec = _reference_gdn_forward(
        qkv_dec, z_dec, a_dec, b_dec, cs_zero, conv_w_id, conv_b_zero,
        A_dec, dt_zero, nw_one, ssm_zero, H, NKV, D,
    )
    assert torch.allclose(ps_dec, ref_ps_dec, atol=1e-4, rtol=1e-3)


@pytest.mark.gpu
@pytest.mark.parametrize("precision", ["fp16", "bf16"])
def test_dynamic_dual_profile_tiny_model_media_parity(precision: str) -> None:
    torch = pytest.importorskip("torch")
    trt = pytest.importorskip("tensorrt")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from families.qwen3_8.native_kernels import gdn_kernels_available

    if not gdn_kernels_available():
        pytest.skip("Qwen3.8 TVM-FFI BYOK GDN kernel library not built")

    cfg = _tiny_config(with_vision=True)
    weights = _tiny_weights(cfg)
    builder = model.Qwen38Model()
    max_cache = 64
    chunk_len = 32

    single_plan = builder.build_engine(
        cfg, weights, max_cache, precision="fp32", media_inputs=True
    )
    dual_plan = builder.build_engine_prefill(
        cfg, weights, max_cache, chunk_len, precision=precision,
        dynamic=True, opt_len=16, native_kv=True, decode_profile=True, media_inputs=True,
    )
    assert single_plan is not None and dual_plan is not None

    torch_dtype = torch.float16 if precision == "fp16" else torch.bfloat16
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    single_eng = runtime.deserialize_cuda_engine(bytes(single_plan))
    dual_eng = runtime.deserialize_cuda_engine(bytes(dual_plan))
    single_ctx = single_eng.create_execution_context()
    dual_ctx = dual_eng.create_execution_context()

    prompt_tokens = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
    decode_tokens = [111, 122, 133]
    gen = torch.Generator(device="cuda").manual_seed(123)
    visual_rows = (torch.randn(len(prompt_tokens), 128, generator=gen, device="cuda") * 0.2).to(
        torch_dtype
    )
    use_visual = [0, 0, 1, 1, 1, 1, 0, 0, 0, 0]
    mrope_pos = [
        [0, 0, 0], [1, 1, 1],
        [2, 2, 2], [2, 2, 3], [2, 3, 2], [2, 3, 3],
        [4, 4, 4], [5, 5, 5], [6, 6, 6], [7, 7, 7],
    ]
    decode_pos0 = 8

    # Run reference single-token FP32 media engine step-by-step
    conv_s = [torch.zeros((256, 4), dtype=torch.float32, device="cuda") for _ in range(3)]
    ssm_s = [torch.zeros((4, 32, 32), dtype=torch.float32, device="cuda") for _ in range(3)]
    ck_s = torch.zeros((max_cache, 64), dtype=torch.float32, device="cuda")
    cv_s = torch.zeros((max_cache, 64), dtype=torch.float32, device="cuda")
    mask_s = torch.full((1, max_cache + 1), -1e4, dtype=torch.float32, device="cuda")

    def run_single(pos, tok, vis_row, is_vis, offsets):
        mask_s.fill_(-1e4)
        if pos > 0:
            mask_s[0, :pos] = 0.0
        mask_s[0, max_cache] = 0.0
        tok_t = torch.tensor([tok], dtype=torch.int32, device="cuda")
        pos_t = torch.tensor([pos], dtype=torch.int32, device="cuda")
        uv_t = torch.tensor([[is_vis]], dtype=torch.int32, device="cuda")
        off_t = torch.tensor(offsets, dtype=torch.int32, device="cuda")
        logits = torch.empty((1, 256), dtype=torch.float32, device="cuda")
        pk = torch.empty((1, 64), dtype=torch.float32, device="cuda")
        pv = torch.empty((1, 64), dtype=torch.float32, device="cuda")
        pconv = [torch.empty_like(c) for c in conv_s]
        pssm = [torch.empty_like(s) for s in ssm_s]
        hidden = torch.empty((1, 128), dtype=torch.float32, device="cuda")
        bindings = {
            "token_id": tok_t, "position_id": pos_t, "attention_mask": mask_s,
            "visual_embedding": vis_row.float().unsqueeze(0), "use_visual_embedding": uv_t,
            "rotary_position_offsets": off_t, "cache_k_0": ck_s, "cache_v_0": cv_s,
            "present_k_0": pk, "present_v_0": pv, "logits": logits, "hidden_state": hidden,
        }
        for i in range(3):
            bindings[f"conv_state_{i}"] = conv_s[i]
            bindings[f"ssm_state_{i}"] = ssm_s[i]
            bindings[f"present_conv_{i}"] = pconv[i]
            bindings[f"present_ssm_{i}"] = pssm[i]
        for k, v in bindings.items():
            if k in [single_eng.get_tensor_name(j) for j in range(single_eng.num_io_tensors)]:
                single_ctx.set_tensor_address(k, v.data_ptr())
        assert single_ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        ck_s[pos : pos + 1].copy_(pk)
        cv_s[pos : pos + 1].copy_(pv)
        for i in range(3):
            conv_s[i].copy_(pconv[i])
            ssm_s[i].copy_(pssm[i])
        return logits.clone()

    for idx, tok in enumerate(prompt_tokens):
        offs = [mrope_pos[idx][a] - idx for a in range(3)]
        ref_prompt_logits = run_single(idx, tok, visual_rows[idx], use_visual[idx], offs)
    ref_decode_logits = []
    zero_row = torch.zeros(128, dtype=torch_dtype, device="cuda")
    for step, tok in enumerate(decode_tokens):
        pos = len(prompt_tokens) + step
        delta = decode_pos0 - len(prompt_tokens)
        ref_decode_logits.append(run_single(pos, tok, zero_row, 0, [delta, delta, delta]))

    # Run dual-profile dynamic BYOK engine: profile 0 for T=10 prompt, profile 1 for T=1 decode
    conv_d = [torch.zeros((256, 4), dtype=torch.float32, device="cuda") for _ in range(3)]
    ssm_d = [torch.zeros((4, 32, 32), dtype=torch.float32, device="cuda") for _ in range(3)]
    ck_d = torch.zeros((1, 2, max_cache + chunk_len, 32), dtype=torch_dtype, device="cuda")
    cv_d = torch.zeros((1, 2, max_cache + chunk_len, 32), dtype=torch_dtype, device="cuda")

    def run_dual(profile_idx, pos0, toks, vis_mat, uv_col, off_mat):
        assert dual_ctx.set_optimization_profile_async(
            profile_idx, torch.cuda.current_stream().cuda_stream
        )
        torch.cuda.synchronize()
        assert dual_ctx.active_optimization_profile == profile_idx
        rows = len(toks)
        tok_t = torch.tensor(toks, dtype=torch.int32, device="cuda")
        pos_t = torch.arange(pos0, pos0 + rows, dtype=torch.int32, device="cuda")
        vlen_t = torch.tensor([rows], dtype=torch.int32, device="cuda")
        widx_t = torch.tensor([pos0], dtype=torch.int32, device="cuda")
        kvlen_t = torch.tensor([pos0 + rows], dtype=torch.int32, device="cuda")
        dual_ctx.set_input_shape("token_ids", (rows,))
        dual_ctx.set_input_shape("position_id", (rows,))
        dual_ctx.set_input_shape("visual_embedding", (rows, 128))
        dual_ctx.set_input_shape("use_visual_embedding", (rows, 1))
        dual_ctx.set_input_shape("rotary_position_offsets", (rows, 3))
        logits = torch.empty((1, 256), dtype=torch.float32, device="cuda")
        hidden = torch.empty((rows, 128), dtype=torch.float32, device="cuda")
        pconv = [torch.empty_like(c) for c in conv_d]
        pssm = [torch.empty_like(s) for s in ssm_d]
        bindings = {
            "token_ids": tok_t, "position_id": pos_t, "valid_len": vlen_t,
            "cache_write_idx": widx_t, "kv_len": kvlen_t,
            "visual_embedding": vis_mat, "use_visual_embedding": uv_col,
            "rotary_position_offsets": off_mat,
            "cache_k_0": ck_d, "cache_v_0": cv_d, "cache_k_out_0": ck_d, "cache_v_out_0": cv_d,
            "logits": logits, "hidden_states": hidden,
        }
        for i in range(3):
            bindings[f"conv_state_{i}"] = conv_d[i]
            bindings[f"ssm_state_{i}"] = ssm_d[i]
            bindings[f"present_conv_{i}"] = pconv[i]
            bindings[f"present_ssm_{i}"] = pssm[i]
        for k, v in bindings.items():
            dual_ctx.set_tensor_address(k, v.data_ptr())
        assert dual_ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        for i in range(3):
            conv_d[i].copy_(pconv[i])
            ssm_d[i].copy_(pssm[i])
        return logits.clone()

    prompt_offs = torch.tensor(
        [[mrope_pos[i][a] - i for a in range(3)] for i in range(len(prompt_tokens))],
        dtype=torch.int32, device="cuda",
    )
    prompt_uv = torch.tensor([[v] for v in use_visual], dtype=torch.int32, device="cuda")
    dual_prompt_logits = run_dual(0, 0, prompt_tokens, visual_rows, prompt_uv, prompt_offs)

    atol = 1.5e-2 if precision == "fp16" else 8e-2
    assert torch.allclose(dual_prompt_logits, ref_prompt_logits, atol=atol, rtol=atol)
    assert (dual_prompt_logits - ref_prompt_logits).abs().mean().item() < (5e-3 if precision == "fp16" else 2e-2)
    assert int(dual_prompt_logits.argmax()) == int(ref_prompt_logits.argmax())

    for step, tok in enumerate(decode_tokens):
        pos = len(prompt_tokens) + step
        delta = decode_pos0 - len(prompt_tokens)
        dual_logits = run_dual(
            1, pos, [tok],
            zero_row.unsqueeze(0),
            torch.zeros((1, 1), dtype=torch.int32, device="cuda"),
            torch.tensor([[delta, delta, delta]], dtype=torch.int32, device="cuda"),
        )
        assert torch.allclose(dual_logits, ref_decode_logits[step], atol=atol, rtol=atol)
        assert (dual_logits - ref_decode_logits[step]).abs().mean().item() < (5e-3 if precision == "fp16" else 2e-2)
        assert int(dual_logits.argmax()) == int(ref_decode_logits[step].argmax())


def test_native_kernels_cli_prefix_and_auto_fallback_vs_dynamic_error(
    tmp_path, monkeypatch
) -> None:
    from pathlib import Path
    from types import SimpleNamespace

    from families.qwen3_8 import native_kernels

    prefix = tmp_path / "opt_trtmc"
    bin_dir = prefix / "bin"
    lib_dir = prefix / "lib"
    bin_dir.mkdir(parents=True)
    lib_dir.mkdir(parents=True)
    cli = bin_dir / "trtmc"
    cli.write_text("", encoding="utf-8")
    family_lib = lib_dir / "libtrtmc_model_qwen3_8.so"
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

    # Bridge load/registration failure -> availability reason: auto falls back, dynamic raises.
    monkeypatch.setattr(native_kernels, "_resolve_libraries", lambda: (family_lib, bridge_lib))

    def _cdll_init_error(path, mode=None):
        if Path(path) == bridge_lib:
            return SimpleNamespace(
                trtmc_load_byok_kernel=object(),
                TVMFFIEnvGetStream=object(),
                TVMFFIErrorSetRaisedFromCStr=object(),
            )
        return SimpleNamespace(
            trtmc_qwen3_8_has_gdn_kernels=lambda: 1,
            trtmc_qwen3_8_initialize_gdn_kernels=lambda: b"bridge registration failed",
            trtmc_qwen3_8_gdn_workspace_bytes=object(),
            __tvm_ffi_qwen3_8_gdn_forward=object(),
        )

    native_kernels._libraries.cache_clear()
    monkeypatch.setattr(native_kernels.ctypes, "CDLL", _cdll_init_error)
    reason = native_kernels.gdn_kernels_unavailable_reason()
    assert reason == "bridge registration failed"

    use_dynamic, static_reason = model._choose_prefill_engine(
        "auto",
        precision="fp16",
        mtp=False,
        prefill_chunk_len=128,
        plugin_unavailable=native_kernels.gdn_kernels_unavailable_reason,
    )
    assert use_dynamic is False
    assert static_reason == "bridge registration failed"

    with pytest.raises(ValueError, match="bridge registration failed"):
        model._choose_prefill_engine(
            "dynamic",
            precision="fp16",
            mtp=False,
            prefill_chunk_len=128,
            plugin_unavailable=native_kernels.gdn_kernels_unavailable_reason,
        )
    native_kernels._libraries.cache_clear()

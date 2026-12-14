# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GPU/TensorRT precision tests for Kandinsky 6 (each paired with a negative control)."""

from __future__ import annotations

import io
import math
from typing import Any

import numpy as np
import pytest

from tools.variant_coverage import covers_variant

pytestmark = [pytest.mark.gpu, pytest.mark.trt]


class _DictStore:
    def __init__(self, arrays: dict[str, np.ndarray]) -> None:
        self.arrays = {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in arrays.items()}
        self.headers = {k: ("mem", "F32", v.shape) for k, v in self.arrays.items()}

    def read_f32(self, name: str) -> np.ndarray:
        return self.arrays[name]


def _run_trt_graph(graph, inputs: dict[str, Any], outputs: dict[str, tuple[tuple[int, ...], Any]]):
    import tensorrt as trt
    import torch

    buf = io.BytesIO()
    graph.save(buf)
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    engine = runtime.deserialize_cuda_engine(buf.getvalue())
    assert engine is not None
    ctx = engine.create_execution_context()
    out_tensors = {
        name: torch.empty(shape, dtype=dtype, device="cuda")
        for name, (shape, dtype) in outputs.items()
    }
    dtype_map = {
        torch.float32: trt.float32,
        torch.bfloat16: trt.bfloat16,
        torch.float16: trt.float16,
        torch.int32: trt.int32,
    }
    producer_stream = torch.cuda.current_stream()
    stream = torch.cuda.Stream()
    stream.wait_stream(producer_stream)
    try:
        with torch.cuda.stream(stream):
            for name, tensor in inputs.items():
                assert engine.get_tensor_dtype(name) == dtype_map[tensor.dtype]
                if -1 in engine.get_tensor_shape(name):
                    assert ctx.set_input_shape(name, tuple(tensor.shape))
                else:
                    assert tuple(engine.get_tensor_shape(name)) == tuple(tensor.shape)
                assert ctx.set_tensor_address(name, tensor.data_ptr())
            for name, tensor in out_tensors.items():
                assert engine.get_tensor_dtype(name) == dtype_map[tensor.dtype]
                assert tuple(ctx.get_tensor_shape(name)) == tuple(tensor.shape)
                assert ctx.set_tensor_address(name, tensor.data_ptr())
            assert ctx.execute_async_v3(stream.cuda_stream)
    finally:
        stream.synchronize()
    return out_tensors


@covers_variant(precision="bf16")
def test_k6_qk_rmsnorm_uses_fp32_eps_and_rejects_bf16_eps() -> None:
    """`torch.nn.RMSNorm(64)` (`eps=None`) uses float32 machine epsilon even on BF16 inputs;
    using bfloat16 epsilon (`2^-7 = 0.0078125`) crushes small Q/K activations."""
    import tensorrt as trt
    import torch

    from families.kandinsky6.graph import Graph
    from families.kandinsky6.transformer_builder import _F32_RMS_EPS

    w_t_bf16 = torch.linspace(0.8, 1.2, 64, dtype=torch.bfloat16)
    w = w_t_bf16.float().numpy()
    store = _DictStore({"q_norm.weight": w})
    logger = trt.Logger(trt.Logger.WARNING)

    g = Graph(store, logger, opt_level=1)
    x_in = g.add_input("x", trt.bfloat16, (1, 4, 2, 64))
    g.mark_output(g.rms_norm(x_in, "q_norm.weight", _F32_RMS_EPS, out_dtype=trt.bfloat16), "good")
    # Negative control: bfloat16 machine epsilon (0.0078125) fails on 1e-3 inputs.
    g.mark_output(
        g.rms_norm(x_in, "q_norm.weight", float(2**-7), out_dtype=trt.bfloat16), "bad_bf16_eps"
    )

    x_cuda = torch.full((1, 4, 2, 64), 1e-3, device="cuda", dtype=torch.bfloat16)
    ref_mod = torch.nn.RMSNorm(64, dtype=torch.bfloat16, device="cuda")
    with torch.no_grad():
        ref_mod.weight.copy_(w_t_bf16.cuda())
        expected = ref_mod(x_cuda)

    outs = _run_trt_graph(
        g,
        {"x": x_cuda},
        {"good": ((1, 4, 2, 64), torch.bfloat16), "bad_bf16_eps": ((1, 4, 2, 64), torch.bfloat16)},
    )
    assert torch.equal(outs["good"], expected)
    assert (outs["bad_bf16_eps"].float() - expected.float()).abs().max().item() > 0.8


@covers_variant(precision="bf16")
def test_k6_interleaved_2x2_rope_fp32_vs_split_half_control() -> None:
    """Kandinsky 6 RoPE rotates adjacent `(2k, 2k+1)` pairs in FP32 (`apply_rotary`),
    whereas Qwen2.5-VL rotates `(k, k + D/2)` halves; mixing them up fails."""
    import tensorrt as trt
    import torch

    from families.kandinsky6.graph import Graph

    logger = trt.Logger(trt.Logger.WARNING)
    g = Graph(None, logger, opt_level=1)
    x_in = g.add_input(
        "x", trt.bfloat16, (1, -1, 4, 64), bounds=((1, 2, 4, 64), (1, 5, 4, 64), (1, 8, 4, 64))
    )
    cos_in = g.add_input(
        "cos", trt.float32, (1, -1, 1, 32), bounds=((1, 2, 1, 32), (1, 5, 1, 32), (1, 8, 1, 32))
    )
    sin_in = g.add_input(
        "sin", trt.float32, (1, -1, 1, 32), bounds=((1, 2, 1, 32), (1, 5, 1, 32), (1, 8, 1, 32))
    )
    g.mark_output(g.rope_interleaved_2x2(x_in, cos_in, sin_in), "out")

    gen = torch.Generator("cpu").manual_seed(7)
    x_cpu = torch.randn((1, 5, 4, 64), generator=gen, dtype=torch.bfloat16)
    ang = torch.randn((1, 5, 1, 32), generator=gen, dtype=torch.float32)
    cos_t, sin_t = torch.cos(ang), torch.sin(ang)

    # Official `apply_rotary` from diffusers transformer_kandinsky6.py
    rope_mat = torch.stack([cos_t, -sin_t, sin_t, cos_t], dim=-1).view(1, 5, 1, 32, 2, 2)
    expected = (
        (rope_mat * x_cpu.reshape(1, 5, 4, 32, 1, 2).float())
        .sum(dim=-1)
        .reshape(1, 5, 4, 64)
        .to(torch.bfloat16)
        .cuda()
    )

    # Negative control: split-half RoPE on the same angles produces completely different values
    cos_full = torch.cat([cos_t, cos_t], dim=-1)
    sin_full = torch.cat([sin_t, sin_t], dim=-1)
    x1, x2 = x_cpu.float().chunk(2, dim=-1)
    wrong_split_half = (
        (x_cpu.float() * cos_full + torch.cat([-x2, x1], dim=-1) * sin_full)
        .to(torch.bfloat16)
        .cuda()
    )

    outs = _run_trt_graph(
        g,
        {"x": x_cpu.cuda(), "cos": cos_t.cuda(), "sin": sin_t.cuda()},
        {"out": ((1, 5, 4, 64), torch.bfloat16)},
    )
    assert torch.allclose(outs["out"].float(), expected.float(), atol=1e-2, rtol=0)
    assert (wrong_split_half.float() - expected.float()).abs().max().item() > 0.5


@covers_variant(precision="bf16")
def test_wide_head_sdpa_explicit_fp32_avoids_low_precision_accumulation_overflow() -> None:
    """`HunyuanVideoMidBlock3D` (`head_dim=512`) and `MMAudioAttnBlock1D` (`head_dim=2048`)
    exceed FlashAttention's `head_dim<=256` limit; explicit FP32 matmul-softmax-matmul prevents
    FP16 dot-product overflow (>65504) that turns naive FP16 accumulation into NaN."""
    import tensorrt as trt
    import torch

    from families.kandinsky6.graph import Graph

    head_dim = 512
    t_frames = 2
    hw = 64
    seq = t_frames * hw
    scale = float(head_dim**-0.5)
    logger = trt.Logger(trt.Logger.WARNING)
    g = Graph(None, logger, opt_level=1)
    q = g.add_input("q", trt.float32, (1, 1, seq, head_dim))
    k = g.add_input("k", trt.float32, (1, 1, seq, head_dim))
    v = g.add_input("v", trt.float32, (1, 1, seq, head_dim))

    frame_idx = np.repeat(np.arange(t_frames, dtype=np.int32), hw)
    mask_np = np.where(frame_idx[None, :] <= frame_idx[:, None], 0.0, -1.0e9).astype(np.float32)
    mask = g.const(mask_np.reshape(1, 1, seq, seq), trt.float32)
    g.mark_output(g.sdpa_explicit_fp32(q, k, v, mask=mask, out_dtype=trt.float32), "fp32_out")

    # Negative control keeping Q/K/V FP32 inputs, `head_dim**-0.5` scaling, `mask_attention_scores`,
    # and the value path fixed while storing attention scores in FP16: with `60.0` per channel,
    # `512 * (60 / sqrt(512)) * 60 = 81,458 > 65,504` overflows FP16 score storage to +Inf,
    # producing NaN after softmax (`Inf - Inf`)!
    qf_ctrl = g.mul(g.cast(q, trt.float32), scale, out_dtype=trt.float32)
    scores_f32_ctrl = g.matmul(qf_ctrl, g.cast(k, trt.float32), transpose_b=True)
    bad_scores = g.mask_attention_scores(
        g.cast(g.cast(scores_f32_ctrl, trt.float16), trt.float32), mask
    )
    bad_sm = g.net.add_softmax(bad_scores)
    bad_sm.axes = 1 << 3
    bad_ctx = g.matmul(bad_sm.get_output(0), g.cast(v, trt.float32), transpose_b=False)
    g.mark_output(bad_ctx, "bad_fp16_out")

    gen = torch.Generator("cpu").manual_seed(11)
    q_t = (torch.randn((1, 1, seq, head_dim), generator=gen) + 60.0).cuda()
    k_t = (torch.randn((1, 1, seq, head_dim), generator=gen) + 60.0).cuda()
    v_t = torch.randn((1, 1, seq, head_dim), generator=gen).cuda()
    mask_t = torch.from_numpy(mask_np.reshape(1, 1, seq, seq)).cuda()

    expected = torch.nn.functional.scaled_dot_product_attention(q_t, k_t, v_t, attn_mask=mask_t)
    outs = _run_trt_graph(
        g,
        {"q": q_t, "k": k_t, "v": v_t},
        {
            "fp32_out": ((1, 1, seq, head_dim), torch.float32),
            "bad_fp16_out": ((1, 1, seq, head_dim), torch.float32),
        },
    )
    assert torch.isfinite(outs["fp32_out"]).all()
    assert torch.allclose(outs["fp32_out"], expected, atol=1e-4, rtol=1e-4)
    assert not torch.isfinite(outs["bad_fp16_out"]).all()

    # Exercise `_mid_block_3d`'s broadcast 6D causal mask at production width (ch=512) and CI
    # 5-frame tile geometry (5 * 36 * 64 = 11,520 keys), plus a non-causal leak control!
    from families.kandinsky6.checkpoint import VideoVaeConfig
    from families.kandinsky6.vae_builder import _mid_block_3d

    rng = np.random.default_rng(31)
    ch = 512
    groups = 32
    vae_cfg = VideoVaeConfig(
        in_channels=3,
        out_channels=3,
        latent_channels=16,
        block_out_channels=(512, 512, 512),
        layers_per_block=1,
        norm_num_groups=groups,
        scaling_factor=0.5,
        spatial_compression_ratio=8,
        temporal_compression_ratio=4,
        mid_block_add_attention=True,
    )
    weights: dict[str, np.ndarray] = {}
    for rn in ("mid.resnets.0", "mid.resnets.1"):
        for nm in ("norm1", "norm2"):
            weights[f"{rn}.{nm}.weight"] = np.ones((ch,), dtype=np.float32)
            weights[f"{rn}.{nm}.bias"] = np.zeros((ch,), dtype=np.float32)
        for cv in ("conv1", "conv2"):
            weights[f"{rn}.{cv}.conv.weight"] = np.zeros((ch, ch, 3, 3, 3), dtype=np.float32)
            weights[f"{rn}.{cv}.conv.bias"] = np.zeros((ch,), dtype=np.float32)
    weights["mid.attentions.0.group_norm.weight"] = np.ones((ch,), dtype=np.float32)
    weights["mid.attentions.0.group_norm.bias"] = np.zeros((ch,), dtype=np.float32)
    for proj in ("to_q", "to_k", "to_v", "to_out.0"):
        weights[f"mid.attentions.0.{proj}.weight"] = (
            rng.standard_normal((ch, ch)).astype(np.float32) * 0.05
        )
        weights[f"mid.attentions.0.{proj}.bias"] = np.zeros((ch,), dtype=np.float32)

    g_mid = Graph(_DictStore(weights), logger, opt_level=1)
    x_mid_in = g_mid.add_input("x", trt.float32, (1, ch, 5, 36, 64))
    g_mid.mark_output(_mid_block_3d(g_mid, x_mid_in, "mid", vae_cfg), "y")
    x_mid_t = torch.randn((1, ch, 5, 36, 64), generator=gen, dtype=torch.float32).cuda()
    mid_out = _run_trt_graph(g_mid, {"x": x_mid_t}, {"y": ((1, ch, 5, 36, 64), torch.float32)})["y"]

    # Independent frame-causal PyTorch reference + unmasked leak control
    hw_tile = 36 * 64
    gn = torch.nn.functional.group_norm(x_mid_t.flatten(2), groups).permute(0, 2, 1)
    wq = torch.from_numpy(weights["mid.attentions.0.to_q.weight"]).cuda()
    wk = torch.from_numpy(weights["mid.attentions.0.to_k.weight"]).cuda()
    wv = torch.from_numpy(weights["mid.attentions.0.to_v.weight"]).cuda()
    wo = torch.from_numpy(weights["mid.attentions.0.to_out.0.weight"]).cuda()
    qq = (gn @ wq.T).unsqueeze(1)
    kk = (gn @ wk.T).unsqueeze(1)
    vv = (gn @ wv.T).unsqueeze(1)
    f5 = torch.arange(5, device="cuda").repeat_interleave(hw_tile)
    m5 = torch.where(f5[None, :] <= f5[:, None], 0.0, -float("inf")).reshape(
        1, 1, 5 * hw_tile, 5 * hw_tile
    )
    attn_ref = (
        torch.nn.functional.scaled_dot_product_attention(qq, kk, vv, attn_mask=m5).squeeze(1) @ wo.T
    )
    ref_mid_out = x_mid_t + attn_ref.reshape(1, 5, 36, 64, ch).permute(0, 4, 1, 2, 3)
    unmasked_attn = torch.nn.functional.scaled_dot_product_attention(qq, kk, vv).squeeze(1) @ wo.T
    unmasked_out = x_mid_t + unmasked_attn.reshape(1, 5, 36, 64, ch).permute(0, 4, 1, 2, 3)
    assert torch.allclose(mid_out, ref_mid_out, atol=1e-4, rtol=1e-4)
    assert (mid_out[:, :, 0] - unmasked_out[:, :, 0]).abs().max().item() > 1e-2


@covers_variant(precision="bf16")
def test_vocoder_snakebeta_and_mmaudio_normalize_fp32_stability() -> None:
    """`MMAudioSnakeBeta` (`1 / (exp(beta) + 1e-9)`) on strongly negative `beta = -18.0`
    stays finite in FP32 whereas FP16 `exp(-18) + 1e-9` underflows to `0` (`1/0 = Inf`)."""
    import tensorrt as trt
    import torch

    from families.kandinsky6.audio_builder import _mp_normalize, _vocoder_snake_activation
    from families.kandinsky6.graph import Graph

    # Kaiser-sinc identity-like normalized 12-tap filter
    sinc_filt = np.zeros((1, 1, 12), dtype=np.float32)
    sinc_filt[0, 0, 5:7] = 0.5
    store = _DictStore(
        {
            "act.act.alpha": np.array([0.5, -0.3], dtype=np.float32),
            "act.act.beta": np.array([-18.0, 0.2], dtype=np.float32),
            "act.upsample.filter": sinc_filt,
            "act.downsample.lowpass.filter": sinc_filt,
        }
    )
    logger = trt.Logger(trt.Logger.WARNING)
    g = Graph(store, logger, opt_level=1)
    x = g.add_input("x", trt.float32, (1, 2, 1, 32))
    g.mark_output(_vocoder_snake_activation(g, x, "act"), "snake_out")
    g.mark_output(_mp_normalize(g, x, axis=1), "norm_out")

    # Negative control: FP16 `1 / (exp(-18) + 0)` overflows to Inf/NaN
    beta16 = g.const(np.array([-18.0, 0.2], dtype=np.float32).reshape(1, 2, 1, 1), trt.float16)
    exp16 = g.net.add_unary(beta16, trt.UnaryOperation.EXP).get_output(0)
    eps16 = g.const(np.full((1, 2, 1, 1), 1e-9, dtype=np.float32), trt.float16)
    inv16 = g.net.add_unary(
        g.net.add_elementwise(exp16, eps16, trt.ElementWiseOperation.SUM).get_output(0),
        trt.UnaryOperation.RECIP,
    ).get_output(0)
    g.mark_output(g.cast(inv16, trt.float32), "bad_fp16_inv")

    x_t = (torch.sin(torch.linspace(-1.0, 1.0, 64)).reshape(1, 2, 1, 32) * 0.01).cuda()
    outs = _run_trt_graph(
        g,
        {"x": x_t},
        {
            "snake_out": ((1, 2, 1, 32), torch.float32),
            "norm_out": ((1, 2, 1, 32), torch.float32),
            "bad_fp16_inv": ((1, 2, 1, 1), torch.float32),
        },
    )
    assert torch.isfinite(outs["snake_out"]).all()
    assert torch.isfinite(outs["norm_out"]).all()
    # Independent PyTorch FP64/FP32 reference for 2x Kaiser-sinc upsample -> SnakeBeta -> downsample
    filt_t = torch.from_numpy(sinc_filt).cuda().repeat(2, 1, 1)  # [2, 1, 12]
    x_1d = x_t.squeeze(2)  # [1, 2, 32]
    up_pad = torch.nn.functional.pad(x_1d, (5, 5), mode="replicate")
    up_raw = torch.nn.functional.conv_transpose1d(up_pad, filt_t, stride=2, groups=2) * 2.0
    up_1d = up_raw[:, :, 15 : up_raw.shape[-1] - 15]
    alpha_ref = (
        torch.tensor([0.5, -0.3], device="cuda", dtype=torch.float64).exp().float().view(1, 2, 1)
    )
    inv_beta_ref = (
        (1.0 / (torch.tensor([-18.0, 0.2], device="cuda", dtype=torch.float64).exp() + 1e-9))
        .float()
        .view(1, 2, 1)
    )
    act_1d = up_1d + inv_beta_ref * torch.sin(up_1d * alpha_ref).square()
    down_pad = torch.nn.functional.pad(act_1d, (5, 6), mode="replicate")
    snake_ref = torch.nn.functional.conv1d(down_pad, filt_t, stride=2, groups=2).unsqueeze(2)
    assert torch.allclose(outs["snake_out"], snake_ref, atol=1e-5)
    # Verify _mp_normalize matches official formula `x / (1e-4 + l2 / sqrt(C))`
    norm_ref = x_t / (1e-4 + torch.linalg.vector_norm(x_t, dim=1, keepdim=True) / math.sqrt(2.0))
    assert torch.allclose(outs["norm_out"], norm_ref, atol=1e-6)
    assert not torch.isfinite(outs["bad_fp16_inv"]).all()


@covers_variant(precision="bf16")
def test_qwen_rmsnorm_rounds_before_weight_and_causal_replicate_pad_matches_f_pad() -> None:
    """`Qwen2RMSNorm` casts FP32 normalized activations to BF16 BEFORE multiplying by BF16 weight
    (`round_before_weight=True`), and `Graph.pad_replicate_axis` matches `F.pad(..., mode='replicate')`
    unlike zero-fill padding (`SampleMode.FILL`)."""
    import tensorrt as trt
    import torch
    from transformers import Qwen2_5_VLConfig
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLTextModel

    from families.kandinsky6.graph import Graph

    rng = np.random.default_rng(19)
    w = rng.uniform(0.5, 2.5, size=(64,)).astype(np.float32)
    store = _DictStore({"norm.weight": w})
    logger = trt.Logger(trt.Logger.WARNING)
    g = Graph(store, logger, opt_level=1)

    q_in = g.add_input("q_x", trt.bfloat16, (1, 8, 64))
    g.mark_output(
        g.rms_norm(q_in, "norm.weight", 1e-6, round_before_weight=True, out_dtype=trt.bfloat16),
        "qwen_norm_exact",
    )
    g.mark_output(
        g.rms_norm(q_in, "norm.weight", 1e-6, round_before_weight=False, out_dtype=trt.bfloat16),
        "qwen_norm_unrounded_control",
    )

    x = g.add_input("x", trt.float32, (1, 2, 3, 4, 5))
    padded = g.pad_replicate_axis(x, 2, 2, 0)
    padded = g.pad_replicate_axis(padded, 3, 1, 1)
    padded = g.pad_replicate_axis(padded, 4, 1, 1)
    g.mark_output(padded, "good_pad")

    zero_slice = g.net.add_slice(x, (0, 0, -2, -1, -1), (1, 2, 5, 6, 7), (1, 1, 1, 1, 1))
    zero_slice.mode = trt.SampleMode.FILL
    g.mark_output(zero_slice.get_output(0), "bad_zero_pad")

    gen = torch.Generator("cpu").manual_seed(23)
    q_x_t = torch.randn((1, 8, 64), generator=gen, dtype=torch.bfloat16).cuda()
    q_cfg = Qwen2_5_VLConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        rms_norm_eps=1e-6,
        rope_scaling={"type": "mrope", "mrope_section": [2, 3, 3]},
    )
    ref_qnorm = Qwen2_5_VLTextModel(q_cfg.text_config).norm.to(device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        ref_qnorm.weight.copy_(torch.from_numpy(w).to(device="cuda", dtype=torch.bfloat16))
        expected_q = ref_qnorm(q_x_t)

    x_t = (torch.arange(1 * 2 * 3 * 4 * 5, dtype=torch.float32, device="cuda") + 1.0).reshape(
        1, 2, 3, 4, 5
    )
    expected_pad = torch.nn.functional.pad(x_t, (1, 1, 1, 1, 2, 0), mode="replicate")
    outs = _run_trt_graph(
        g,
        {"q_x": q_x_t, "x": x_t},
        {
            "qwen_norm_exact": ((1, 8, 64), torch.bfloat16),
            "qwen_norm_unrounded_control": ((1, 8, 64), torch.bfloat16),
            "good_pad": ((1, 2, 5, 6, 7), torch.float32),
            "bad_zero_pad": ((1, 2, 5, 6, 7), torch.float32),
        },
    )
    assert torch.equal(outs["qwen_norm_exact"], expected_q)
    assert not torch.equal(outs["qwen_norm_unrounded_control"], expected_q)
    assert torch.equal(outs["good_pad"], expected_pad)
    assert not torch.equal(outs["bad_zero_pad"], expected_pad)

    # Large BF16 row near 1e20: scale-guarded RMSNorm stays finite, whereas naive `x^2` overflows FP32 to 0!
    big_g = Graph(_DictStore({"big.weight": w}), logger, opt_level=1)
    big_in = big_g.add_input("big_x", trt.bfloat16, (1, 1, 64))
    big_g.mark_output(big_g.rms_norm(big_in, "big.weight", 1e-6, out_dtype=trt.float32), "big_ok")
    bf = big_g.cast(big_in, trt.float32)
    bsq = big_g.net.add_elementwise(bf, bf, trt.ElementWiseOperation.PROD).get_output(0)
    bmean = big_g.net.add_reduce(bsq, trt.ReduceOperation.AVG, 1 << 2, True).get_output(0)
    bdenom = big_g.net.add_unary(
        big_g.add(bmean, 1e-6, out_dtype=trt.float32), trt.UnaryOperation.SQRT
    ).get_output(0)
    big_g.mark_output(
        big_g.net.add_elementwise(bf, bdenom, trt.ElementWiseOperation.DIV).get_output(0),
        "big_naive",
    )
    big_x = (
        torch.linspace(0.5e20, 1.5e20, 64, device="cuda", dtype=torch.float32)
        .to(torch.bfloat16)
        .view(1, 1, 64)
    )
    big_outs = _run_trt_graph(
        big_g,
        {"big_x": big_x},
        {"big_ok": ((1, 1, 64), torch.float32), "big_naive": ((1, 1, 64), torch.float32)},
    )
    big_ref = (
        big_x.double()
        / torch.sqrt(big_x.double().square().mean(dim=-1, keepdim=True) + 1e-6)
        * torch.from_numpy(w).cuda().double()
    ).float()
    assert torch.allclose(big_outs["big_ok"], big_ref, rtol=1e-4, atol=1e-4)
    assert float(big_outs["big_naive"].abs().max().item()) == 0.0

    # Constant 1e20 BF16 row in LayerNorm and GroupNorm must evaluate to exact bias (never 0/0 NaN),
    # and `-FLT_MAX` select masking must zero out even 1e12 masked logits!
    const_store = _DictStore(
        {
            "ln.weight": np.ones(64, dtype=np.float32),
            "ln.bias": np.full(64, 0.25, dtype=np.float32),
            "gn.weight": np.ones(8, dtype=np.float32),
            "gn.bias": np.full(8, -0.5, dtype=np.float32),
        }
    )
    cg = Graph(const_store, logger, opt_level=1)
    cx = cg.add_input("cx", trt.bfloat16, (1, 1, 64))
    cgx = cg.add_input("cgx", trt.float32, (1, 8, 4))
    sc_in = cg.add_input("scores", trt.float32, (1, 1, 1, 2))
    mk_in = cg.add_input("mask", trt.float32, (1, 1, 1, 2))
    cg.mark_output(cg.layer_norm(cx, "ln", 1e-5, out_dtype=trt.float32), "ln_out")
    cg.mark_output(cg.group_norm_nd(cgx, "gn", 2, 1e-6, out_dtype=trt.float32), "gn_out")
    sm_sel = cg.net.add_softmax(cg.mask_attention_scores(sc_in, mk_in))
    sm_sel.axes = 1 << 3
    cg.mark_output(sm_sel.get_output(0), "masked_probs")
    c_outs = _run_trt_graph(
        cg,
        {
            "cx": torch.full((1, 1, 64), 1.0e20, device="cuda", dtype=torch.bfloat16),
            "cgx": torch.full((1, 8, 4), 1.0e20, device="cuda", dtype=torch.float32),
            "scores": torch.tensor([[[[1.0, 1.0e12]]]], device="cuda", dtype=torch.float32),
            "mask": torch.tensor([[[[0.0, -1.0e9]]]], device="cuda", dtype=torch.float32),
        },
        {
            "ln_out": ((1, 1, 64), torch.float32),
            "gn_out": ((1, 8, 4), torch.float32),
            "masked_probs": ((1, 1, 1, 2), torch.float32),
        },
    )
    assert torch.allclose(c_outs["ln_out"], torch.full((1, 1, 64), 0.25, device="cuda"), atol=1e-6)
    assert torch.allclose(c_outs["gn_out"], torch.full((1, 8, 4), -0.5, device="cuda"), atol=1e-6)
    assert torch.equal(
        c_outs["masked_probs"], torch.tensor([[[[1.0, 0.0]]]], device="cuda", dtype=torch.float32)
    )

    # `sdpa_explicit_fp32` guards masked and causal future value positions so `0 * Inf` never
    # poisons earlier queries, AND zeroes rows where all keys are masked!
    lg = Graph(_DictStore({}), logger, opt_level=1)
    lq = lg.add_input("lq", trt.float32, (1, 1, 3, 4))
    lk = lg.add_input("lk", trt.float32, (1, 1, 2, 4))
    lv = lg.add_input("lv", trt.float32, (1, 1, 2, 4))
    lm = lg.add_input("lm", trt.float32, (1, 1, 3, 2))
    lg.mark_output(lg.sdpa_explicit_fp32(lq, lk, lv, mask=lm, out_dtype=trt.float32), "sdpa_inf_v")
    v_with_inf = torch.tensor(
        [[[[2.0, 3.0, 4.0, 5.0], [float("inf"), float("inf"), float("inf"), float("inf")]]]],
        device="cuda",
        dtype=torch.float32,
    )
    l_outs = _run_trt_graph(
        lg,
        {
            "lq": torch.ones((1, 1, 3, 4), device="cuda", dtype=torch.float32),
            "lk": torch.ones((1, 1, 2, 4), device="cuda", dtype=torch.float32),
            "lv": v_with_inf,
            "lm": torch.tensor(
                [[[[0.0, -1.0e9], [0.0, 0.0], [-1.0e9, -1.0e9]]]],
                device="cuda",
                dtype=torch.float32,
            ),
        },
        {
            "sdpa_inf_v": ((1, 1, 3, 4), torch.float32),
        },
    )
    # Row 0 masks future key 1 (+Inf) -> exact [2,3,4,5]; Row 1 sees +Inf -> NaN; Row 2 all-masked -> 0!
    assert torch.allclose(
        l_outs["sdpa_inf_v"][:, :, 0, :],
        torch.tensor([[[2.0, 3.0, 4.0, 5.0]]], device="cuda", dtype=torch.float32),
    )
    assert torch.isnan(l_outs["sdpa_inf_v"][:, :, 1, :]).all()
    assert torch.equal(
        l_outs["sdpa_inf_v"][:, :, 2, :],
        torch.zeros((1, 1, 4), device="cuda", dtype=torch.float32),
    )

    # 3D VAE GroupNorm hierarchical axis-by-axis reduction over `(1, 64, 5, 36, 64)` (368,640 elems/group)
    # must stay bit-exact across repeated executions in the SAME execution context (`diff == 0.0`)
    # and match `F.group_norm` within 1e-5!
    gn3d_w = np.linspace(0.7, 1.3, 64, dtype=np.float32)
    gn3d_b = np.linspace(-0.1, 0.1, 64, dtype=np.float32)
    gn3d_g = Graph(_DictStore({"gn3d.weight": gn3d_w, "gn3d.bias": gn3d_b}), logger, opt_level=2)
    gn3d_in = gn3d_g.add_input("x3d", trt.float32, (1, 64, 5, 36, 64))
    gn3d_g.mark_output(gn3d_g.group_norm_nd(gn3d_in, "gn3d", 4, 1e-6, out_dtype=trt.float32), "y3d")
    x3d_t = torch.randn((1, 64, 5, 36, 64), device="cuda", dtype=torch.float32)
    ref_3d = torch.nn.functional.group_norm(
        x3d_t, 4, torch.from_numpy(gn3d_w).cuda(), torch.from_numpy(gn3d_b).cuda(), 1e-6
    )
    gn3d_buf = io.BytesIO()
    gn3d_g.save(gn3d_buf)
    gn3d_eng = trt.Runtime(logger).deserialize_cuda_engine(gn3d_buf.getvalue())
    assert gn3d_eng is not None
    gn3d_ctx = gn3d_eng.create_execution_context()
    assert gn3d_ctx is not None
    gn3d_runs: list[torch.Tensor] = []
    cur_stream = torch.cuda.current_stream()
    try:
        for _ in range(3):
            out_buf = torch.empty_like(x3d_t)
            gn3d_ctx.set_tensor_address("x3d", x3d_t.data_ptr())
            gn3d_ctx.set_tensor_address("y3d", out_buf.data_ptr())
            assert gn3d_ctx.execute_async_v3(cur_stream.cuda_stream)
            cur_stream.synchronize()
            gn3d_runs.append(out_buf.clone())
    finally:
        torch.cuda.synchronize()
    assert torch.equal(gn3d_runs[0], gn3d_runs[1]) and torch.equal(gn3d_runs[0], gn3d_runs[2])
    assert torch.allclose(gn3d_runs[0], ref_3d, atol=1e-5)

    # FP32 `populate_clip_encoder` must keep all internal layer boundaries in FP32 and match FP32
    # `CLIPTextModel` on the same weights much more closely than BF16-rounded layer execution!
    from transformers import CLIPTextConfig, CLIPTextModel

    from families.kandinsky6.checkpoint import ClipTextConfig
    from families.kandinsky6.text_builder import populate_clip_encoder

    clip_ref_cfg = CLIPTextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        max_position_embeddings=77,
        layer_norm_eps=1e-5,
        hidden_act="quick_gelu",
        bos_token_id=62,
        eos_token_id=63,
        pad_token_id=63,
        attn_implementation="sdpa",
    )
    torch.manual_seed(17)
    clip_ref_f32 = CLIPTextModel(clip_ref_cfg).to(device="cuda", dtype=torch.float32).eval()
    clip_ref_bf16 = CLIPTextModel(clip_ref_cfg).to(device="cuda", dtype=torch.bfloat16).eval()
    clip_ref_bf16.load_state_dict(clip_ref_f32.state_dict())
    clip_sd = {
        k.removeprefix("text_model."): v.detach().float().cpu().numpy()
        for k, v in clip_ref_bf16.state_dict().items()
    }
    with torch.no_grad():
        for name, param in clip_ref_f32.named_parameters():
            param.copy_(clip_ref_bf16.state_dict()[name].float())
    clip_store = _DictStore(clip_sd)
    clip_g = Graph(clip_store, logger, opt_level=1)
    populate_clip_encoder(
        clip_g,
        ClipTextConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            head_dim=8,
            max_position_embeddings=77,
            layer_norm_eps=1e-5,
            bos_token_id=62,
            eos_token_id=63,
            pad_token_id=63,
        ),
        clip_store,
    )
    for l_idx in range(clip_g.net.num_layers):
        lyr = clip_g.net.get_layer(l_idx)
        for o_idx in range(lyr.num_outputs):
            ot = lyr.get_output(o_idx)
            if ot.name != "pooled_embeds":
                assert ot.dtype != trt.bfloat16, f"Unexpected BF16 internal CLIP tensor {ot.name}"
    ids_np = np.full((1, 77), 63, dtype=np.int32)
    ids_np[0, :6] = [62, 5, 11, 23, 41, 63]
    ids_t = torch.from_numpy(ids_np).to(device="cuda", dtype=torch.int32)
    eos_t = torch.tensor([5], device="cuda", dtype=torch.int32)
    c_idx = np.arange(77, dtype=np.int32)
    clip_causal_np = np.where(c_idx[None, :] <= c_idx[:, None], 0.0, -1.0e9).astype(np.float32)
    clip_causal_t = torch.from_numpy(clip_causal_np.reshape(1, 1, 77, 77)).to(
        device="cuda", dtype=torch.float32
    )
    with torch.no_grad():
        ref_pooled_f32 = clip_ref_f32(input_ids=ids_t.long()).pooler_output.to(torch.bfloat16)
        ref_pooled_bf16 = clip_ref_bf16(input_ids=ids_t.long()).pooler_output
    trt_pooled = _run_trt_graph(
        clip_g,
        {"input_ids": ids_t, "eos_index": eos_t, "attn_mask": clip_causal_t},
        {"pooled_embeds": ((1, 32), torch.bfloat16)},
    )["pooled_embeds"]
    err_trt_vs_f32 = float((trt_pooled.float() - ref_pooled_f32.float()).abs().max().item())
    err_bf16_vs_f32 = float((ref_pooled_bf16.float() - ref_pooled_f32.float()).abs().max().item())
    assert err_trt_vs_f32 <= err_bf16_vs_f32
    assert torch.allclose(trt_pooled.float(), ref_pooled_f32.float(), atol=1e-2, rtol=1e-2)
    assert torch.allclose(trt_pooled.float(), ref_pooled_bf16.float(), atol=3e-2, rtol=3e-2)

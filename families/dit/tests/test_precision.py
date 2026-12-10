# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GPU/TensorRT numerical boundary and overflow regression tests for DiT."""

from __future__ import annotations

import numpy as np
import pytest

from tools.variant_coverage import covers_variant

pytestmark = [pytest.mark.gpu, pytest.mark.trt]


def _run_trt(trt, torch, logger, network, builder, inputs: dict):
    config = builder.create_builder_config()
    config.builder_optimization_level = 1
    config.clear_flag(trt.BuilderFlag.TF32)
    plan = builder.build_serialized_network(network, config)
    assert plan is not None
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    assert engine is not None
    context = engine.create_execution_context()
    result = torch.empty(
        tuple(engine.get_tensor_shape("result")), device="cuda", dtype=torch.float32
    )
    for name, tensor in {**inputs, "result": result}.items():
        assert context.set_tensor_address(name, tensor.data_ptr())
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    try:
        with torch.cuda.stream(stream):
            assert context.execute_async_v3(stream.cuda_stream)
    finally:
        stream.synchronize()
    return result.cpu().numpy()


@covers_variant(precision="fp16")
def test_fp16_layer_norm_linear_conv2d_and_mlp_prevent_overflow() -> None:
    import tensorrt as trt
    import torch

    from families.dit.dit_builder import _feed_forward, _self_attention
    from families.dit.graph_ops import Graph

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)

    # 1. Negative control: naive FP16 x^2 at |x|=2048 overflows FP16 (2048^2 = 4.19e6 > 65504 -> +Inf),
    # collapsing finite / +Inf to 0.0 instead of +/-1.0.
    naive_net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    nx = naive_net.add_input("x", trt.float16, (1, 2, 4))
    nmean = naive_net.add_reduce(nx, trt.ReduceOperation.AVG, 1 << 2, True).get_output(0)
    ncent = naive_net.add_elementwise(nx, nmean, trt.ElementWiseOperation.SUB).get_output(0)
    nsq = naive_net.add_elementwise(ncent, ncent, trt.ElementWiseOperation.PROD).get_output(0)
    nvar = naive_net.add_reduce(nsq, trt.ReduceOperation.AVG, 1 << 2, True).get_output(0)
    nstd = naive_net.add_unary(nvar, trt.UnaryOperation.SQRT).get_output(0)
    nout = naive_net.add_cast(
        naive_net.add_elementwise(ncent, nstd, trt.ElementWiseOperation.DIV).get_output(0),
        trt.float32,
    ).get_output(0)
    nout.name = "result"
    naive_net.mark_output(nout)

    x_fp16 = torch.tensor(
        [[[2048.0, -2048.0, 2048.0, -2048.0], [5.0, 5.0, 5.0, 5.0]]],
        device="cuda",
        dtype=torch.float16,
    )
    naive_actual = _run_trt(trt, torch, logger, naive_net, builder, {"x": x_fp16})
    assert np.allclose(naive_actual[0, 0], 0.0) or not np.isfinite(naive_actual[0, 0]).all()

    # Fixed Graph.layer_norm preserves unit variance on row 0 and finite 0.0 on constant row 1.
    safe_net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    g = Graph(safe_net, "fp16")
    sx = safe_net.add_input("x", trt.float16, (1, 2, 4))
    sout = g.layer_norm(sx, 1e-6, out_dtype=trt.float32)
    sout.name = "result"
    safe_net.mark_output(sout)
    safe_actual = _run_trt(trt, torch, logger, safe_net, builder, {"x": x_fp16})
    expected_ln = np.array([[[1.0, -1.0, 1.0, -1.0], [0.0, 0.0, 0.0, 0.0]]], dtype=np.float32)
    np.testing.assert_allclose(safe_actual, expected_ln, rtol=1e-5, atol=1e-5)

    # 2. Pre-bias FP16 GEMM & Conv2d overflow: 32 * (32.0 * 64.0) = 65,536 (> 65,504) with bias -65,504.0
    # has exact sum 32.0, which overflows a late-cast FP16 matmul/conv to +Inf before adding the bias.
    lin_w = np.full((1, 32), 64.0, dtype=np.float32)
    lin_b = np.array([-65504.0], dtype=np.float32)
    x_32 = torch.full((1, 1, 32), 32.0, device="cuda", dtype=torch.float16)

    late_net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    lg = Graph(late_net, "fp16")
    lx = late_net.add_input("x", trt.float16, (1, 1, 32))
    lw = lg.constant(lin_w.reshape(1, 1, 32), trt.float16)
    lprod = late_net.add_matrix_multiply(
        lx, trt.MatrixOperation.NONE, lw, trt.MatrixOperation.TRANSPOSE
    ).get_output(0)
    lout = lg.add(lg.cast(lprod, trt.float32), lg.constant(lin_b.reshape(1, 1, 1), trt.float32))
    lout.name = "result"
    late_net.mark_output(lout)
    late_actual = _run_trt(trt, torch, logger, late_net, builder, {"x": x_32})
    assert not np.isfinite(late_actual).all()

    good_lin_net = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    )
    glg = Graph(good_lin_net, "fp16")
    glx = good_lin_net.add_input("x", trt.float16, (1, 1, 32))
    glout = glg.linear(glx, lin_w, lin_b, out_dtype=trt.float32)
    glout.name = "result"
    good_lin_net.mark_output(glout)
    good_lin_actual = _run_trt(trt, torch, logger, good_lin_net, builder, {"x": x_32})
    np.testing.assert_allclose(good_lin_actual, [[[32.0]]], rtol=0, atol=1e-4)

    conv_w = np.full((1, 8, 2, 2), 64.0, dtype=np.float32)
    conv_b = np.array([-65504.0], dtype=np.float32)
    conv_in = torch.full((1, 8, 2, 2), 32.0, device="cuda", dtype=torch.float16)
    conv_net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    cg = Graph(conv_net, "fp16")
    cx = conv_net.add_input("x", trt.float16, (1, 8, 2, 2))
    cout = cg.conv2d(cx, conv_w, conv_b, padding=0, stride=2, out_dtype=trt.float32)
    cout.name = "result"
    conv_net.mark_output(cout)
    conv_actual = _run_trt(trt, torch, logger, conv_net, builder, {"x": conv_in})
    np.testing.assert_allclose(conv_actual, [[[[32.0]]]], rtol=0, atol=1e-4)

    # 3. _feed_forward keeps ff.net.2 weights in FP32 on a valid DiT-XL/2 width (dim=1152,
    # ff_dim=4*dim=4608), preserving weights > 65,504 that would overflow FP16 constant conversion.
    # 2^-9 is exact in FP16 so hidden preactivation dim * 2^-9 = 2.25 has zero FP16 weight rounding.
    dim, ff_dim = 1152, 4608
    up_w_val = float(2.0**-9)
    down_w_val = float(
        np.float32(70000.0)
    )  # > 65,504 FP16 max: fails if dtype=trt.float32 is removed
    weights = {
        "ff.net.0.proj.weight": np.full((ff_dim, dim), up_w_val, dtype=np.float32),
        "ff.net.0.proj.bias": np.zeros((ff_dim,), dtype=np.float32),
        "ff.net.2.weight": np.full((dim, ff_dim), down_w_val, dtype=np.float32),
        "ff.net.2.bias": np.zeros((dim,), dtype=np.float32),
    }
    ff_net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    fg = Graph(ff_net, "fp16")
    f_in = ff_net.add_input("x", trt.float32, (1, 1, dim))
    f_out = _feed_forward(fg, weights, f_in, "ff", "gelu-approximate")
    f_out.name = "result"
    ff_net.mark_output(f_out)
    ff_input = torch.ones((1, 1, dim), device="cuda", dtype=torch.float32)
    safe_ff_out = _run_trt(trt, torch, logger, ff_net, builder, {"x": ff_input})
    assert np.isfinite(safe_ff_out).all()
    preact = 2.25
    gelu_preact = float(
        0.5 * preact * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (preact + 0.044715 * (preact**3))))
    )
    np.testing.assert_allclose(
        safe_ff_out,
        np.full((1, 1, dim), ff_dim * gelu_preact * down_w_val, dtype=np.float32),
        rtol=1e-4,
    )

    # 4. _self_attention in FP16 keeps Q/K/V projections > 65,504 in FP32 so attention stays finite.
    sa_dim, sa_heads = 8, 2
    sa_weights = {
        "attn.to_q.weight": np.full((sa_dim, sa_dim), 64.0, dtype=np.float32),
        "attn.to_q.bias": np.zeros((sa_dim,), dtype=np.float32),
        "attn.to_k.weight": np.full((sa_dim, sa_dim), 64.0, dtype=np.float32),
        "attn.to_k.bias": np.zeros((sa_dim,), dtype=np.float32),
        "attn.to_v.weight": np.eye(sa_dim, dtype=np.float32),
        "attn.to_v.bias": np.zeros((sa_dim,), dtype=np.float32),
        "attn.to_out.0.weight": np.eye(sa_dim, dtype=np.float32),
        "attn.to_out.0.bias": np.zeros((sa_dim,), dtype=np.float32),
    }
    sa_net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    sag = Graph(sa_net, "fp16")
    sa_in = sa_net.add_input("x", trt.float32, (1, 2, sa_dim))
    sa_out = _self_attention(sag, sa_weights, sa_in, "attn", sa_heads, True)
    sa_out.name = "result"
    sa_net.mark_output(sa_out)
    # Row 0 = 256.0 -> Q/K projection = 8 * 64 * 256 = 131,072 (> 65,504 FP16 max).
    sa_x = torch.tensor([[[256.0] * sa_dim, [0.0] * sa_dim]], device="cuda", dtype=torch.float32)
    sa_actual = _run_trt(trt, torch, logger, sa_net, builder, {"x": sa_x})
    assert np.isfinite(sa_actual).all()
    np.testing.assert_allclose(
        sa_actual[0, 0], np.full((sa_dim,), 256.0, dtype=np.float32), rtol=1e-4
    )


@covers_variant(precision="bf16")
def test_bf16_pre_mean_scaling_layer_norm_group_norm_and_dit_attention() -> None:
    import tensorrt as trt
    import torch

    from families.dit.graph_ops import Graph

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)

    # 1. Negative control: asymmetric BF16 [3e38, 3e38, 3e38, -3e38] overflows FP32 sum/mean and
    # centering (-3e38 - 1.5e38 = -4.5e38 < -FLT_MAX) if scaled AFTER centering.
    post_scale_net = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    )
    pg = Graph(post_scale_net, "bf16")
    px = post_scale_net.add_input("x", trt.bfloat16, (1, 1, 4))
    px32 = pg.cast(px, trt.float32)
    pcent = pg.sub(px32, pg.mean(px32, -1))
    pscale = pg.maximum(pg.amax(pcent, -1), pg.scalar(1.0, pcent))
    pu = pg.div(pcent, pscale)
    pvar = pg.mean(pg.mul(pu, pu), -1)
    pout = pg.div(pu, pg.unary(pg.add(pvar, pg.scalar(1e-6, pvar)), trt.UnaryOperation.SQRT))
    pout.name = "result"
    post_scale_net.mark_output(pout)

    asym_bf16 = torch.tensor(
        [[[3.0e38, 3.0e38, 3.0e38, -3.0e38]]], device="cuda", dtype=torch.bfloat16
    )
    post_scale_out = _run_trt(trt, torch, logger, post_scale_net, builder, {"x": asym_bf16})
    expected_asym = np.array(
        [[[1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0), -np.sqrt(3.0)]]],
        dtype=np.float32,
    )
    assert not np.isfinite(post_scale_out).all() or not np.allclose(
        post_scale_out, expected_asym, rtol=1e-2, atol=1e-2
    )

    # Pre-mean scaled LayerNorm and GroupNorm both match exact FP64 normalization on [3e38, 3e38, 3e38, -3e38].
    ln_net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    lg = Graph(ln_net, "bf16")
    lx = ln_net.add_input("x", trt.bfloat16, (1, 1, 4))
    lout = lg.layer_norm(lx, 1e-6, out_dtype=trt.float32)
    lout.name = "result"
    ln_net.mark_output(lout)
    ln_actual = _run_trt(trt, torch, logger, ln_net, builder, {"x": asym_bf16})
    np.testing.assert_allclose(ln_actual, expected_asym, rtol=1e-5, atol=1e-5)

    gn_net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    gg = Graph(gn_net, "bf16")
    gx = gn_net.add_input("x", trt.bfloat16, (1, 32, 2, 2))
    gout = gg.group_norm(
        gx,
        32,
        np.ones((32,), dtype=np.float32),
        np.zeros((32,), dtype=np.float32),
        1e-6,
        out_dtype=trt.float32,
    )
    gout.name = "result"
    gn_net.mark_output(gout)
    gn_in = asym_bf16.view(1, 1, 2, 2).expand(1, 32, 2, 2).contiguous()
    gn_actual = _run_trt(trt, torch, logger, gn_net, builder, {"x": gn_in})
    expected_gn = np.broadcast_to(expected_asym.reshape(1, 1, 2, 2), (1, 32, 2, 2))
    np.testing.assert_allclose(gn_actual, expected_gn, rtol=1e-5, atol=1e-5)

    # Large constant row [1e20, 1e20, 1e20, 1e20] (where eps / scale^2 underflows FP32)
    # must return finite 0.0 instead of 0/0 NaN in both LayerNorm and GroupNorm.
    const_bf16 = torch.full((1, 1, 4), 1e20, device="cuda", dtype=torch.bfloat16)
    ln_const = _run_trt(trt, torch, logger, ln_net, builder, {"x": const_bf16})
    np.testing.assert_array_equal(ln_const, np.zeros((1, 1, 4), dtype=np.float32))
    gn_const = _run_trt(
        trt,
        torch,
        logger,
        gn_net,
        builder,
        {"x": const_bf16.view(1, 1, 2, 2).expand(1, 32, 2, 2).contiguous()},
    )
    np.testing.assert_array_equal(gn_const, np.zeros((1, 32, 2, 2), dtype=np.float32))

    # BF16 linear cancellation: bf16_max + 0.75 * bf16_ulp = 255.75 * 2^120 is finite in FP32
    # (< FLT_MAX = (256 - 2^-16) * 2^120) yet rounds to +Inf in BF16 (> 255.5 * 2^120) unless
    # the GEMM output stays in FP32 through bias addition.
    bf16_max = float(np.float32(255.0 * (2.0**120)))
    delta_bf16 = float(np.float32(0.75 * (2.0**120)))
    bf16_w = np.ones((1, 2), dtype=np.float32)
    bf16_b = np.array([-bf16_max], dtype=np.float32)
    bf16_in = torch.tensor([[[bf16_max, delta_bf16]]], device="cuda", dtype=torch.bfloat16)

    late_bf16_net = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    )
    lbg = Graph(late_bf16_net, "bf16")
    lbx = late_bf16_net.add_input("x", trt.bfloat16, (1, 1, 2))
    lbw = lbg.constant(bf16_w.reshape(1, 1, 2), trt.bfloat16)
    lbprod = late_bf16_net.add_matrix_multiply(
        lbx, trt.MatrixOperation.NONE, lbw, trt.MatrixOperation.TRANSPOSE
    ).get_output(0)
    lbout = lbg.add(
        lbg.cast(lbprod, trt.float32), lbg.constant(bf16_b.reshape(1, 1, 1), trt.float32)
    )
    lbout.name = "result"
    late_bf16_net.mark_output(lbout)
    late_bf16_actual = _run_trt(trt, torch, logger, late_bf16_net, builder, {"x": bf16_in})
    assert not np.isfinite(late_bf16_actual).all()

    safe_bf16_net = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    )
    sbg = Graph(safe_bf16_net, "bf16")
    sbx = safe_bf16_net.add_input("x", trt.bfloat16, (1, 1, 2))
    sbout = sbg.linear(sbx, bf16_w, bf16_b, out_dtype=trt.float32)
    sbout.name = "result"
    safe_bf16_net.mark_output(sbout)
    safe_bf16_actual = _run_trt(trt, torch, logger, safe_bf16_net, builder, {"x": bf16_in})
    np.testing.assert_allclose(safe_bf16_actual, [[[delta_bf16]]], rtol=1e-5)

    # Negative-saturation SiLU after an overflowed FP32 projection (-FLT_MAX + -FLT_MAX = -Inf)
    # must return 0.0 instead of (-Inf) * 0.0 = NaN.
    silu_net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    sg = Graph(silu_net, "bf16")
    sx_neg = silu_net.add_input("x", trt.bfloat16, (1, 1, 2))
    s_proj = sg.linear(
        sx_neg,
        np.array([[-2.0, -2.0]], dtype=np.float32),
        np.zeros((1,), dtype=np.float32),
        out_dtype=trt.float32,
    )
    s_out = sg.silu(s_proj, out_dtype=trt.float32)
    s_out.name = "result"
    silu_net.mark_output(s_out)
    silu_in = torch.tensor([[[bf16_max, bf16_max]]], device="cuda", dtype=torch.bfloat16)
    silu_actual = _run_trt(trt, torch, logger, silu_net, builder, {"x": silu_in})
    np.testing.assert_array_equal(silu_actual, np.zeros((1, 1, 1), dtype=np.float32))

    # 2. DiT 16-head x 72-channel x 256-key attention in BF16 uses FP32 scores and softmax.
    attn_net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    ag = Graph(attn_net, "bf16")
    q = attn_net.add_input("q", trt.bfloat16, (1, 16, 1, 72))
    k = attn_net.add_input("k", trt.bfloat16, (1, 16, 256, 72))
    v = attn_net.add_input("v", trt.bfloat16, (1, 16, 256, 72))
    aout = ag.explicit_attention(q, k, v, out_dtype=trt.float32)
    aout.name = "result"
    attn_net.mark_output(aout)

    softmax_layers = [
        attn_net.get_layer(i)
        for i in range(attn_net.num_layers)
        if attn_net.get_layer(i).type == trt.LayerType.SOFTMAX
    ]
    assert len(softmax_layers) == 1
    assert softmax_layers[0].get_input(0).dtype == trt.float32
    assert softmax_layers[0].get_output(0).dtype == trt.float32

    qt = torch.zeros((1, 16, 1, 72), device="cuda", dtype=torch.bfloat16)
    kt = torch.zeros((1, 16, 256, 72), device="cuda", dtype=torch.bfloat16)
    vt = torch.full_like(kt, 0.25)
    qt[..., :2] = 1024.0
    kt[..., 0] = 1024.0
    kt[..., :128, 1] = -1024.0
    kt[..., 128:, 1] = -1016.0
    vt[..., 128:, :] = 0.75
    attn_actual = _run_trt(trt, torch, logger, attn_net, builder, {"q": qt, "k": kt, "v": vt})
    np.testing.assert_array_equal(attn_actual, np.full((1, 16, 1, 72), 0.75, dtype=np.float32))

    # Extreme BF16 1e20 equal keys with distinct values must produce uniform 0.5 instead of Inf-Inf=NaN.
    q_huge = torch.full((1, 16, 1, 72), 1.0e20, device="cuda", dtype=torch.bfloat16)
    k_huge = torch.full((1, 16, 256, 72), 1.0e20, device="cuda", dtype=torch.bfloat16)
    v_huge = torch.full((1, 16, 256, 72), 0.25, device="cuda", dtype=torch.bfloat16)
    v_huge[..., 128:, :] = 0.75
    huge_attn_actual = _run_trt(
        trt, torch, logger, attn_net, builder, {"q": q_huge, "k": k_huge, "v": v_huge}
    )
    assert np.isfinite(huge_attn_actual).all()
    np.testing.assert_allclose(
        huge_attn_actual, np.full((1, 16, 1, 72), 0.5, dtype=np.float32), rtol=1e-5, atol=1e-5
    )

    # Distinct-logit temperature & key-centering preservation when Q and K share a huge 1e10
    # common dot product (1e20 >> 1.0, where uncentered FP32 matmul rounds 1e20 + 1 == 1e20):
    # channel 0 has q=1e10 and k=1e10 on ALL keys, while channel 1 adds +1.0 scaled logit on keys
    # 128..255 -> subtracting mean(K) before Q @ K^T recovers exact share e / (1 + e).
    q_temp = torch.zeros((1, 16, 1, 72), device="cuda", dtype=torch.bfloat16)
    k_temp = torch.zeros((1, 16, 256, 72), device="cuda", dtype=torch.bfloat16)
    v_temp = torch.zeros((1, 16, 256, 72), device="cuda", dtype=torch.bfloat16)
    q_temp[..., 0] = 1.0e10
    k_temp[..., 0] = 1.0e10
    q_temp[..., 1] = 6.0
    k_temp[..., 128:, 1] = float(np.sqrt(2.0))
    v_temp[..., 128:, :] = 1.0
    temp_actual = _run_trt(
        trt, torch, logger, attn_net, builder, {"q": q_temp, "k": k_temp, "v": v_temp}
    )
    expected_temp = float(
        np.e ** (float(q_temp[0, 0, 0, 1]) * float(k_temp[0, 0, 128, 1]) / np.sqrt(72.0))
    )
    expected_temp = expected_temp / (1.0 + expected_temp)
    np.testing.assert_allclose(
        temp_actual, np.full((1, 16, 1, 72), expected_temp, dtype=np.float32), rtol=1e-4, atol=1e-4
    )

    # Outlier negative keys [-1e10, 0, +1, -1e10] must NOT shift keys 0 and +1 by mean(K)=-5e9
    # (which would erase the unit gap between 0 and +1); signed-interval offset is 0.0 -> e / (1 + e).
    outlier_net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    og = Graph(outlier_net, "bf16")
    oq = outlier_net.add_input("q", trt.bfloat16, (1, 1, 1, 4))
    ok = outlier_net.add_input("k", trt.bfloat16, (1, 1, 4, 4))
    ov = outlier_net.add_input("v", trt.bfloat16, (1, 1, 4, 4))
    oout = og.explicit_attention(oq, ok, ov, out_dtype=trt.float32)
    oout.name = "result"
    outlier_net.mark_output(oout)

    oq_t = torch.zeros((1, 1, 1, 4), device="cuda", dtype=torch.bfloat16)
    ok_t = torch.zeros((1, 1, 4, 4), device="cuda", dtype=torch.bfloat16)
    ov_t = torch.zeros((1, 1, 4, 4), device="cuda", dtype=torch.bfloat16)
    oq_t[..., 0] = 2.0  # scale = 4^-0.5 = 0.5 -> q * scale = 1.0
    ok_t[0, 0, :, 0] = torch.tensor([-1.0e10, 0.0, 1.0, -1.0e10], dtype=torch.bfloat16)
    ov_t[0, 0, 2, :] = 1.0
    outlier_actual = _run_trt(
        trt, torch, logger, outlier_net, builder, {"q": oq_t, "k": ok_t, "v": ov_t}
    )
    np.testing.assert_allclose(
        outlier_actual,
        np.full((1, 1, 1, 4), float(np.e / (1.0 + np.e)), dtype=np.float32),
        rtol=1e-4,
        atol=1e-4,
    )

    # Orthogonal 3e38 Q/K channels (q=[3e38, 0, 2, 0], k_0=[0, 3e38, 0, 0], k_1=[0, 3e38, 0.002, 0])
    # must NOT underflow the 0.001 scaled logit gap on channel 2; check against an FP64 oracle.
    orth_q = torch.tensor([[[[3.0e38, 0.0, 2.0, 0.0]]]], device="cuda", dtype=torch.bfloat16)
    orth_k = torch.tensor(
        [
            [
                [
                    [0.0, 3.0e38, 0.0, 0.0],
                    [0.0, 3.0e38, 0.004, 0.0],
                    [0.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.004, 0.0],
                ]
            ]
        ],
        device="cuda",
        dtype=torch.bfloat16,
    )
    orth_v = torch.tensor(
        [[[[0.0] * 4, [1.0] * 4, [0.0] * 4, [1.0] * 4]]],
        device="cuda",
        dtype=torch.bfloat16,
    )
    orth_actual = _run_trt(
        trt, torch, logger, outlier_net, builder, {"q": orth_q, "k": orth_k, "v": orth_v}
    )
    q64 = orth_q.float().cpu().numpy().astype(np.float64)
    k64 = orth_k.float().cpu().numpy().astype(np.float64)
    v64 = orth_v.float().cpu().numpy().astype(np.float64)
    logits64 = (q64 @ np.swapaxes(k64, -1, -2)) * 0.5
    logits64 -= logits64.max(axis=-1, keepdims=True)
    probs64 = np.exp(logits64) / np.exp(logits64).sum(axis=-1, keepdims=True)
    oracle64 = (probs64 @ v64).astype(np.float32)
    np.testing.assert_allclose(orth_actual, oracle64, rtol=1e-5, atol=1e-5)

    # Mixed-sign key offset where uncentered Q @ K^T rounds away a unit logit gap:
    # Q = [16384, 2, 0, 0] with keys [16384, 0, 0, 0], [16384, 1, 0, 0], [-16384, 0, 0, 0],
    # [-16384, 0, 0, 0] has scaled logits [1.34217728e8, 1.34217729e8, ...] (true gap 1.0,
    # where FP32 ULP at 1.34e8 is 16.0!). Non-positive [q^+, q^-] decomposition preserves e/(1+e).
    mix_q = torch.tensor([[[[16384.0, 2.0, 0.0, 0.0]]]], device="cuda", dtype=torch.bfloat16)
    mix_k = torch.tensor(
        [
            [
                [
                    [16384.0, 0.0, 0.0, 0.0],
                    [16384.0, 1.0, 0.0, 0.0],
                    [-16384.0, 0.0, 0.0, 0.0],
                    [-16384.0, 0.0, 0.0, 0.0],
                ]
            ]
        ],
        device="cuda",
        dtype=torch.bfloat16,
    )
    mix_v = torch.tensor(
        [[[[0.0] * 4, [1.0] * 4, [0.0] * 4, [0.0] * 4]]],
        device="cuda",
        dtype=torch.bfloat16,
    )
    mix_actual = _run_trt(
        trt, torch, logger, outlier_net, builder, {"q": mix_q, "k": mix_k, "v": mix_v}
    )
    mq64 = mix_q.float().cpu().numpy().astype(np.float64)
    mk64 = mix_k.float().cpu().numpy().astype(np.float64)
    mv64 = mix_v.float().cpu().numpy().astype(np.float64)
    mlogits64 = (mq64 @ np.swapaxes(mk64, -1, -2)) * 0.5
    mlogits64 -= mlogits64.max(axis=-1, keepdims=True)
    mprobs64 = np.exp(mlogits64) / np.exp(mlogits64).sum(axis=-1, keepdims=True)
    moracle64 = (mprobs64 @ mv64).astype(np.float32)
    np.testing.assert_allclose(mix_actual, moracle64, rtol=1e-5, atol=1e-5)


@covers_variant(precision="fp32")
def test_fp32_vae_decoder_attention_at_512_channels_and_1024_keys() -> None:
    import tensorrt as trt
    import torch

    from families.dit.graph_ops import Graph
    from families.dit.vae_builder import _decoder_attention

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)

    # Production (1, 1024, 512) VAE mid-block attention shape tested directly at the centered
    # pre-softmax logit boundary:
    # Key 0 has centered logit 0.0 (v=0.5), keys 1..511 have centered logit -4.0 - 2^-9 =
    # -4.001953125 (v=0.0), and keys 512..1023 have centered logit -4.0 (v=1.0). In IEEE-754 FP16
    # on (-8, -4], ULP is 2^-8 and -4.0 has even significand 0, so -4.0 - 2^-9 rounds to exact
    # -4.0 at the centered softmax boundary, shifting output by ~4.6e-4 relative to FP32.
    assert np.float16(-4.0 - 2.0**-9) == np.float16(-4.0)
    q_np = np.zeros((1, 1024, 512), dtype=np.float32)
    k_np = np.zeros((1, 1024, 512), dtype=np.float32)
    v_np = np.zeros((1, 1024, 512), dtype=np.float32)
    q_np[:, :, 0] = 16.0
    k_np[:, 0, 0] = 0.0
    k_np[:, 1:512, 0] = float((-4.0 - 2.0**-9) * np.sqrt(2.0))
    k_np[:, 512:, 0] = float(-4.0 * np.sqrt(2.0))
    v_np[:, 0, :] = 0.5
    v_np[:, 512:, :] = 1.0

    # Defective control: production centering/prescaling that narrows centered logits to FP16
    # right before softmax.
    fp16_score_net = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    )
    cg = Graph(fp16_score_net, "fp32")
    cq = fp16_score_net.add_input("q", trt.float32, (1, 1024, 512))
    ck = fp16_score_net.add_input("k", trt.float32, (1, 1024, 512))
    cv = fp16_score_net.add_input("v", trt.float32, (1, 1024, 512))
    half_s = float((512.0**-0.5) ** 0.5)
    cq_s = cg.mul(cq, cg.scalar(half_s, cq))
    ck_s = cg.mul(ck, cg.scalar(half_s, ck))
    cscores32 = fp16_score_net.add_matrix_multiply(
        cq_s, trt.MatrixOperation.NONE, ck_s, trt.MatrixOperation.TRANSPOSE
    ).get_output(0)
    ccentered32 = cg.sub(cscores32, cg.reduce_max(cscores32, -1))
    # Explicit FP16 boundary on centered pre-softmax logits rounds -4.0 + 2^-9 to -4.0.
    ccentered_fp16 = cg.cast(cg.cast(ccentered32, trt.float16), trt.float32)
    csoft = fp16_score_net.add_softmax(ccentered_fp16)
    csoft.axes = 1 << 2
    cout = fp16_score_net.add_matrix_multiply(
        csoft.get_output(0), trt.MatrixOperation.NONE, cv, trt.MatrixOperation.NONE
    ).get_output(0)
    cout.name = "result"
    fp16_score_net.mark_output(cout)

    tensors = {
        "q": torch.from_numpy(q_np).to(device="cuda", dtype=torch.float32),
        "k": torch.from_numpy(k_np).to(device="cuda", dtype=torch.float32),
        "v": torch.from_numpy(v_np).to(device="cuda", dtype=torch.float32),
    }
    w0 = 1.0
    w_lo = float(np.exp(-4.0 - 2.0**-9))
    w_hi = float(np.exp(-4.0))
    expected_fp32 = float((0.5 * w0 + 512.0 * w_hi) / (w0 + 511.0 * w_lo + 512.0 * w_hi))
    ctrl_actual = _run_trt(trt, torch, logger, fp16_score_net, builder, tensors)
    assert not np.allclose(ctrl_actual, expected_fp32, rtol=0, atol=1e-4)

    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    graph = Graph(network, "fp32")
    q = network.add_input("q", trt.float32, (1, 1024, 512))
    k = network.add_input("k", trt.float32, (1, 1024, 512))
    v = network.add_input("v", trt.float32, (1, 1024, 512))
    out = _decoder_attention(graph, q, k, v)
    out.name = "result"
    network.mark_output(out)

    actual = _run_trt(trt, torch, logger, network, builder, tensors)
    np.testing.assert_allclose(
        actual, np.full((1, 1024, 512), expected_fp32, dtype=np.float32), rtol=1e-5, atol=1e-5
    )

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GPU precision, SSD accuracy, and tiny-model prefill/decode parity tests for Zamba2."""

import numpy as np
import pytest


def _execute(trt, torch, logger, builder, network, settings, outputs, inputs):
    for name, tensor, _ in outputs:
        tensor.name = name
        network.mark_output(tensor)
    plan = builder.build_serialized_network(network, settings)
    assert plan is not None
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    assert engine is not None
    context = engine.create_execution_context()
    assert context is not None
    tensors = dict(inputs)
    tensors.update(
        {name: torch.empty(shape, dtype=torch.float32, device="cuda") for name, _, shape in outputs}
    )
    for name, tensor in tensors.items():
        assert context.set_tensor_address(name, tensor.data_ptr())
    stream = torch.cuda.current_stream()
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    return tensors


@pytest.mark.gpu
@pytest.mark.trt
def test_zamba2_precision_boundaries():
    import tensorrt as trt
    import torch

    from families.zamba2.graph import _Network

    assert torch.cuda.is_available(), "Zamba2 precision test requires a CUDA GPU"
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    settings = builder.create_builder_config()
    settings.builder_optimization_level = 1
    settings.clear_flag(trt.BuilderFlag.TF32)
    net = _Network(network)

    def bf16_bits(values):
        return torch.tensor(values, dtype=torch.bfloat16).view(torch.uint16).numpy()

    x_gpu = torch.tensor([[1.0e21, 1.0e21]], dtype=torch.bfloat16, device="cuda")
    x_in = network.add_input("x", trt.bfloat16, tuple(x_gpu.shape))

    y_gpu = torch.tensor(
        [
            [1.0e30, 1.0e30, 1.0e30, 1.0e30],
            [1.0e30, 0.0, 1.0e30, 1.0e-10],
            [1.0e-40, 1.0e13, 1.0e-40, -1.0e13],
        ],
        dtype=torch.float32,
        device="cuda",
    )
    y_in = network.add_input("y", trt.float32, tuple(y_gpu.shape))
    g_gpu = torch.tensor(
        [
            [1.0e30, 1.0e30, 1.0e30, 1.0e30],
            [0.0, 1.0e30, 0.0, 1.0e10],
            [1.0e38, 1.0e-13, 1.0e38, 1.0e-13],
        ],
        dtype=torch.bfloat16,
        device="cuda",
    )
    g_in = network.add_input("g", trt.bfloat16, tuple(g_gpu.shape))

    dt_gpu = torch.tensor([[100.0, -50.0, -15.6, -10.0]], dtype=torch.float32, device="cuda")
    dt_in = network.add_input("dt", trt.float32, tuple(dt_gpu.shape))

    gelu_gpu = torch.tensor([[1.5, -0.75]], dtype=torch.bfloat16, device="cuda")
    gelu_in = network.add_input("gelu_x", trt.bfloat16, tuple(gelu_gpu.shape))
    up_gpu = torch.tensor([[3.25, 2.5]], dtype=torch.bfloat16, device="cuda")
    up_in = network.add_input("up_x", trt.bfloat16, tuple(up_gpu.shape))

    dot_gpu = torch.tensor([[256.0, 1.0, -256.0], [256.0, 1.0, 0.0]], dtype=torch.bfloat16, device="cuda")
    dot_in = network.add_input("dot", trt.bfloat16, tuple(dot_gpu.shape))

    outputs = (
        ("rms", net.cast(net.rms_norm(x_in, bf16_bits([1.0, 1.0]), 1e-5), trt.float32), (1, 2)),
        (
            "gated_rms",
            net.cast(
                net.gated_group_rms_norm(y_in, g_in, bf16_bits([1.0, 1.0, 1.0, 1.0]), 2, 2, 1e-5),
                trt.float32,
            ),
            (3, 4),
        ),
        ("softplus", net.stable_softplus_fp32(dt_in), (1, 4)),
        ("geglu", net.mul(net.gelu_erf_fp32(gelu_in), net.cast(up_in, trt.float32)), (1, 2)),
        ("linear", net.linear(dot_in, bf16_bits([[1.0, 0.5, 1.0]]), output_dtype=trt.float32), (2, 1)),
        (
            "linear_fp32",
            net.linear_const_fp32(
                dot_in, net.constant(bf16_bits([[1.0, 0.5, 1.0]])), output_dtype=trt.float32
            ),
            (2, 1),
        ),
    )
    tensors = _execute(
        trt,
        torch,
        logger,
        builder,
        network,
        settings,
        outputs,
        {"x": x_gpu, "y": y_gpu, "g": g_gpu, "dt": dt_gpu, "gelu_x": gelu_gpu, "up_x": up_gpu, "dot": dot_gpu},
    )

    naive_rms = x_gpu.float() * torch.rsqrt(x_gpu.float().square().mean(-1, keepdim=True) + 1e-5)
    assert not torch.equal(naive_rms, torch.ones((1, 2), device="cuda"))
    torch.testing.assert_close(tensors["rms"], torch.ones((1, 2), device="cuda"), atol=0, rtol=0)

    naive_gated = y_gpu[0] * torch.nn.functional.silu(g_gpu[0].float())
    assert torch.isinf(naive_gated.square()).all()
    assert torch.isfinite(tensors["gated_rms"]).all()
    # Row 0: aligned huge products -> [1, 1, 1, 1].
    torch.testing.assert_close(tensors["gated_rms"][0], torch.ones(4, device="cuda"), atol=0, rtol=0)
    # Row 1: group 0 disjoint zero products ([1e30, 0] * [0, 1e30]) -> [0, 0] (no 0/0 NaN);
    # group 1 disjoint huge + normal ([1e30, 1e-10] * [0, 1e10]) -> [0, 1 / sqrt(0.5 + 1e-5)].
    expected_row1 = torch.tensor(
        [0.0, 0.0, 0.0, 1.0 / (0.5 + 1e-5) ** 0.5], dtype=torch.bfloat16, device="cuda"
    ).float()
    torch.testing.assert_close(tensors["gated_rms"][1], expected_row1, atol=1e-2, rtol=1e-2)
    # Row 2: subnormal * huge (1e-40 * 1e38 = 0.01) alongside +/-1.0 vs FP64 (strict relative check
    # ensures the subnormal channel stays ~0.014 rather than being clamped up to ~1.0 or zeroed).
    y2_f64 = y_gpu[2].double().reshape(2, 2)
    g2_f64 = torch.nn.functional.silu(g_gpu[2].double()).reshape(2, 2)
    p2_f64 = y2_f64 * g2_f64
    expected_row2 = (
        (p2_f64 * torch.rsqrt(p2_f64.square().mean(-1, keepdim=True) + 1e-5))
        .reshape(4)
        .to(dtype=torch.bfloat16)
        .float()
    )
    assert tensors["gated_rms"][2, 0].item() > 0.005 and tensors["gated_rms"][2, 0].item() < 0.05
    torch.testing.assert_close(tensors["gated_rms"][2], expected_row2, atol=0.0, rtol=2e-2)

    assert torch.isinf(torch.log(torch.exp(dt_gpu[0, 0]) + 1.0))
    # Naive log(1 + exp(-50)) rounds to 0 in FP32; negative-tail softplus stays accurate across -50, -15.6, -10.
    assert torch.log(1.0 + torch.exp(dt_gpu[0, 1])).item() == 0.0
    assert (tensors["softplus"] > 0.0).all()
    expected_sp = torch.nn.functional.softplus(dt_gpu.double()).float()
    torch.testing.assert_close(tensors["softplus"], expected_sp, atol=0.0, rtol=1e-5)

    expected_geglu = torch.nn.functional.gelu(gelu_gpu.float()) * up_gpu.float()
    bf16_geglu = (torch.nn.functional.gelu(gelu_gpu) * up_gpu).float()
    assert (bf16_geglu - expected_geglu).abs().max().item() > 1e-3
    torch.testing.assert_close(tensors["geglu"], expected_geglu, atol=1e-5, rtol=1e-5)

    # FP32 accumulation keeps the 0.5 of 256 + 0.5 - 256; the BF16 GEMM output rounds 256.5 to 256.
    expected_lin = torch.tensor([[0.5], [256.0]], dtype=torch.float32, device="cuda")
    torch.testing.assert_close(tensors["linear"], expected_lin, atol=0, rtol=0)
    expected_lin_fp32 = torch.tensor([[0.5], [256.5]], dtype=torch.float32, device="cuda")
    torch.testing.assert_close(tensors["linear_fp32"], expected_lin_fp32, atol=0, rtol=0)


@pytest.mark.gpu
@pytest.mark.trt
def test_zamba2_attention_rescaling_and_ssd_segment_sum_vs_fp64():
    import tensorrt as trt
    import torch

    from families.zamba2.config import read_config
    from families.zamba2.graph import _Network, _attention, _chunked_ssd

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    settings = builder.create_builder_config()
    settings.builder_optimization_level = 1
    settings.clear_flag(trt.BuilderFlag.TF32)
    net = _Network(network)

    cfg = read_config(
        {
            "model_type": "zamba2",
            "architectures": ["Zamba2ForCausalLM"],
            "vocab_size": 64,
            "hidden_size": 128,
            "intermediate_size": 256,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "num_hidden_layers": 2,
            "layers_block_type": ["mamba", "hybrid"],
            "num_mem_blocks": 1,
            "adapter_rank": 8,
            "mamba_d_state": 4,
            "mamba_d_conv": 4,
            "mamba_expand": 2,
            "mamba_ngroups": 1,
            "n_mamba_heads": 2,
            "use_mem_rope": True,
        },
        requested_capacity=4,
    )

    # Two unequal huge positive scores well above 1e30 (key 0: 1e20, key 1: 2e20, both aligned
    # with query 2e20). Restoring scale and clamping at 1e30 would collapse them into a tie (5.5);
    # subtracting row_max before rescaling preserves key 1 as the sole winner (10.0).
    query = torch.full((1, 2, 1, 128), 2e20, dtype=torch.bfloat16, device="cuda")
    query[..., 64:] = -2e20
    keys = torch.full((1, 2, 2, 128), 1e20, dtype=torch.bfloat16, device="cuda")
    keys[:, :, 0, 64:] = -1e20  # positive dot product (~1.6e41)
    keys[:, :, 1, :64] = 2e20
    keys[:, :, 1, 64:] = -2e20  # larger positive dot product (~3.2e41) -> sole winner
    values = torch.ones((1, 2, 2, 128), dtype=torch.bfloat16, device="cuda")
    values[:, :, 1] = 10.0

    naive_scores = (query.float() / (cfg.head_dim / 2.0) ** 0.5) @ keys.float().transpose(-1, -2)
    assert torch.isnan(naive_scores).any() or torch.isinf(naive_scores).any()

    q_in = network.add_input("q", trt.bfloat16, tuple(query.shape))
    k_in = network.add_input("k", trt.bfloat16, tuple(keys.shape))
    v_in = network.add_input("v", trt.bfloat16, tuple(values.shape))
    causal = net.constant(np.array([True, True]).reshape(1, 1, 1, 1, 2))
    active = net.constant(np.array([True, True]).reshape(1, 1, 1, 2, 1))
    context = _attention(net, cfg, q_in, k_in, v_in, (causal, active))

    # SSD segment_sum accuracy after a huge step-0 decay (-1e6) followed by small steps (-0.01).
    # Subtracting FP32 prefix sums gamma_2 - gamma_1 around -1e6 loses -0.01 completely.
    rng = np.random.default_rng(7)
    x_np = rng.normal(size=(2, 3, 4)).astype(np.float32)
    b_np = rng.normal(size=(2, 3, 4)).astype(np.float32)
    c_np = rng.normal(size=(2, 3, 4)).astype(np.float32)
    dt_np = np.array([[1e6, 0.01, 0.01], [0.5, 0.02, 0.03]], dtype=np.float32)
    a_np = np.array([-1.0, -1.0], dtype=np.float32)
    d_np = np.array([0.5, -0.25], dtype=np.float32)
    st_np = rng.normal(size=(2, 4, 4)).astype(np.float32)

    # Verify old gamma subtraction actually fails on head 0 step 1->2.
    gamma_f32 = np.cumsum(dt_np[0] * a_np[0], dtype=np.float32)
    assert abs((gamma_f32[2] - gamma_f32[1]) - (-0.01)) > 0.005

    # Exact FP64 sequential recurrence reference.
    ref_y = np.zeros_like(x_np, dtype=np.float64)
    ref_st = st_np.astype(np.float64).copy()
    for h in range(2):
        for t in range(3):
            da = np.exp(float(dt_np[h, t]) * float(a_np[h]))
            ref_st[h] = da * ref_st[h] + float(dt_np[h, t]) * np.outer(
                x_np[h, t].astype(np.float64), b_np[h, t].astype(np.float64)
            )
            ref_y[h, t] = ref_st[h] @ c_np[h, t].astype(np.float64) + float(d_np[h]) * x_np[
                h, t
            ].astype(np.float64)

    x_s = network.add_input("x_ssd", trt.float32, x_np.shape)
    b_s = network.add_input("b_ssd", trt.float32, b_np.shape)
    c_s = network.add_input("c_ssd", trt.float32, c_np.shape)
    dt_s = network.add_input("dt_ssd", trt.float32, dt_np.shape)
    st_s = network.add_input("st_ssd", trt.float32, st_np.shape)
    causal_tril = net.constant(np.tril(np.ones((4, 4), dtype=np.float32))[None])
    strict_tril = net.constant(np.tril(np.ones((4, 4), dtype=np.float32), k=-1)[None])
    y_out, s_out = _chunked_ssd(
        net,
        x=x_s,
        b=b_s,
        c=c_s,
        dt=dt_s,
        a_values=a_np,
        d_values=d_np,
        state=st_s,
        causal_tril=causal_tril,
        strict_tril=strict_tril,
        num_heads=2,
    )

    tensors = _execute(
        trt,
        torch,
        logger,
        builder,
        network,
        settings,
        [
            ("context", net.cast(context, trt.float32), tuple(query.shape)),
            ("ssd_y", y_out, x_np.shape),
            ("ssd_state", s_out, st_np.shape),
        ],
        {
            "q": query,
            "k": keys,
            "v": values,
            "x_ssd": torch.tensor(x_np, device="cuda"),
            "b_ssd": torch.tensor(b_np, device="cuda"),
            "c_ssd": torch.tensor(c_np, device="cuda"),
            "dt_ssd": torch.tensor(dt_np, device="cuda"),
            "st_ssd": torch.tensor(st_np, device="cuda"),
        },
    )
    torch.testing.assert_close(
        tensors["context"], torch.full_like(tensors["context"], 10.0), atol=0, rtol=0
    )
    torch.testing.assert_close(
        tensors["ssd_y"].cpu(), torch.tensor(ref_y, dtype=torch.float32), atol=1e-4, rtol=1e-4
    )
    torch.testing.assert_close(
        tensors["ssd_state"].cpu(), torch.tensor(ref_st, dtype=torch.float32), atol=1e-4, rtol=1e-4
    )

    # Extreme C, B, X, and carried state (~1e20) with large dt (1e30): naive c@state^T, scores@x,
    # and x^T@weighted_b all overflow to inf/NaN when multiplied by underflowing exp(gamma).
    network2 = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    net2 = _Network(network2)
    x_ov = (
        torch.tensor(
            [[[1.0, -1.0, 1.0, -1.0], [-1.0, 1.0, -1.0, 1.0], [1.0, 1.0, -1.0, -1.0]]] * 2,
            dtype=torch.float32,
            device="cuda",
        )
        * 1e20
    )
    b_ov = torch.full((2, 3, 4), 1e20, dtype=torch.float32, device="cuda")
    c_ov = torch.full((2, 3, 4), 1e20, dtype=torch.float32, device="cuda")
    dt_ov = torch.full((2, 3), 1e30, dtype=torch.float32, device="cuda")
    st_ov = torch.full((2, 4, 4), 1e20, dtype=torch.float32, device="cuda")
    assert torch.isinf(c_ov @ b_ov.transpose(-1, -2)).all()
    assert torch.isinf(c_ov @ st_ov.transpose(-1, -2)).all()
    assert torch.isnan((c_ov @ st_ov.transpose(-1, -2)) * torch.tensor(0.0, device="cuda")).all()
    y_ov, s_ov = _chunked_ssd(
        net2,
        x=network2.add_input("x_ov", trt.float32, tuple(x_ov.shape)),
        b=network2.add_input("b_ov", trt.float32, tuple(b_ov.shape)),
        c=network2.add_input("c_ov", trt.float32, tuple(c_ov.shape)),
        dt=network2.add_input("dt_ov", trt.float32, tuple(dt_ov.shape)),
        a_values=np.array([-1.0, -1.0], dtype=np.float32),
        d_values=np.array([1.0, 1.0], dtype=np.float32),
        state=network2.add_input("st_ov", trt.float32, tuple(st_ov.shape)),
        causal_tril=net2.constant(np.tril(np.ones((4, 4), dtype=np.float32))[None]),
        strict_tril=net2.constant(np.tril(np.ones((4, 4), dtype=np.float32), k=-1)[None]),
        num_heads=2,
    )
    out_ov = _execute(
        trt,
        torch,
        logger,
        builder,
        network2,
        settings,
        [("y_ov", y_ov, tuple(x_ov.shape)), ("s_ov", s_ov, tuple(st_ov.shape))],
        {"x_ov": x_ov, "b_ov": b_ov, "c_ov": c_ov, "dt_ov": dt_ov, "st_ov": st_ov},
    )
    assert torch.isfinite(out_ov["y_ov"]).all()
    assert torch.isfinite(out_ov["s_ov"]).all()

    # Unclipped dt test: 1-row SSD with dt=1e16, x=1e-16, B=C=1 must yield y ~= 1.0 and
    # final_state ~= 1.0 (capping dt at 1e15 would produce ~0.1 instead of 1.0).
    network3 = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    net3 = _Network(network3)
    x_dt = torch.full((2, 1, 4), 1.0e-16, dtype=torch.float32, device="cuda")
    b_dt = torch.ones((2, 1, 4), dtype=torch.float32, device="cuda")
    c_dt = torch.ones((2, 1, 4), dtype=torch.float32, device="cuda")
    dt_big = torch.full((2, 1), 1.0e16, dtype=torch.float32, device="cuda")
    st_dt = torch.zeros((2, 4, 4), dtype=torch.float32, device="cuda")
    tril1 = net3.constant(np.ones((1, 1, 1), dtype=np.float32))
    strict1 = net3.constant(np.zeros((1, 1, 1), dtype=np.float32))
    y_dt_out, s_dt_out = _chunked_ssd(
        net3,
        x=network3.add_input("x_dt", trt.float32, tuple(x_dt.shape)),
        b=network3.add_input("b_dt", trt.float32, tuple(b_dt.shape)),
        c=network3.add_input("c_dt", trt.float32, tuple(c_dt.shape)),
        dt=network3.add_input("dt_big", trt.float32, tuple(dt_big.shape)),
        a_values=np.array([-1.0e-18, -1.0e-18], dtype=np.float32),
        d_values=np.array([0.0, 0.0], dtype=np.float32),
        state=network3.add_input("st_dt", trt.float32, tuple(st_dt.shape)),
        causal_tril=tril1,
        strict_tril=strict1,
        num_heads=2,
    )
    out_dt = _execute(
        trt,
        torch,
        logger,
        builder,
        network3,
        settings,
        [("y_dt", y_dt_out, tuple(x_dt.shape)), ("s_dt", s_dt_out, tuple(st_dt.shape))],
        {"x_dt": x_dt, "b_dt": b_dt, "c_dt": c_dt, "dt_big": dt_big, "st_dt": st_dt},
    )
    # Exact FP64: c @ b^T = 4.0, dt * x = 1.0 -> y = 4.0, state = 1.0.
    torch.testing.assert_close(
        out_dt["y_dt"], torch.full_like(out_dt["y_dt"], 4.0), atol=1e-4, rtol=1e-4
    )
    torch.testing.assert_close(
        out_dt["s_dt"], torch.ones_like(out_dt["s_dt"]), atol=1e-4, rtol=1e-4
    )


@pytest.mark.gpu
@pytest.mark.trt
def test_tiny_zamba2_multichunk_prefill_and_decode_matches_hf():
    import tensorrt as trt
    import torch
    from transformers import Zamba2Config, Zamba2ForCausalLM

    from families.zamba2.config import PREFILL_CHUNK, read_config, tensor_shapes
    from families.zamba2.graph import build_engine

    prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        torch.manual_seed(42)
        raw = {
            "model_type": "zamba2",
            "architectures": ["Zamba2ForCausalLM"],
            "vocab_size": 128,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_attention_heads": 4,
            "num_key_value_heads": 4,
            "num_hidden_layers": 6,
            "layers_block_type": ["mamba", "hybrid", "mamba", "hybrid", "mamba", "hybrid"],
            "num_mem_blocks": 2,
            "adapter_rank": 8,
            "mamba_d_state": 8,
            "mamba_d_conv": 4,
            "mamba_expand": 2,
            "mamba_ngroups": 2,
            "n_mamba_heads": 4,
            "max_position_embeddings": 96,
            "bos_token_id": 1,
            "eos_token_id": 2,
            "rms_norm_eps": 1e-5,
            "rope_theta": 10000.0,
            "time_step_min": 0.001,
            "use_mem_rope": True,
            "tie_word_embeddings": True,
        }
        cfg = read_config(raw, requested_capacity=96)
        hf_cfg = Zamba2Config(**raw)
        hf_model = Zamba2ForCausalLM(hf_cfg).to(dtype=torch.bfloat16)
        with torch.no_grad():
            for p in hf_model.parameters():
                p.mul_(0.1)
        hf_model.tie_weights()
        hf_model = hf_model.eval()

        # Extract exact BF16 weights into the family weight dictionary.
        sd = hf_model.state_dict()
        shapes = tensor_shapes(cfg)
        weights = {}
        for name, shape in shapes.items():
            t = sd[name].contiguous()
            assert tuple(t.shape) == shape, (name, tuple(t.shape), shape)
            weights[name] = t.view(torch.uint16).cpu().numpy()

        plan = build_engine(cfg, weights, verbose=False)
        logger = trt.Logger(trt.Logger.WARNING)
        engine = trt.Runtime(logger).deserialize_cuda_engine(plan)
        assert engine is not None

        ctx_prefill = engine.create_execution_context()
        ctx_decode = engine.create_execution_context()
        stream = torch.cuda.current_stream()
        assert ctx_prefill.set_optimization_profile_async(0, stream.cuda_stream)
        assert ctx_decode.set_optimization_profile_async(1, stream.cuda_stream)
        stream.synchronize()

        # Allocate KV caches & Mamba states on CUDA.
        kv_k = [
            torch.zeros((1, cfg.kv_heads, cfg.capacity, cfg.head_dim), dtype=torch.bfloat16, device="cuda")
            for _ in range(cfg.num_hybrid_layers)
        ]
        kv_v = [
            torch.zeros((1, cfg.kv_heads, cfg.capacity, cfg.head_dim), dtype=torch.bfloat16, device="cuda")
            for _ in range(cfg.num_hybrid_layers)
        ]
        conv_in = [
            torch.zeros((cfg.conv_dim, cfg.mamba_d_conv), dtype=torch.bfloat16, device="cuda")
            for _ in range(cfg.layers)
        ]
        conv_out = [torch.empty_like(t) for t in conv_in]
        ssm_in = [
            torch.zeros((cfg.n_mamba_heads, cfg.mamba_headdim, cfg.mamba_d_state), dtype=torch.float32, device="cuda")
            for _ in range(cfg.layers)
        ]
        ssm_out = [torch.empty_like(t) for t in ssm_in]
        logits_out = torch.empty((1, cfg.vocab), dtype=torch.float32, device="cuda")

        def run_trt_step(ctx, token_ids, write_idx, cached_decode: bool):
            n = len(token_ids)
            valid = write_idx + n
            active = min(cfg.capacity, ((valid + 31) // 32) * 32)
            t_tok = torch.tensor(token_ids, dtype=torch.int32, device="cuda")
            t_pos = torch.arange(write_idx, valid, dtype=torch.int32, device="cuda")
            t_wi = torch.tensor([write_idx], dtype=torch.int32, device="cuda")
            t_vl = torch.tensor([valid], dtype=torch.int32, device="cuda")
            t_kp = torch.arange(active, dtype=torch.int32, device="cuda")
            t_dec = torch.tensor([1 if cached_decode else 0], dtype=torch.int32, device="cuda")
            assert ctx.set_input_shape("token_id", (n,))
            assert ctx.set_input_shape("position_id", (n,))
            assert ctx.set_input_shape("key_positions", (active,))
            bindings = {
                "token_id": t_tok,
                "position_id": t_pos,
                "cache_write_indices": t_wi,
                "key_value_lengths": t_vl,
                "key_positions": t_kp,
                "is_cached_decode": t_dec,
                "logits": logits_out,
            }
            for h in range(cfg.num_hybrid_layers):
                bindings[f"cache_k_{h}"] = kv_k[h]
                bindings[f"present_k_{h}"] = kv_k[h]
                bindings[f"cache_v_{h}"] = kv_v[h]
                bindings[f"present_v_{h}"] = kv_v[h]
            for l_idx in range(cfg.layers):
                bindings[f"conv_state_{l_idx}"] = conv_in[l_idx]
                bindings[f"present_conv_{l_idx}"] = conv_out[l_idx]
                bindings[f"ssm_state_{l_idx}"] = ssm_in[l_idx]
                bindings[f"present_ssm_{l_idx}"] = ssm_out[l_idx]
            for name, buf in bindings.items():
                assert ctx.set_tensor_address(name, buf.data_ptr())
            assert ctx.execute_async_v3(stream.cuda_stream)
            stream.synchronize()
            for l_idx in range(cfg.layers):
                conv_in[l_idx].copy_(conv_out[l_idx])
                ssm_in[l_idx].copy_(ssm_out[l_idx])
            return logits_out.clone().cpu()

        # Prompt length 70 > PREFILL_CHUNK (64) to exercise multi-chunk prefill + bucket boundaries,
        # followed by 5 single-token decode steps.
        prompt = [1] + [(i * 13 + 5) % 120 + 3 for i in range(69)]
        assert len(prompt) > PREFILL_CHUNK
        offset = 0
        while offset < len(prompt):
            chunk = prompt[offset : offset + PREFILL_CHUNK]
            trt_logits = run_trt_step(ctx_prefill, chunk, offset, cached_decode=False)
            offset += len(chunk)

        # Compare against HF FP32 on the exact same BF16 weights.
        hf_fp32 = hf_model.to(device="cuda", dtype=torch.float32).eval()
        with torch.inference_mode():
            hf_out = hf_fp32(
                input_ids=torch.tensor([prompt], dtype=torch.long, device="cuda"),
                use_cache=True,
                logits_to_keep=1,
            )
            hf_logits = hf_out.logits[0, -1:].cpu()
            past = hf_out.past_key_values

        cos = torch.nn.functional.cosine_similarity(trt_logits, hf_logits, dim=-1).item()
        assert cos > 0.9999, f"Prefill multi-chunk cosine mismatch: {cos}"
        assert trt_logits.argmax().item() == hf_logits.argmax().item()

        next_tok = int(trt_logits.argmax().item())
        for step in range(5):
            trt_step = run_trt_step(ctx_decode, [next_tok], offset + step, cached_decode=True)
            with torch.inference_mode():
                hf_step_out = hf_fp32(
                    input_ids=torch.tensor([[next_tok]], dtype=torch.long, device="cuda"),
                    past_key_values=past,
                    use_cache=True,
                    logits_to_keep=1,
                )
                hf_step = hf_step_out.logits[0, -1:].cpu()
                past = hf_step_out.past_key_values
            step_cos = torch.nn.functional.cosine_similarity(trt_step, hf_step, dim=-1).item()
            assert step_cos > 0.9999, f"Decode step {step} cosine mismatch: {step_cos}"
            assert trt_step.argmax().item() == hf_step.argmax().item()
            next_tok = int(trt_step.argmax().item())

        # Direct causal-window + causal-mask test on _attention_masks + _attention with 2 queries
        # starting at index 3 and valid length 5 (so key 4 is active for both queries, yet the
        # causal mask must forbid query 0 at pos=3 from attending to key 4 while allowing query 1
        # at pos=4 to attend to key 4).
        from families.zamba2.graph import _Network, _attention, _attention_masks

        w_builder = trt.Builder(logger)
        w_settings = w_builder.create_builder_config()
        w_settings.builder_optimization_level = 1
        w_settings.clear_flag(trt.BuilderFlag.TF32)
        net_w = w_builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
        w_net = _Network(net_w)

        w_tok = net_w.add_input("w_tok", trt.int32, (2,))
        w_wi = net_w.add_input("w_wi", trt.int32, (1,))
        w_vl = net_w.add_input("w_vl", trt.int32, (1,))
        w_kp = net_w.add_input("w_kp", trt.int32, (6,))
        w_q = net_w.add_input("w_q", trt.bfloat16, (1, cfg.heads, 2, cfg.head_dim))
        w_k = net_w.add_input("w_k", trt.bfloat16, (1, cfg.kv_heads, 6, cfg.head_dim))
        w_v = net_w.add_input("w_v", trt.bfloat16, (1, cfg.kv_heads, 6, cfg.head_dim))
        w_masks = _attention_masks(w_net, w_tok, w_wi, w_vl, w_kp)
        w_ctx = _attention(w_net, cfg, w_q, w_k, w_v, w_masks)
        w_out_t = w_net.cast(w_ctx, trt.float32)
        w_out_t.name = "w_out"
        net_w.mark_output(w_out_t)
        w_plan = w_builder.build_serialized_network(net_w, w_settings)
        assert w_plan is not None
        w_eng = trt.Runtime(logger).deserialize_cuda_engine(w_plan)
        w_ctx_exec = w_eng.create_execution_context()

        q_val = torch.ones((1, cfg.heads, 2, cfg.head_dim), dtype=torch.bfloat16, device="cuda")
        k_val = torch.zeros((1, cfg.kv_heads, 6, cfg.head_dim), dtype=torch.bfloat16, device="cuda")
        v_val = torch.zeros((1, cfg.kv_heads, 6, cfg.head_dim), dtype=torch.bfloat16, device="cuda")
        # Row 3 (query 0's current token) and Row 4 (query 1's token, future for query 0) carry
        # strong distinct keys/values; Row 5 is past valid_length=5.
        k_val[:, :, :3, :] = 0.0
        k_val[:, :, 3, :] = 4.0
        k_val[:, :, 4, :] = 8.0
        k_val[:, :, 5, :] = 12.0
        v_val[:, :, :3, :] = 0.0
        v_val[:, :, 3, :] = 5.0
        v_val[:, :, 4, :] = -5.0
        v_val[:, :, 5, :] = 10.0

        def run_window(wi_v: int, vl_v: int) -> torch.Tensor:
            out_buf = torch.empty((1, cfg.heads, 2, cfg.head_dim), dtype=torch.float32, device="cuda")
            bufs = {
                "w_tok": torch.tensor([0, 0], dtype=torch.int32, device="cuda"),
                "w_wi": torch.tensor([wi_v], dtype=torch.int32, device="cuda"),
                "w_vl": torch.tensor([vl_v], dtype=torch.int32, device="cuda"),
                "w_kp": torch.arange(6, dtype=torch.int32, device="cuda"),
                "w_q": q_val,
                "w_k": k_val,
                "w_v": v_val,
                "w_out": out_buf,
            }
            for nm, bf in bufs.items():
                assert w_ctx_exec.set_tensor_address(nm, bf.data_ptr())
            assert w_ctx_exec.execute_async_v3(stream.cuda_stream)
            stream.synchronize()
            return out_buf.cpu()

        scale = (cfg.head_dim / 2.0) ** 0.5
        # Query 0 (pos=3) attends only to keys 0..3 -> key 3 dominates (value +5.0), NOT key 4 (-5.0).
        ref_q0 = (
            torch.softmax(
                (q_val[:, :, :1, :].float() @ k_val[:, :, :4, :].float().transpose(-1, -2)) / scale,
                dim=-1,
            )
            @ v_val[:, :, :4, :].float()
        ).cpu()
        # Query 1 (pos=4) attends to keys 0..4 -> key 4 dominates (value -5.0), NOT key 5 (+10.0).
        ref_q1 = (
            torch.softmax(
                (q_val[:, :, 1:2, :].float() @ k_val[:, :, :5, :].float().transpose(-1, -2)) / scale,
                dim=-1,
            )
            @ v_val[:, :, :5, :].float()
        ).cpu()
        ref_w = torch.cat([ref_q0, ref_q1], dim=2)
        healthy_w = run_window(3, 5)
        healthy_w_err = (healthy_w - ref_w).abs().max().item()
        assert healthy_w_err < 1e-3, f"Healthy 2-query causal window max_abs={healthy_w_err}"
        # Verify query 0 sees +5 (excluded active key 4) while query 1 sees -5 (included key 4).
        assert healthy_w[0, 0, 0, 0].item() > 4.0
        assert healthy_w[0, 0, 1, 0].item() < -4.0

        for label, wi_v, vl_v in (("window-1", 3, 4), ("window+1", 4, 6)):
            bad_w = run_window(wi_v, vl_v)
            bad_w_err = (bad_w - ref_w).abs().max().item()
            assert bad_w_err > 1.0, f"{label} did not fail bound: bad_err={bad_w_err}, healthy={healthy_w_err}"

        # Future overflowing V (+inf at key 4) and orthogonal huge future K (1e25 at key 4):
        # query 0 = [1e25, 2, 0, ...], key 3 = [0, 8, 0, ...] (moderate score 16 / sqrt(head_dim/2)),
        # masked future key 4 = [0, 0, 1e25, ...] (would underflow key 3's score by 8/1e25 if included
        # in query 0's scaling). Compare query 0 with and without the huge future key + +inf V.
        q_orth = torch.zeros_like(q_val)
        q_orth[:, :, 0, 0] = 1.0e25
        q_orth[:, :, 0, 1] = 2.0
        q_orth[:, :, 1, 2] = 1.0
        k_base = torch.zeros_like(k_val)
        k_base[:, :, 3, 1] = 8.0
        v_orth = torch.zeros_like(v_val)
        v_orth[:, :, 3, :] = 5.0
        v_orth[:, :, 4, :] = -5.0

        k_with_future = k_base.clone()
        k_with_future[:, :, 4, 2] = 1.0e25
        v_with_inf = v_orth.clone()
        v_with_inf[:, :, 4, :] = float("inf")

        def run_q0(k_in_buf: torch.Tensor, v_in_buf: torch.Tensor) -> torch.Tensor:
            out_b = torch.empty((1, cfg.heads, 2, cfg.head_dim), dtype=torch.float32, device="cuda")
            bufs_o = {
                "w_tok": torch.tensor([0, 0], dtype=torch.int32, device="cuda"),
                "w_wi": torch.tensor([3], dtype=torch.int32, device="cuda"),
                "w_vl": torch.tensor([5], dtype=torch.int32, device="cuda"),
                "w_kp": torch.arange(6, dtype=torch.int32, device="cuda"),
                "w_q": q_orth,
                "w_k": k_in_buf,
                "w_v": v_in_buf,
                "w_out": out_b,
            }
            for nm, bf in bufs_o.items():
                assert w_ctx_exec.set_tensor_address(nm, bf.data_ptr())
            assert w_ctx_exec.execute_async_v3(stream.cuda_stream)
            stream.synchronize()
            return out_b[:, :, :1, :].cpu()

        q0_base = run_q0(k_base, v_orth)
        q0_future = run_q0(k_with_future, v_with_inf)
        # Exact FP64 reference for query 0 across all heads and channels: scores on keys 0..3 are [0, 0, 0, 16 / scale].
        ref_orth_scores = torch.tensor([0.0, 0.0, 0.0, 16.0 / scale], dtype=torch.float64)
        ref_orth_val = (torch.softmax(ref_orth_scores, dim=-1)[-1] * 5.0).item()
        ref_orth_row = torch.full_like(q0_base, ref_orth_val)
        assert torch.isfinite(q0_future).all(), "Causally masked +inf future V produced NaN/Inf in query 0"
        assert (q0_base - ref_orth_row).abs().max().item() < 5e-2
        assert (q0_future - q0_base).abs().max().item() < 1e-4

        # Visible large-scale-ratio case: key 2 is visible to query 0 with orthogonal magnitude
        # 1e25 (Q0=[1e25, 2, 0, ...], K2=[0, 0, 1e25, ...], K3=[0, 8, 0, ...]).
        # Multiplying unit_score (~1e-25) by rel_k_scale (8/1e25) would underflow K3's score to 0
        # and yield 5/4 = 1.25 instead of ref_orth_val (~4.74).
        k_vis_huge = k_base.clone()
        k_vis_huge[:, :, 2, 2] = 1.0e25
        q0_vis_huge = run_q0(k_vis_huge, v_orth)
        assert (q0_vis_huge - ref_orth_row).abs().max().item() < 5e-2
        assert (q0_vis_huge - 1.25).abs().min().item() > 1.0

        # Below-floor time_step_min reference test: with dt_bias=-10 and time_step_min=0.5,
        # initial 1-token prefill (chunk-scan) applies the 0.5 floor while cached single-token
        # decode uses unfloored softplus(-10) ~= 4.54e-5.
        raw_dt = dict(raw)
        raw_dt["num_hidden_layers"] = 2
        raw_dt["layers_block_type"] = ["mamba", "hybrid"]
        raw_dt["num_mem_blocks"] = 1
        raw_dt["max_position_embeddings"] = 32
        raw_dt["time_step_min"] = 0.5
        cfg_dt = read_config(raw_dt, requested_capacity=32)
        hf_dt = Zamba2ForCausalLM(Zamba2Config(**raw_dt)).to(dtype=torch.bfloat16)
        with torch.no_grad():
            for name_p, param in hf_dt.named_parameters():
                if name_p.endswith("mamba.dt_bias"):
                    param.fill_(-10.0)
                elif name_p.endswith("mamba.A_log"):
                    param.fill_(0.0)
                elif name_p.endswith("mamba.D"):
                    param.fill_(0.0)
                elif name_p.endswith("weight") and param.ndim >= 2:
                    torch.nn.init.normal_(param, mean=0.0, std=0.18)
        hf_dt.tie_weights()
        hf_dt = hf_dt.eval()
        sd_dt = hf_dt.state_dict()
        weights_dt = {
            nm: sd_dt[nm].contiguous().view(torch.uint16).cpu().numpy()
            for nm in tensor_shapes(cfg_dt)
        }
        plan_dt = build_engine(cfg_dt, weights_dt, verbose=False)
        eng_dt = trt.Runtime(logger).deserialize_cuda_engine(plan_dt)
        ctx_dt_pre = eng_dt.create_execution_context()
        ctx_dt_dec = eng_dt.create_execution_context()
        assert ctx_dt_pre.set_optimization_profile_async(0, stream.cuda_stream)
        assert ctx_dt_dec.set_optimization_profile_async(1, stream.cuda_stream)
        stream.synchronize()

        def alloc_dt_states():
            return (
                [
                    torch.zeros((1, cfg_dt.kv_heads, cfg_dt.capacity, cfg_dt.head_dim), dtype=torch.bfloat16, device="cuda")
                    for _ in range(cfg_dt.num_hybrid_layers)
                ],
                [
                    torch.zeros((1, cfg_dt.kv_heads, cfg_dt.capacity, cfg_dt.head_dim), dtype=torch.bfloat16, device="cuda")
                    for _ in range(cfg_dt.num_hybrid_layers)
                ],
                [
                    torch.zeros((cfg_dt.conv_dim, cfg_dt.mamba_d_conv), dtype=torch.bfloat16, device="cuda")
                    for _ in range(cfg_dt.layers)
                ],
                [
                    torch.empty((cfg_dt.conv_dim, cfg_dt.mamba_d_conv), dtype=torch.bfloat16, device="cuda")
                    for _ in range(cfg_dt.layers)
                ],
                [
                    torch.zeros((cfg_dt.n_mamba_heads, cfg_dt.mamba_headdim, cfg_dt.mamba_d_state), dtype=torch.float32, device="cuda")
                    for _ in range(cfg_dt.layers)
                ],
                [
                    torch.empty((cfg_dt.n_mamba_heads, cfg_dt.mamba_headdim, cfg_dt.mamba_d_state), dtype=torch.float32, device="cuda")
                    for _ in range(cfg_dt.layers)
                ],
            )

        def step_dt(ctx, st, token_id: int, wi: int, cached_decode: bool) -> torch.Tensor:
            kk, kv, ci, co, si, so = st
            out = torch.empty((1, cfg_dt.vocab), dtype=torch.float32, device="cuda")
            assert ctx.set_input_shape("token_id", (1,))
            assert ctx.set_input_shape("position_id", (1,))
            assert ctx.set_input_shape("key_positions", (32,))
            b = {
                "token_id": torch.tensor([token_id], dtype=torch.int32, device="cuda"),
                "position_id": torch.tensor([wi], dtype=torch.int32, device="cuda"),
                "cache_write_indices": torch.tensor([wi], dtype=torch.int32, device="cuda"),
                "key_value_lengths": torch.tensor([wi + 1], dtype=torch.int32, device="cuda"),
                "key_positions": torch.arange(32, dtype=torch.int32, device="cuda"),
                "is_cached_decode": torch.tensor([1 if cached_decode else 0], dtype=torch.int32, device="cuda"),
                "logits": out,
            }
            for h in range(cfg_dt.num_hybrid_layers):
                b[f"cache_k_{h}"] = kk[h]
                b[f"present_k_{h}"] = kk[h]
                b[f"cache_v_{h}"] = kv[h]
                b[f"present_v_{h}"] = kv[h]
            for li in range(cfg_dt.layers):
                b[f"conv_state_{li}"] = ci[li]
                b[f"present_conv_{li}"] = co[li]
                b[f"ssm_state_{li}"] = si[li]
                b[f"present_ssm_{li}"] = so[li]
            for nm, bf in b.items():
                assert ctx.set_tensor_address(nm, bf.data_ptr())
            assert ctx.execute_async_v3(stream.cuda_stream)
            stream.synchronize()
            for li in range(cfg_dt.layers):
                ci[li].copy_(co[li])
                si[li].copy_(so[li])
            return out.clone().cpu()

        hf_dt_fp32 = hf_dt.to(device="cuda", dtype=torch.float32).eval()
        st_trt = alloc_dt_states()
        st_pre_wrong = alloc_dt_states()
        # Step 0: 1-token initial prefill (chunk-scan -> applies time_step_min=0.5 floor).
        trt_pre1 = step_dt(ctx_dt_pre, st_trt, 1, 0, cached_decode=False)
        trt_pre1_unfloored = step_dt(ctx_dt_pre, st_pre_wrong, 1, 0, cached_decode=True)
        with torch.inference_mode():
            hf_pre1_out = hf_dt_fp32(
                input_ids=torch.tensor([[1]], dtype=torch.long, device="cuda"),
                use_cache=True,
            )
            hf_pre1 = hf_pre1_out.logits[0, -1:].cpu()
            past_dt = hf_pre1_out.past_key_values
        pre1_scale = max(1.0, hf_pre1.abs().max().item())
        pre1_err = (trt_pre1 - hf_pre1).abs().max().item() / pre1_scale
        wrong_pre1_err = (trt_pre1_unfloored - hf_pre1).abs().max().item() / pre1_scale
        assert pre1_err < 4e-2, f"1-token initial prefill dt floor mismatch: {pre1_err}"
        assert wrong_pre1_err > 4e-2, (
            f"Unfloored 1-token prefill must fail the 4e-2 bound: "
            f"floored_err={pre1_err}, unfloored_err={wrong_pre1_err}"
        )

        # Step 1: cached single-token decode (unfloored softplus(-10) ~= 4.54e-5).
        st_wrong = tuple([t.clone() for t in grp] for grp in st_trt)
        trt_dec1 = step_dt(ctx_dt_dec, st_trt, 7, 1, cached_decode=True)
        trt_dec1_floored = step_dt(ctx_dt_dec, st_wrong, 7, 1, cached_decode=False)
        with torch.inference_mode():
            hf_dec1 = hf_dt_fp32(
                input_ids=torch.tensor([[7]], dtype=torch.long, device="cuda"),
                past_key_values=past_dt,
                use_cache=True,
            ).logits[0, -1:].cpu()
        dec1_scale = max(1.0, hf_dec1.abs().max().item())
        dec1_err = (trt_dec1 - hf_dec1).abs().max().item() / dec1_scale
        wrong_dec1_err = (trt_dec1_floored - hf_dec1).abs().max().item() / dec1_scale
        assert dec1_err < 4e-2, f"Cached decode unfloored dt mismatch: {dec1_err}"
        assert wrong_dec1_err > 4e-2, (
            f"Floored decode must fail the 4e-2 healthy bound: "
            f"unfloored_err={dec1_err}, floored_err={wrong_dec1_err}"
        )
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32

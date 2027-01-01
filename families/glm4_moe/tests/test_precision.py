# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math

import numpy as np
import pytest

from tools.variant_coverage import covers_variant


@pytest.mark.trt
@covers_variant(precision="bf16")
def test_rms_norm_stays_finite_when_bf16_input_would_overflow_fp32_squares():
    import tensorrt as trt
    import torch

    from families.glm4_moe.graph import _Network
    from families.glm4_moe.weights import BF16

    assert torch.cuda.is_available()
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    config = builder.create_builder_config()
    source = network.add_input("input", trt.bfloat16, (2, 4))
    graph = _Network(network)
    result = graph.rms_norm(source, np.ones(4, dtype=BF16), 1e-5, axis=1)
    result.name = "output"
    network.mark_output(result)
    plan = builder.build_serialized_network(network, config)
    assert plan is not None
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    assert engine is not None
    context = engine.create_execution_context()
    x = torch.tensor(
        [[0.5, -1.0, 2.0, -0.25], [1e20, -2e20, 3e20, -4e20]],
        device="cuda",
        dtype=torch.bfloat16,
    )
    y = torch.empty_like(x)
    assert context.set_tensor_address("input", x.data_ptr())
    assert context.set_tensor_address("output", y.data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()

    values = x.double()
    expected = (values * torch.rsqrt(values.square().mean(dim=-1, keepdim=True) + 1e-5)).to(
        torch.bfloat16
    )
    widened = x.float()
    old = widened * torch.rsqrt(widened.square().mean(dim=-1, keepdim=True) + 1e-5)
    assert torch.count_nonzero(old[1]).item() == 0
    assert torch.equal(y, expected)


@pytest.mark.trt
@pytest.mark.parametrize(
    "head_dim,magnitude",
    [(16, 8e18), (8, 8e18), (128, 4e18)],
)
def test_attention_scales_large_queries_before_fp32_accumulation(head_dim, magnitude):
    import tensorrt as trt
    import torch

    from families.glm4_moe.graph import _Network, _attention_scores

    assert torch.cuda.is_available()
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    config = builder.create_builder_config()
    config.clear_flag(trt.BuilderFlag.TF32)
    query = network.add_input("query", trt.bfloat16, (1, 1, 1, 1, head_dim))
    keys = network.add_input("keys", trt.bfloat16, (1, 1, 1, 2, head_dim))
    graph = _Network(network)
    result = _attention_scores(graph, query, keys, head_dim)
    result.name = "scores"
    network.mark_output(result)
    plan = builder.build_serialized_network(network, config)
    assert plan is not None
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    assert engine is not None
    context = engine.create_execution_context()

    x = torch.full((1, 1, 1, 1, head_dim), magnitude, dtype=torch.bfloat16, device="cuda")
    k = torch.cat((x, -x), dim=-2).contiguous()
    scale = 1.0 / math.sqrt(head_dim)
    old = (x.float() @ k.float().transpose(-1, -2)) * scale
    expected = ((x.double() * scale) @ k.double().transpose(-1, -2)).float()
    y = torch.empty_like(expected)
    assert context.set_tensor_address("query", x.data_ptr())
    assert context.set_tensor_address("keys", k.data_ptr())
    assert context.set_tensor_address("scores", y.data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    assert torch.isinf(old).all().item()
    assert torch.isfinite(y).all().item()
    torch.testing.assert_close(y, expected, rtol=1e-6, atol=0)


@pytest.mark.trt
def test_attention_scores_cancel_large_opposite_products_without_overflow():
    import tensorrt as trt
    import torch

    from families.glm4_moe.graph import _Network, _attention_scores

    assert torch.cuda.is_available()
    head_dim = 16
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    config = builder.create_builder_config()
    config.clear_flag(trt.BuilderFlag.TF32)
    query = network.add_input("query", trt.bfloat16, (1, 1, 1, 1, head_dim))
    keys = network.add_input("keys", trt.bfloat16, (1, 1, 1, 1, head_dim))
    net = _Network(network)
    result = _attention_scores(net, query, keys, head_dim)
    result.name = "scores"
    network.mark_output(result)
    plan = builder.build_serialized_network(network, config)
    assert plan is not None
    ctx = trt.Runtime(logger).deserialize_cuda_engine(plan).create_execution_context()
    q = torch.zeros((1, 1, 1, 1, head_dim), dtype=torch.bfloat16, device="cuda")
    k = torch.zeros((1, 1, 1, 1, head_dim), dtype=torch.bfloat16, device="cuda")
    q[..., 0] = 2.0**100
    q[..., 1] = 2.0**100
    k[..., 0] = 2.0**60
    k[..., 1] = -(2.0**60)
    y = torch.empty((1, 1, 1, 1, 1), dtype=torch.float32, device="cuda")
    assert ctx.set_tensor_address("query", q.data_ptr())
    assert ctx.set_tensor_address("keys", k.data_ptr())
    assert ctx.set_tensor_address("scores", y.data_ptr())
    assert ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    assert torch.isfinite(y).all().item()
    assert y.item() == 0.0

    # Mixed-magnitude channels: q=[2^100, 2^-100, 0...], k=[0, 2^100, 0...] -> 1.0 / sqrt(16) = 0.25.
    q2 = torch.zeros((1, 1, 1, 1, head_dim), dtype=torch.bfloat16, device="cuda")
    k2 = torch.zeros((1, 1, 1, 1, head_dim), dtype=torch.bfloat16, device="cuda")
    q2[..., 0] = 2.0**100
    q2[..., 1] = 2.0**-100
    k2[..., 1] = 2.0**100
    y2 = torch.empty((1, 1, 1, 1, 1), dtype=torch.float32, device="cuda")
    assert ctx.set_tensor_address("query", q2.data_ptr())
    assert ctx.set_tensor_address("keys", k2.data_ptr())
    assert ctx.set_tensor_address("scores", y2.data_ptr())
    assert ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    assert torch.isfinite(y2).all().item()
    torch.testing.assert_close(y2.cpu(), torch.full((1, 1, 1, 1, 1), 0.25), rtol=1e-5, atol=1e-6)

    # Cross-band cancellation: Q=[2^100, 2^49, 0...], K=[2^70, -2^121, 0...] -> 2^170 - 2^170 = 0.0.
    q3 = torch.zeros((1, 1, 1, 1, head_dim), dtype=torch.bfloat16, device="cuda")
    k3 = torch.zeros((1, 1, 1, 1, head_dim), dtype=torch.bfloat16, device="cuda")
    q3[..., 0] = 2.0**100
    q3[..., 1] = 2.0**49
    k3[..., 0] = 2.0**70
    k3[..., 1] = -(2.0**121)
    y3 = torch.empty((1, 1, 1, 1, 1), dtype=torch.float32, device="cuda")
    assert ctx.set_tensor_address("query", q3.data_ptr())
    assert ctx.set_tensor_address("keys", k3.data_ptr())
    assert ctx.set_tensor_address("scores", y3.data_ptr())
    assert ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    assert torch.isfinite(y3).all().item()
    assert y3.item() == 0.0


@pytest.mark.trt
@pytest.mark.parametrize(("n_group", "topk_group"), [(1, 1), (4, 2)])
def test_router_matches_transformers_sigmoid_bias_and_group_routing(n_group, topk_group):
    import tensorrt as trt
    import torch

    from families.glm4_moe.config import Glm4MoeConfig
    from families.glm4_moe.graph import _Network, _route_tokens
    from families.glm4_moe.weights import BF16, MoeWeights

    assert torch.cuda.is_available()
    rng = np.random.default_rng(42)
    hidden_size = 16
    n_experts = 16
    top_k = 4
    gate_w = rng.normal(0.0, 0.25, size=(n_experts, hidden_size)).astype(np.float32).astype(BF16)
    bias = rng.normal(0.0, 0.5, size=(n_experts,)).astype(np.float32)

    cfg = Glm4MoeConfig(
        vocab_size=32,
        hidden_size=hidden_size,
        intermediate_size=16,
        moe_intermediate_size=8,
        num_hidden_layers=1,
        first_k_dense_replace=0,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        max_position_embeddings=16,
        rms_norm_eps=1e-5,
        rope_theta=10000.0,
        rotary_dim=4,
        attention_bias=False,
        use_qk_norm=False,
        tie_word_embeddings=False,
        n_routed_experts=n_experts,
        n_shared_experts=0,
        num_experts_per_tok=top_k,
        n_group=n_group,
        topk_group=topk_group,
        norm_topk_prob=True,
        routed_scaling_factor=1.5,
        num_nextn_predict_layers=0,
        eos_token_ids=(0,),
    )
    moe = MoeWeights(
        gate_weight=gate_w,
        e_score_correction_bias=bias,
        experts_gate_up=np.zeros((1,), dtype=BF16),
        experts_down=np.zeros((1,), dtype=BF16),
        shared_experts=None,
    )

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    builder_config = builder.create_builder_config()
    builder_config.clear_flag(trt.BuilderFlag.TF32)
    net = _Network(network)
    inp = network.add_input("normed", trt.bfloat16, (1, hidden_size))
    indices, weights = _route_tokens(net, cfg, inp, moe)
    indices.name = "indices"
    weights.name = "weights"
    network.mark_output(indices)
    network.mark_output(weights)
    plan = builder.build_serialized_network(network, builder_config)
    assert plan is not None
    engine = trt.Runtime(logger).deserialize_cuda_engine(plan)
    context = engine.create_execution_context()

    x = torch.from_numpy(rng.normal(0.0, 1.0, size=(1, hidden_size)).astype(np.float32)).to(
        device="cuda", dtype=torch.bfloat16
    )
    out_idx = torch.empty((top_k,), dtype=torch.int32, device="cuda")
    out_w = torch.empty((top_k, 1, 1), dtype=torch.float32, device="cuda")
    assert context.set_tensor_address("normed", x.data_ptr())
    assert context.set_tensor_address("indices", out_idx.data_ptr())
    assert context.set_tensor_address("weights", out_w.data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()

    # Reference router adapted from Hugging Face Transformers v5.2.0 Glm4MoeMoE
    # (Copyright 2025 ZhipuAI Inc. and HuggingFace Inc., Apache-2.0; see families/glm4_moe/NOTICE).
    w_t = torch.from_numpy(gate_w.astype(np.float32)).cuda()
    b_t = torch.from_numpy(bias).cuda()
    scores = torch.sigmoid(torch.nn.functional.linear(x.float(), w_t))
    choice = scores + b_t
    if n_group > 1 and topk_group < n_group:
        gs = choice.view(1, n_group, n_experts // n_group).topk(2, dim=-1)[0].sum(dim=-1)
        gi = gs.topk(topk_group, dim=-1)[1]
        gm = torch.zeros_like(gs)
        gm.scatter_(1, gi, 1.0)
        sm = gm.unsqueeze(-1).expand(1, n_group, n_experts // n_group).reshape(1, n_experts)
        choice = choice.masked_fill(~sm.bool(), 0.0)
    ref_idx = choice.topk(top_k, dim=-1)[1].squeeze(0)
    ref_w = scores.squeeze(0)[ref_idx]
    ref_w = ref_w / (ref_w.sum() + 1e-20) * cfg.routed_scaling_factor

    assert out_idx.tolist() == ref_idx.tolist()
    torch.testing.assert_close(out_w.view(-1), ref_w, rtol=1e-5, atol=1e-6)


@pytest.mark.trt
def test_partial_non_interleaved_rope_matches_transformers():
    import tensorrt as trt
    import torch

    from families.glm4_moe.config import Glm4MoeConfig
    from families.glm4_moe.graph import _Network, _rope
    from families.glm4_moe.rope import rope_tables
    from families.glm4_moe.weights import BF16

    assert torch.cuda.is_available()
    cfg = Glm4MoeConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=16,
        moe_intermediate_size=8,
        num_hidden_layers=1,
        first_k_dense_replace=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        max_position_embeddings=32,
        rms_norm_eps=1e-5,
        rope_theta=1000000.0,
        rotary_dim=8,
        attention_bias=False,
        use_qk_norm=False,
        tie_word_embeddings=False,
        n_routed_experts=2,
        n_shared_experts=0,
        num_experts_per_tok=1,
        n_group=1,
        topk_group=1,
        norm_topk_prob=True,
        routed_scaling_factor=1.0,
        num_nextn_predict_layers=0,
        eos_token_ids=(0,),
    )
    cos_f32, sin_f32 = rope_tables(cfg, 32)
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    builder_config = builder.create_builder_config()
    net = _Network(network)
    inp = network.add_input("x", trt.bfloat16, (1, 2, 1, 16))
    pos = network.add_input("pos", trt.int32, (1, 1))
    out = _rope(
        net, inp, net.constant(cos_f32.astype(BF16)), net.constant(sin_f32.astype(BF16)), pos, 8
    )
    out.name = "out"
    network.mark_output(out)
    plan = builder.build_serialized_network(network, builder_config)
    assert plan is not None
    engine = trt.Runtime(logger).deserialize_cuda_engine(plan)
    context = engine.create_execution_context()

    torch.manual_seed(0)
    x = torch.randn((1, 2, 1, 16), dtype=torch.bfloat16, device="cuda")
    p = torch.tensor([[17]], dtype=torch.int32, device="cuda")
    y = torch.empty_like(x)
    assert context.set_tensor_address("x", x.data_ptr())
    assert context.set_tensor_address("pos", p.data_ptr())
    assert context.set_tensor_address("out", y.data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()

    # Compute position-17 RoPE frequencies independently of rope_tables (theta=1_000_000, rotary_dim=8).
    inv_freq = 1.0 / (1_000_000.0 ** (torch.arange(0, 8, 2, dtype=torch.float64) / 8.0))
    angles = 17.0 * inv_freq
    cos = torch.cos(angles).to(device="cuda", dtype=torch.bfloat16)
    sin = torch.sin(angles).to(device="cuda", dtype=torch.bfloat16)
    cos_full = torch.cat((cos, cos), dim=-1).view(1, 1, 1, 8)
    sin_full = torch.cat((sin, sin), dim=-1).view(1, 1, 1, 8)
    x_rot, x_pass = x[..., :8], x[..., 8:]
    rot_half = torch.cat((-x_rot[..., 4:], x_rot[..., :4]), dim=-1)
    expected = torch.cat(((x_rot * cos_full) + (rot_half * sin_full), x_pass), dim=-1)
    torch.testing.assert_close(y, expected, rtol=1e-2, atol=1e-2)
    assert torch.equal(y[..., 8:], x_pass)


@pytest.mark.trt
def test_rms_norm_stays_finite_when_epsilon_near_fp32_max():
    import tensorrt as trt
    import torch

    from families.glm4_moe.graph import _Network
    from families.glm4_moe.weights import BF16

    assert torch.cuda.is_available()
    eps = 3.0e38
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    config = builder.create_builder_config()
    source = network.add_input("input", trt.bfloat16, (1, 4))
    graph = _Network(network)
    result = graph.rms_norm(source, np.ones(4, dtype=BF16), eps, axis=1)
    result.name = "output"
    network.mark_output(result)
    plan = builder.build_serialized_network(network, config)
    assert plan is not None
    engine = trt.Runtime(logger).deserialize_cuda_engine(plan)
    context = engine.create_execution_context()

    x = torch.tensor([[1.0e19, -2.0e19, 3.0e19, -1.5e19]], device="cuda", dtype=torch.bfloat16)
    y = torch.empty_like(x)
    assert context.set_tensor_address("input", x.data_ptr())
    assert context.set_tensor_address("output", y.data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()

    xd = x.double()
    expected = (xd * torch.rsqrt(xd.square().mean(dim=-1, keepdim=True) + eps)).to(torch.bfloat16)
    naive = (x.float() * torch.rsqrt(x.float().square().mean(dim=-1, keepdim=True) + eps)).to(
        torch.bfloat16
    )
    assert torch.count_nonzero(naive).item() == 0
    assert torch.count_nonzero(y).item() == 4
    assert torch.equal(y, expected)


@pytest.mark.trt
def test_lm_head_fp32_projection_breaks_bf16_near_ties():
    import tensorrt as trt
    import torch

    from families.glm4_moe.config import Glm4MoeConfig
    from families.glm4_moe.graph import build_head_engine
    from families.glm4_moe.weights import BF16

    assert torch.cuda.is_available()
    cfg = Glm4MoeConfig(
        vocab_size=2,
        hidden_size=4,
        intermediate_size=4,
        moe_intermediate_size=4,
        num_hidden_layers=1,
        first_k_dense_replace=1,
        num_attention_heads=1,
        num_key_value_heads=1,
        head_dim=4,
        max_position_embeddings=8,
        rms_norm_eps=1e-5,
        rope_theta=10000.0,
        rotary_dim=2,
        attention_bias=False,
        use_qk_norm=False,
        tie_word_embeddings=False,
        n_routed_experts=1,
        n_shared_experts=0,
        num_experts_per_tok=1,
        n_group=1,
        topk_group=1,
        norm_topk_prob=True,
        routed_scaling_factor=1.0,
        num_nextn_predict_layers=0,
        eos_token_ids=(0,),
    )
    final_norm = np.ones(4, dtype=BF16)
    # Row 0 sums to 1024.0; row 1 sums to 1024.0 + 0.5 = 1024.5, which rounds to 1024.0 in BF16.
    lm_head = np.array([[1024.0, 0.0, 0.0, 0.0], [1024.0, 0.5, 0.0, 0.0]], dtype=np.float32).astype(
        BF16
    )
    plan = build_head_engine(cfg, final_norm, lm_head, verbose=False)
    assert plan is not None
    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(plan)
    context = engine.create_execution_context()

    x = torch.tensor([[1.0, 1.0, 1.0, 1.0]], device="cuda", dtype=torch.bfloat16)
    logits = torch.empty((1, 2), device="cuda", dtype=torch.float32)
    assert context.set_tensor_address("hidden", x.data_ptr())
    assert context.set_tensor_address("logits", logits.data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()

    assert logits[0, 1].item() > logits[0, 0].item()
    assert int(logits.argmax().item()) == 1
    assert torch.tensor(logits[0, 0].item(), dtype=torch.bfloat16) == torch.tensor(
        logits[0, 1].item(), dtype=torch.bfloat16
    )


@pytest.mark.trt
def test_causal_mask_and_kv_cache_match_fp32_every_row_and_reject_shifts():
    import tensorrt as trt
    import torch

    from families.glm4_moe.config import Glm4MoeConfig
    from families.glm4_moe.graph import build_layer_engine
    from families.glm4_moe.rope import rope_tables
    from families.glm4_moe.weights import BF16, LayerWeights, MlpWeights

    assert torch.cuda.is_available()
    rng = np.random.default_rng(7)
    max_cache = 8
    cfg = Glm4MoeConfig(
        vocab_size=16,
        hidden_size=16,
        intermediate_size=24,
        moe_intermediate_size=8,
        num_hidden_layers=1,
        first_k_dense_replace=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=max_cache,
        rms_norm_eps=1e-5,
        rope_theta=10000.0,
        rotary_dim=4,
        attention_bias=True,
        use_qk_norm=False,
        tie_word_embeddings=False,
        n_routed_experts=2,
        n_shared_experts=0,
        num_experts_per_tok=1,
        n_group=1,
        topk_group=1,
        norm_topk_prob=True,
        routed_scaling_factor=1.0,
        num_nextn_predict_layers=0,
        eos_token_ids=(0,),
    )

    def bf16_rand(*shape):
        return rng.normal(0.0, 0.25, size=shape).astype(np.float32).astype(BF16)

    lw = LayerWeights(
        input_norm=np.ones(16, dtype=BF16),
        post_attention_norm=np.ones(16, dtype=BF16),
        q_proj=bf16_rand(32, 16),
        k_proj=bf16_rand(16, 16),
        v_proj=bf16_rand(16, 16),
        o_proj=bf16_rand(16, 32),
        q_bias=bf16_rand(32),
        k_bias=bf16_rand(16),
        v_bias=bf16_rand(16),
        q_norm=None,
        k_norm=None,
        dense_mlp=MlpWeights(
            gate_proj=bf16_rand(24, 16),
            up_proj=bf16_rand(24, 16),
            down_proj=bf16_rand(16, 24),
        ),
        moe=None,
    )
    cos_f32, sin_f32 = rope_tables(cfg, max_cache)
    cos_bf16, sin_bf16 = cos_f32.astype(BF16), sin_f32.astype(BF16)
    xs = [
        torch.from_numpy(bf16_rand(1, 16).view(np.uint16)).view(torch.bfloat16).cuda()
        for _ in range(max_cache)
    ]

    # FP32 reference over the exact BF16 weights through the final cache position.
    def to_f32(arr: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(arr.astype(np.float32)).cuda()

    def rms_f32(t: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return w * (t * torch.rsqrt(t.square().mean(dim=-1, keepdim=True) + cfg.rms_norm_eps))

    ref_inv_freq = 1.0 / (
        cfg.rope_theta ** (torch.arange(0, cfg.rotary_dim, 2, dtype=torch.float64) / cfg.rotary_dim)
    )

    def rope_f32(t: torch.Tensor, pos: int) -> torch.Tensor:
        angles = float(pos) * ref_inv_freq
        c = torch.cos(angles).to(device="cuda", dtype=torch.float32)
        s = torch.sin(angles).to(device="cuda", dtype=torch.float32)
        cf = torch.cat((c, c), dim=-1).view(1, 1, 1, 4)
        sf = torch.cat((s, s), dim=-1).view(1, 1, 1, 4)
        rot, pas = t[..., :4], t[..., 4:]
        rh = torch.cat((-rot[..., 2:], rot[..., :2]), dim=-1)
        return torch.cat((rot * cf + rh * sf, pas), dim=-1)

    ref_k = torch.zeros((1, 2, max_cache, 8), dtype=torch.float32, device="cuda")
    ref_v = torch.zeros((1, 2, max_cache, 8), dtype=torch.float32, device="cuda")
    ref_rows = []
    for pos in range(max_cache):
        h = xs[pos].float()
        n = rms_f32(h, to_f32(lw.input_norm))
        q = rope_f32(
            torch.nn.functional.linear(n, to_f32(lw.q_proj), to_f32(lw.q_bias)).view(1, 4, 1, 8),
            pos,
        )
        k = rope_f32(
            torch.nn.functional.linear(n, to_f32(lw.k_proj), to_f32(lw.k_bias)).view(1, 2, 1, 8),
            pos,
        )
        v = torch.nn.functional.linear(n, to_f32(lw.v_proj), to_f32(lw.v_bias)).view(1, 2, 1, 8)
        ref_k[:, :, pos : pos + 1, :] = k
        ref_v[:, :, pos : pos + 1, :] = v
        k_rep = ref_k[:, :, : pos + 1, :].repeat_interleave(2, dim=1)
        v_rep = ref_v[:, :, : pos + 1, :].repeat_interleave(2, dim=1)
        scores = torch.matmul(q, k_rep.transpose(-1, -2)) / math.sqrt(8)
        probs = torch.softmax(scores, dim=-1)
        ctx = torch.matmul(probs, v_rep).view(1, 32)
        h = h + torch.nn.functional.linear(ctx, to_f32(lw.o_proj))
        n2 = rms_f32(h, to_f32(lw.post_attention_norm))
        g = torch.nn.functional.silu(torch.nn.functional.linear(n2, to_f32(lw.dense_mlp.gate_proj)))
        u = torch.nn.functional.linear(n2, to_f32(lw.dense_mlp.up_proj))
        h = h + torch.nn.functional.linear(g * u, to_f32(lw.dense_mlp.down_proj))
        ref_rows.append(h)

    def run_engine(mask_shift: int) -> list[torch.Tensor]:
        plan = build_layer_engine(
            cfg,
            0,
            lw,
            cos_bf16,
            sin_bf16,
            max_cache_length=max_cache,
            verbose=False,
            _mask_shift=mask_shift,
        )
        assert plan is not None
        eng = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(plan)
        ctx = eng.create_execution_context()
        # Pre-fill cache with non-zero sentinel values so a +1 mask shift reads stale future rows.
        ck = torch.full((1, 2, max_cache, 8), 3.0, dtype=torch.bfloat16, device="cuda")
        cv = torch.full((1, 2, max_cache, 8), -3.0, dtype=torch.bfloat16, device="cuda")
        outs = []
        for pos in range(max_cache):
            p = torch.tensor([pos], dtype=torch.int32, device="cuda")
            hout = torch.empty((1, 16), dtype=torch.bfloat16, device="cuda")
            assert ctx.set_tensor_address("hidden", xs[pos].data_ptr())
            assert ctx.set_tensor_address("position_id", p.data_ptr())
            assert ctx.set_tensor_address("cache_k", ck.data_ptr())
            assert ctx.set_tensor_address("cache_v", cv.data_ptr())
            assert ctx.set_tensor_address("hidden_out", hout.data_ptr())
            assert ctx.set_tensor_address("present_k", ck.data_ptr())
            assert ctx.set_tensor_address("present_v", cv.data_ptr())
            assert ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
            torch.cuda.synchronize()
            outs.append(hout.float())
        return outs

    healthy = run_engine(0)
    for row_idx, (actual_row, ref_row) in enumerate(zip(healthy, ref_rows, strict=True)):
        assert torch.isfinite(actual_row).all(), f"healthy row {row_idx} is non-finite"
        assert torch.isfinite(ref_row).all(), f"reference row {row_idx} is non-finite"
        row_err = (actual_row - ref_row).abs().max().item()
        # The output is BF16, and two correct BF16 GEMMs may round products at different points.
        # Allow 3 BF16 ulps of the row magnitude (8 mantissa bits), never less than 2e-2.
        row_mag = ref_row.abs().max().item()
        bf16_ulp = 2.0 ** (math.floor(math.log2(row_mag)) - 7) if row_mag > 0 else 0.0
        row_tol = max(2e-2, 3.0 * bf16_ulp)
        assert row_err < row_tol, (
            f"healthy causal mask row {row_idx} diff too large: {row_err} (limit {row_tol})"
        )

    minus_one = run_engine(-1)
    assert not torch.isfinite(minus_one[0]).all(), "shift=-1 row 0 should mask all keys"
    valid_minus_err = max(
        (a - b).abs().max().item() for a, b in zip(minus_one[1:], ref_rows[1:], strict=True)
    )
    assert valid_minus_err > 1e-1, f"shift=-1 valid rows unexpectedly matched: {valid_minus_err}"

    plus_one = run_engine(+1)
    valid_plus_err = max(
        (a - b).abs().max().item() for a, b in zip(plus_one[:-1], ref_rows[:-1], strict=True)
    )
    assert valid_plus_err > 1e-1, f"shift=+1 valid rows unexpectedly matched: {valid_plus_err}"


@pytest.mark.trt
def test_swiglu_and_down_projection_stay_in_fp32_and_scale_large_activations():
    import tensorrt as trt
    import torch

    from families.glm4_moe.config import Glm4MoeConfig
    from families.glm4_moe.graph import _Network, _dense_mlp, _moe_mlp
    from families.glm4_moe.weights import BF16, MlpWeights, MoeWeights

    assert torch.cuda.is_available()
    # 1. Precision: silu(1.0) * 2048 = 1497.208 in FP32 vs 1496.0 in BF16; subtracting 1496.0 leaves ~1.21 vs 0.
    mlp = MlpWeights(
        gate_proj=np.array([[1.0, 0.0], [64.0, 0.0]], dtype=np.float32).astype(BF16),
        up_proj=np.array([[2048.0, 0.0], [-23.375, 0.0]], dtype=np.float32).astype(BF16),
        down_proj=np.array([[1.0, 1.0], [0.0, 0.0]], dtype=np.float32).astype(BF16),
    )
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    config = builder.create_builder_config()
    config.clear_flag(trt.BuilderFlag.TF32)
    net = _Network(network)
    inp = network.add_input("normed", trt.bfloat16, (1, 2))
    out = _dense_mlp(net, inp, mlp)
    out.name = "out"
    network.mark_output(out)
    plan = builder.build_serialized_network(network, config)
    assert plan is not None
    engine = trt.Runtime(logger).deserialize_cuda_engine(plan)
    context = engine.create_execution_context()

    x = torch.tensor([[1.0, 0.0]], device="cuda", dtype=torch.bfloat16)
    y = torch.empty_like(x)
    assert context.set_tensor_address("normed", x.data_ptr())
    assert context.set_tensor_address("out", y.data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()

    g = torch.nn.functional.linear(
        x.float(), torch.from_numpy(mlp.gate_proj.astype(np.float32)).cuda()
    )
    u = torch.nn.functional.linear(
        x.float(), torch.from_numpy(mlp.up_proj.astype(np.float32)).cuda()
    )
    down_w = torch.from_numpy(mlp.down_proj.astype(np.float32)).cuda()
    old_bf16 = torch.nn.functional.linear(
        (torch.nn.functional.silu(g).to(torch.bfloat16) * u.to(torch.bfloat16)).float(),
        down_w,
    ).to(torch.bfloat16)
    ref_fp32 = torch.nn.functional.linear(torch.nn.functional.silu(g) * u, down_w).to(
        torch.bfloat16
    )
    assert abs(old_bf16[0, 0].item() - ref_fp32[0, 0].item()) > 1.0
    assert torch.equal(y, ref_fp32)

    # 2. Overflow: gate ~ 1e20, up ~ 1e20, down ~ 1e-20 stays finite in BOTH dense and routed MoE.
    big_mlp = MlpWeights(
        gate_proj=np.array([[1.0, 0.0]], dtype=np.float32).astype(BF16),
        up_proj=np.array([[1.0, 0.0]], dtype=np.float32).astype(BF16),
        down_proj=np.array([[1e-20], [0.0]], dtype=np.float32).astype(BF16),
    )
    cfg = Glm4MoeConfig(
        vocab_size=8,
        hidden_size=2,
        intermediate_size=1,
        moe_intermediate_size=1,
        num_hidden_layers=1,
        first_k_dense_replace=0,
        num_attention_heads=1,
        num_key_value_heads=1,
        head_dim=2,
        max_position_embeddings=4,
        rms_norm_eps=1e-5,
        rope_theta=10000.0,
        rotary_dim=2,
        attention_bias=False,
        use_qk_norm=False,
        tie_word_embeddings=False,
        n_routed_experts=1,
        n_shared_experts=0,
        num_experts_per_tok=1,
        n_group=1,
        topk_group=1,
        norm_topk_prob=True,
        routed_scaling_factor=1.0,
        num_nextn_predict_layers=0,
        eos_token_ids=(0,),
    )
    big_moe = MoeWeights(
        gate_weight=np.array([[0.0, 0.0]], dtype=np.float32).astype(BF16),
        e_score_correction_bias=np.array([0.0], dtype=np.float32),
        experts_gate_up=np.array([[[1.0, 0.0], [1.0, 0.0]]], dtype=np.float32).astype(BF16),
        experts_down=np.array([[[1e-20], [0.0]]], dtype=np.float32).astype(BF16),
        shared_experts=None,
    )
    for label, build_fn in (
        ("dense", lambda n, i: _dense_mlp(n, i, big_mlp)),
        ("moe", lambda n, i: _moe_mlp(n, cfg, i, big_moe)),
    ):
        net2 = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
        g2 = _Network(net2)
        in2 = net2.add_input("normed", trt.bfloat16, (1, 2))
        o2 = build_fn(g2, in2)
        o2.name = "out"
        net2.mark_output(o2)
        p2 = builder.build_serialized_network(net2, config)
        assert p2 is not None
        ctx2 = trt.Runtime(logger).deserialize_cuda_engine(p2).create_execution_context()
        xb = torch.tensor([[1e20, 0.0]], device="cuda", dtype=torch.bfloat16)
        yb = torch.empty_like(xb)
        assert ctx2.set_tensor_address("normed", xb.data_ptr())
        assert ctx2.set_tensor_address("out", yb.data_ptr())
        assert ctx2.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        assert torch.isfinite(yb).all(), f"{label} SwiGLU overflowed on 1e20 * 1e20 * 1e-20"
        expected_val = (
            torch.tensor(1e20, dtype=torch.bfloat16).double() ** 2
            * torch.tensor(1e-20, dtype=torch.bfloat16).double()
        ).to(torch.bfloat16)
        torch.testing.assert_close(yb[0, 0].cpu(), expected_val, rtol=2e-2, atol=0)

    # 3. Mixed-magnitude channels: channel 0 gate=2^80, up=0; channel 1 gate=1, up=2^-80, down=2^80
    # must preserve channel 1 (~0.731) without underflow in both dense and routed MoE.
    mix_mlp = MlpWeights(
        gate_proj=np.array([[2.0**80, 0.0], [1.0, 0.0]], dtype=np.float32).astype(BF16),
        up_proj=np.array([[0.0, 0.0], [2.0**-80, 0.0]], dtype=np.float32).astype(BF16),
        down_proj=np.array([[0.0, 2.0**80], [0.0, 0.0]], dtype=np.float32).astype(BF16),
    )
    mix_cfg = Glm4MoeConfig(
        vocab_size=8,
        hidden_size=2,
        intermediate_size=2,
        moe_intermediate_size=2,
        num_hidden_layers=1,
        first_k_dense_replace=0,
        num_attention_heads=1,
        num_key_value_heads=1,
        head_dim=2,
        max_position_embeddings=4,
        rms_norm_eps=1e-5,
        rope_theta=10000.0,
        rotary_dim=2,
        attention_bias=False,
        use_qk_norm=False,
        tie_word_embeddings=False,
        n_routed_experts=1,
        n_shared_experts=0,
        num_experts_per_tok=1,
        n_group=1,
        topk_group=1,
        norm_topk_prob=True,
        routed_scaling_factor=1.0,
        num_nextn_predict_layers=0,
        eos_token_ids=(0,),
    )
    mix_moe = MoeWeights(
        gate_weight=np.array([[0.0, 0.0]], dtype=np.float32).astype(BF16),
        e_score_correction_bias=np.array([0.0], dtype=np.float32),
        experts_gate_up=np.array(
            [[[2.0**80, 0.0], [1.0, 0.0], [0.0, 0.0], [2.0**-80, 0.0]]], dtype=np.float32
        ).astype(BF16),
        experts_down=np.array([[[0.0, 2.0**80], [0.0, 0.0]]], dtype=np.float32).astype(BF16),
        shared_experts=None,
    )
    for label, build_fn in (
        ("dense", lambda n, i: _dense_mlp(n, i, mix_mlp)),
        ("moe", lambda n, i: _moe_mlp(n, mix_cfg, i, mix_moe)),
    ):
        net3 = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
        g3 = _Network(net3)
        in3 = net3.add_input("normed", trt.bfloat16, (1, 2))
        o3 = build_fn(g3, in3)
        o3.name = "out"
        net3.mark_output(o3)
        ctx3 = (
            trt.Runtime(logger)
            .deserialize_cuda_engine(builder.build_serialized_network(net3, config))
            .create_execution_context()
        )
        xm = torch.tensor([[1.0, 0.0]], device="cuda", dtype=torch.bfloat16)
        ym = torch.empty_like(xm)
        assert ctx3.set_tensor_address("normed", xm.data_ptr())
        assert ctx3.set_tensor_address("out", ym.data_ptr())
        assert ctx3.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        expected_mix = torch.nn.functional.silu(torch.tensor(1.0)).to(torch.bfloat16)
        torch.testing.assert_close(
            ym[0, 0].cpu(), expected_mix, rtol=1e-2, atol=1e-2, msg=f"{label} mixed channel"
        )

    # 4. Tiny activations: gate=2^-80, up=2^-80, down=2^100 -> 0.5 * 2^-160 * 2^100 = 2^-61
    # without underflow in both dense and routed MoE.
    tiny_mlp = MlpWeights(
        gate_proj=np.array([[2.0**-80, 0.0]], dtype=np.float32).astype(BF16),
        up_proj=np.array([[2.0**-80, 0.0]], dtype=np.float32).astype(BF16),
        down_proj=np.array([[2.0**100], [0.0]], dtype=np.float32).astype(BF16),
    )
    tiny_moe = MoeWeights(
        gate_weight=np.array([[0.0, 0.0]], dtype=np.float32).astype(BF16),
        e_score_correction_bias=np.array([0.0], dtype=np.float32),
        experts_gate_up=np.array([[[2.0**-80, 0.0], [2.0**-80, 0.0]]], dtype=np.float32).astype(
            BF16
        ),
        experts_down=np.array([[[2.0**100], [0.0]]], dtype=np.float32).astype(BF16),
        shared_experts=None,
    )
    for label, build_fn in (
        ("dense", lambda n, i: _dense_mlp(n, i, tiny_mlp)),
        ("moe", lambda n, i: _moe_mlp(n, cfg, i, tiny_moe)),
    ):
        net4 = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
        g4 = _Network(net4)
        in4 = net4.add_input("normed", trt.bfloat16, (1, 2))
        o4 = build_fn(g4, in4)
        o4.name = "out"
        net4.mark_output(o4)
        p4 = builder.build_serialized_network(net4, config)
        assert p4 is not None
        ctx4 = trt.Runtime(logger).deserialize_cuda_engine(p4).create_execution_context()
        xt = torch.tensor([[1.0, 0.0]], device="cuda", dtype=torch.bfloat16)
        yt = torch.empty_like(xt)
        assert ctx4.set_tensor_address("normed", xt.data_ptr())
        assert ctx4.set_tensor_address("out", yt.data_ptr())
        assert ctx4.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        expected_tiny = torch.tensor(2.0**-61, dtype=torch.bfloat16)
        torch.testing.assert_close(
            yt[0, 0].cpu(), expected_tiny, rtol=1e-2, atol=0, msg=f"{label} tiny activation"
        )

    # 5. Mid-small activations: gate=2^-21, up=2^-21, down=2^40 stays in normal branch -> ~0.125.
    mid_mlp = MlpWeights(
        gate_proj=np.array([[2.0**-21, 0.0]], dtype=np.float32).astype(BF16),
        up_proj=np.array([[2.0**-21, 0.0]], dtype=np.float32).astype(BF16),
        down_proj=np.array([[2.0**40], [0.0]], dtype=np.float32).astype(BF16),
    )
    mid_moe = MoeWeights(
        gate_weight=np.array([[0.0, 0.0]], dtype=np.float32).astype(BF16),
        e_score_correction_bias=np.array([0.0], dtype=np.float32),
        experts_gate_up=np.array([[[2.0**-21, 0.0], [2.0**-21, 0.0]]], dtype=np.float32).astype(
            BF16
        ),
        experts_down=np.array([[[2.0**40], [0.0]]], dtype=np.float32).astype(BF16),
        shared_experts=None,
    )
    for label, build_fn in (
        ("dense", lambda n, i: _dense_mlp(n, i, mid_mlp)),
        ("moe", lambda n, i: _moe_mlp(n, cfg, i, mid_moe)),
    ):
        net5 = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
        g5 = _Network(net5)
        in5 = net5.add_input("normed", trt.bfloat16, (1, 2))
        o5 = build_fn(g5, in5)
        o5.name = "out"
        net5.mark_output(o5)
        p5 = builder.build_serialized_network(net5, config)
        assert p5 is not None
        ctx5 = trt.Runtime(logger).deserialize_cuda_engine(p5).create_execution_context()
        xm5 = torch.tensor([[1.0, 0.0]], device="cuda", dtype=torch.bfloat16)
        ym5 = torch.empty_like(xm5)
        assert ctx5.set_tensor_address("normed", xm5.data_ptr())
        assert ctx5.set_tensor_address("out", ym5.data_ptr())
        assert ctx5.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        expected_mid = torch.tensor(0.125, dtype=torch.bfloat16)
        torch.testing.assert_close(
            ym5[0, 0].cpu(), expected_mid, rtol=2e-2, atol=0, msg=f"{label} mid-small activation"
        )

    # 6. Small branch with large down weight: gate=up=2^-51, down=2^100 -> 0.5*2^-102*2^100 = 2^-3
    # without overflowing the scaled down projection (2^37 * 2^100 would overflow without down prescale).
    small_big_down_mlp = MlpWeights(
        gate_proj=np.array([[2.0**-51, 0.0]], dtype=np.float32).astype(BF16),
        up_proj=np.array([[2.0**-51, 0.0]], dtype=np.float32).astype(BF16),
        down_proj=np.array([[2.0**100], [0.0]], dtype=np.float32).astype(BF16),
    )
    small_big_down_moe = MoeWeights(
        gate_weight=np.array([[0.0, 0.0]], dtype=np.float32).astype(BF16),
        e_score_correction_bias=np.array([0.0], dtype=np.float32),
        experts_gate_up=np.array([[[2.0**-51, 0.0], [2.0**-51, 0.0]]], dtype=np.float32).astype(
            BF16
        ),
        experts_down=np.array([[[2.0**100], [0.0]]], dtype=np.float32).astype(BF16),
        shared_experts=None,
    )
    for label, build_fn in (
        ("dense", lambda n, i: _dense_mlp(n, i, small_big_down_mlp)),
        ("moe", lambda n, i: _moe_mlp(n, cfg, i, small_big_down_moe)),
    ):
        net6 = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
        g6 = _Network(net6)
        in6 = net6.add_input("normed", trt.bfloat16, (1, 2))
        o6 = build_fn(g6, in6)
        o6.name = "out"
        net6.mark_output(o6)
        p6 = builder.build_serialized_network(net6, config)
        assert p6 is not None
        ctx6 = trt.Runtime(logger).deserialize_cuda_engine(p6).create_execution_context()
        x6 = torch.tensor([[1.0, 0.0]], device="cuda", dtype=torch.bfloat16)
        y6 = torch.empty_like(x6)
        assert ctx6.set_tensor_address("normed", x6.data_ptr())
        assert ctx6.set_tensor_address("out", y6.data_ptr())
        assert ctx6.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        expected_sbd = torch.tensor(2.0**-3, dtype=torch.bfloat16)
        torch.testing.assert_close(
            y6[0, 0].cpu(), expected_sbd, rtol=2e-2, atol=0, msg=f"{label} small-act big-down"
        )

    # 7. Asymmetric tiny operand: gate=2^-110, up=2^-45, down=2^100 -> 0.5*2^-155*2^100 = 2^-56.
    asym_mlp = MlpWeights(
        gate_proj=np.array([[2.0**-110, 0.0]], dtype=np.float32).astype(BF16),
        up_proj=np.array([[2.0**-45, 0.0]], dtype=np.float32).astype(BF16),
        down_proj=np.array([[2.0**100], [0.0]], dtype=np.float32).astype(BF16),
    )
    asym_moe = MoeWeights(
        gate_weight=np.array([[0.0, 0.0]], dtype=np.float32).astype(BF16),
        e_score_correction_bias=np.array([0.0], dtype=np.float32),
        experts_gate_up=np.array([[[2.0**-110, 0.0], [2.0**-45, 0.0]]], dtype=np.float32).astype(
            BF16
        ),
        experts_down=np.array([[[2.0**100], [0.0]]], dtype=np.float32).astype(BF16),
        shared_experts=None,
    )
    for label, build_fn in (
        ("dense", lambda n, i: _dense_mlp(n, i, asym_mlp)),
        ("moe", lambda n, i: _moe_mlp(n, cfg, i, asym_moe)),
    ):
        net7 = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
        g7 = _Network(net7)
        in7 = net7.add_input("normed", trt.bfloat16, (1, 2))
        o7 = build_fn(g7, in7)
        o7.name = "out"
        net7.mark_output(o7)
        p7 = builder.build_serialized_network(net7, config)
        assert p7 is not None
        ctx7 = trt.Runtime(logger).deserialize_cuda_engine(p7).create_execution_context()
        x7 = torch.tensor([[1.0, 0.0]], device="cuda", dtype=torch.bfloat16)
        y7 = torch.empty_like(x7)
        assert ctx7.set_tensor_address("normed", x7.data_ptr())
        assert ctx7.set_tensor_address("out", y7.data_ptr())
        assert ctx7.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        expected_asym = torch.tensor(2.0**-56, dtype=torch.bfloat16)
        torch.testing.assert_close(
            y7[0, 0].cpu(), expected_asym, rtol=2e-2, atol=0, msg=f"{label} asymmetric tiny"
        )


@pytest.mark.trt
def test_attention_probabilities_stay_fp32_for_near_equal_scores_and_opposite_values():
    import tensorrt as trt
    import torch

    from families.glm4_moe.config import Glm4MoeConfig
    from families.glm4_moe.graph import _Network, _attention
    from families.glm4_moe.weights import BF16, LayerWeights

    assert torch.cuda.is_available()
    cfg = Glm4MoeConfig(
        vocab_size=8,
        hidden_size=4,
        intermediate_size=4,
        moe_intermediate_size=4,
        num_hidden_layers=1,
        first_k_dense_replace=1,
        num_attention_heads=1,
        num_key_value_heads=1,
        head_dim=4,
        max_position_embeddings=2,
        rms_norm_eps=1e-5,
        rope_theta=10000.0,
        rotary_dim=2,
        attention_bias=False,
        use_qk_norm=False,
        tie_word_embeddings=False,
        n_routed_experts=1,
        n_shared_experts=0,
        num_experts_per_tok=1,
        n_group=1,
        topk_group=1,
        norm_topk_prob=True,
        routed_scaling_factor=1.0,
        num_nextn_predict_layers=0,
        eos_token_ids=(0,),
    )
    eye = np.eye(4, dtype=np.float32).astype(BF16)
    lw = LayerWeights(
        input_norm=np.ones(4, dtype=BF16),
        post_attention_norm=np.ones(4, dtype=BF16),
        q_proj=np.diag([1.0, 0.0, 0.0, 0.0]).astype(np.float32).astype(BF16),
        k_proj=np.diag([1.0, 0.0, 0.0, 0.0]).astype(np.float32).astype(BF16),
        v_proj=np.diag([0.0, 0.0, 0.0, 1.0]).astype(np.float32).astype(BF16),
        o_proj=eye,
        q_bias=None,
        k_bias=None,
        v_bias=None,
        q_norm=None,
        k_norm=None,
        dense_mlp=None,
        moe=None,
    )
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    config = builder.create_builder_config()
    config.clear_flag(trt.BuilderFlag.TF32)
    net = _Network(network)
    normed = network.add_input("normed", trt.bfloat16, (1, 4))
    pos = network.add_input("position_id", trt.int32, (1,))
    ck = network.add_input("cache_k", trt.bfloat16, (1, 1, 2, 4))
    cv = network.add_input("cache_v", trt.bfloat16, (1, 1, 2, 4))
    cos = net.constant(np.ones((2, 1), dtype=np.float32).astype(BF16))
    sin = net.constant(np.zeros((2, 1), dtype=np.float32).astype(BF16))
    out, pk, pv = _attention(net, cfg, lw, normed, pos, ck, cv, cos, sin, 2)
    out.name, pk.name, pv.name = "out", "present_k", "present_v"
    network.mark_output(out)
    network.mark_output(pk)
    network.mark_output(pv)
    plan = builder.build_serialized_network(network, config)
    assert plan is not None
    ctx = trt.Runtime(logger).deserialize_cuda_engine(plan).create_execution_context()

    # Key 0 has score 0, key 1 has score ~0.001; V0=-1000, V1=+1000.
    # BF16 softmax rounds both probs to 0.5 -> 0.0, while FP32 softmax preserves ~+0.5.
    x = torch.tensor([[0.044921875, 0.0, 0.0, 1000.0]], dtype=torch.bfloat16, device="cuda")
    p = torch.tensor([1], dtype=torch.int32, device="cuda")
    k_cache = torch.zeros((1, 1, 2, 4), dtype=torch.bfloat16, device="cuda")
    v_cache = torch.tensor(
        [[[[0.0, 0.0, 0.0, -1000.0], [0.0, 0.0, 0.0, 0.0]]]], dtype=torch.bfloat16, device="cuda"
    )
    out_t = torch.empty((1, 4), dtype=torch.bfloat16, device="cuda")
    assert ctx.set_tensor_address("normed", x.data_ptr())
    assert ctx.set_tensor_address("position_id", p.data_ptr())
    assert ctx.set_tensor_address("cache_k", k_cache.data_ptr())
    assert ctx.set_tensor_address("cache_v", v_cache.data_ptr())
    assert ctx.set_tensor_address("out", out_t.data_ptr())
    assert ctx.set_tensor_address("present_k", k_cache.data_ptr())
    assert ctx.set_tensor_address("present_v", v_cache.data_ptr())
    assert ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    score1 = (float(x[0, 0].item()) ** 2) / math.sqrt(4.0)
    probs_f32 = torch.softmax(torch.tensor([0.0, score1], dtype=torch.float32), dim=-1)
    assert probs_f32.to(torch.bfloat16)[0] == probs_f32.to(torch.bfloat16)[1]
    expected_ch3 = (-1000.0 * probs_f32[0] + 1000.0 * probs_f32[1]).to(torch.bfloat16)
    assert expected_ch3.item() > 0.25
    torch.testing.assert_close(out_t[0, 3].cpu(), expected_ch3, rtol=5e-2, atol=1e-2)


@pytest.mark.trt
def test_grouped_router_avoids_overflow_with_large_finite_correction_biases():
    import tensorrt as trt
    import torch

    from families.glm4_moe.config import Glm4MoeConfig
    from families.glm4_moe.graph import _Network, _route_tokens
    from families.glm4_moe.weights import BF16, MoeWeights

    assert torch.cuda.is_available()
    cfg = Glm4MoeConfig(
        vocab_size=8,
        hidden_size=4,
        intermediate_size=4,
        moe_intermediate_size=4,
        num_hidden_layers=1,
        first_k_dense_replace=0,
        num_attention_heads=1,
        num_key_value_heads=1,
        head_dim=4,
        max_position_embeddings=4,
        rms_norm_eps=1e-5,
        rope_theta=10000.0,
        rotary_dim=2,
        attention_bias=False,
        use_qk_norm=False,
        tie_word_embeddings=False,
        n_routed_experts=4,
        n_shared_experts=0,
        num_experts_per_tok=2,
        n_group=2,
        topk_group=1,
        norm_topk_prob=True,
        routed_scaling_factor=1.0,
        num_nextn_predict_layers=0,
        eos_token_ids=(0,),
    )
    # Exercise both group orders so TopK tie-breaking on Inf cannot mask overflow.
    for bias_vals, expected_ids in (
        ([2.0e38, 2.0e38, 2.5e38, 2.5e38], [2, 3]),
        ([2.5e38, 2.5e38, 2.0e38, 2.0e38], [0, 1]),
    ):
        bias = np.array(bias_vals, dtype=np.float32)
        moe = MoeWeights(
            gate_weight=np.zeros((4, 4), dtype=BF16),
            e_score_correction_bias=bias,
            experts_gate_up=np.zeros((1,), dtype=BF16),
            experts_down=np.zeros((1,), dtype=BF16),
            shared_experts=None,
        )
        logger = trt.Logger(trt.Logger.WARNING)
        builder = trt.Builder(logger)
        network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
        config = builder.create_builder_config()
        net = _Network(network)
        inp = network.add_input("normed", trt.bfloat16, (1, 4))
        indices, weights = _route_tokens(net, cfg, inp, moe)
        indices.name, weights.name = "indices", "weights"
        network.mark_output(indices)
        network.mark_output(weights)
        plan = builder.build_serialized_network(network, config)
        assert plan is not None
        ctx = trt.Runtime(logger).deserialize_cuda_engine(plan).create_execution_context()
        x = torch.zeros((1, 4), dtype=torch.bfloat16, device="cuda")
        out_idx = torch.empty((2,), dtype=torch.int32, device="cuda")
        out_w = torch.empty((2, 1, 1), dtype=torch.float32, device="cuda")
        assert ctx.set_tensor_address("normed", x.data_ptr())
        assert ctx.set_tensor_address("indices", out_idx.data_ptr())
        assert ctx.set_tensor_address("weights", out_w.data_ptr())
        assert ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        assert sorted(out_idx.tolist()) == expected_ids
        assert torch.isfinite(out_w).all()

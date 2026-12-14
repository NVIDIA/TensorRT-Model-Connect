# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise DBRX precision boundaries with inputs that fail naive lower-precision arithmetic."""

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
def test_layernorm_overflow_swiglu_and_linear_precision():
    import numpy as np
    import tensorrt as trt
    import torch

    from families.dbrx.graph import _Network

    assert torch.cuda.is_available(), "DBRX precision test requires a CUDA GPU"
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    settings = builder.create_builder_config()
    settings.builder_optimization_level = 1
    settings.clear_flag(trt.BuilderFlag.TF32)
    net = _Network(network, "bf16")

    def bf16_bits(values):
        return torch.tensor(values, dtype=torch.bfloat16).view(torch.int16).numpy().view(np.uint16)

    def add_input(name, values):
        tensor = torch.tensor(values, dtype=torch.bfloat16, device="cuda")
        return network.add_input(name, trt.bfloat16, tuple(tensor.shape)), tensor

    # Extreme finite BF16 values overflow naive centered^2 and unscaled mean sums in FP32, and a
    # constant large-magnitude row underflows scaled_epsilon without a positive floor.
    x, x_gpu = add_input(
        "x",
        [
            [1.0e21, -1.0e21, 1.0e21, -1.0e21],
            [2.5e38, 2.5e38, 0.0, 0.0],
            [1.0e21, 1.0e21, 1.0e21, 1.0e21],
        ],
    )
    gate, gate_gpu = add_input("gate", [[1.0, 4.5]])
    up, up_gpu = add_input("up", [[1.0, 3.25]])
    dot, dot_gpu = add_input("dot", [[256.0, 1.0, -256.0], [256.0, 1.0, 0.0]])

    outputs = (
        (
            "norm",
            net.cast(net.layer_norm(x, bf16_bits([1.0, 1.0, 1.0, 1.0]), 1e-5), trt.float32),
            (3, 4),
        ),
        ("product", net.swiglu(gate, up), (1, 2)),
        ("logits", net.linear(dot, bf16_bits([[1.0, 0.5, 1.0]]), output_dtype=trt.float32), (2, 1)),
    )
    tensors = _execute(
        trt,
        torch,
        logger,
        builder,
        network,
        settings,
        outputs,
        {"x": x_gpu, "gate": gate_gpu, "up": up_gpu, "dot": dot_gpu},
    )

    expected_norm = torch.tensor(
        [
            [1.0, -1.0, 1.0, -1.0],
            [1.0, 1.0, -1.0, -1.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
        device="cuda",
    )
    centered_naive = x_gpu.float() - x_gpu.float().mean(-1, keepdim=True)
    unstable = centered_naive * torch.rsqrt(centered_naive.square().mean(-1, keepdim=True) + 1e-5)
    assert not torch.allclose(unstable, expected_norm)
    # Without a positive denominator floor, scaled_epsilon = (1e-5 / 1e21) / 1e21 underflows to 0.
    underflowed_eps = (
        torch.tensor(1e-5, dtype=torch.float32) / torch.tensor(1e21, dtype=torch.float32)
    ) / torch.tensor(1e21, dtype=torch.float32)
    assert underflowed_eps.item() == 0.0
    torch.testing.assert_close(tensors["norm"], expected_norm, atol=0, rtol=0)

    expected_product = torch.nn.functional.silu(gate_gpu.float()) * up_gpu.float()
    rounded_product = (torch.nn.functional.silu(gate_gpu) * up_gpu).float()
    assert (rounded_product - expected_product).abs().max().item() > 0.001
    torch.testing.assert_close(tensors["product"], expected_product, atol=1e-6, rtol=1e-6)

    rounded = (dot_gpu[0, 0] + dot_gpu[0, 1] * 0.5) + dot_gpu[0, 2]
    assert rounded.item() == 0.0
    expected_logits = torch.tensor([[0.5], [256.5]], dtype=torch.float32, device="cuda")
    assert expected_logits[1].to(torch.bfloat16).float().item() != 256.5
    torch.testing.assert_close(tensors["logits"], expected_logits, atol=0, rtol=0)


@pytest.mark.gpu
@pytest.mark.trt
def test_large_attention_scales_before_accumulation_and_masks_inactive_rows():
    import numpy as np
    import tensorrt as trt
    import torch

    from families.dbrx.config import Config
    from families.dbrx.graph import _Network, _attention

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    settings = builder.create_builder_config()
    settings.builder_optimization_level = 1
    settings.clear_flag(trt.BuilderFlag.TF32)
    net = _Network(network, "bf16")
    cfg = Config(
        d_model=128,
        ffn_hidden_size=128,
        n_heads=2,
        kv_n_heads=1,
        head_dim=64,
        n_layers=1,
        vocab_size=256,
        capacity=2,
        moe_num_experts=2,
        moe_top_k=1,
        moe_normalize_expert_weights=1.0,
        clip_qkv=8.0,
        rope_theta=500000.0,
        eos_token_ids=(1,),
        precision="bf16",
    )
    device = {"device": "cuda", "dtype": torch.bfloat16}
    # 64 * (3e18)^2 = 5.76e38 overflows FP32 without pre-scaling, while (3e18 / 8) * 3e18 * 64 is finite.
    query = torch.full((1, 2, 1, 64), 3e18, **device)
    query[:, 1].neg_()
    keys = torch.full((1, 1, 2, 64), 3e18, **device)
    values = torch.ones((1, 1, 2, 64), **device)
    values[:, :, 1] = float("nan")
    inputs = {"q": query, "k": keys, "v": values}
    q, k, v = (
        network.add_input(name, trt.bfloat16, tuple(tensor.shape))
        for name, tensor in inputs.items()
    )
    causal = net.constant(np.array([True, False]).reshape(1, 1, 1, 1, 2))
    active = net.constant(np.array([True, False]).reshape(1, 1, 1, 2, 1))
    context = _attention(net, cfg, q, k, v, (causal, active))
    outputs = [("context", net.cast(context, trt.float32), tuple(query.shape))]

    scores_without_scaling = query.float() @ keys.float().transpose(-1, -2)
    assert torch.isinf(scores_without_scaling).all()
    scaled_negative = ((query.float() / (64.0**0.5)) @ keys.float().transpose(-1, -2))[0, 1]
    assert torch.isfinite(scaled_negative).all() and (scaled_negative < -1e30).all()
    actual = _execute(trt, torch, logger, builder, network, settings, outputs, inputs)["context"]
    torch.testing.assert_close(actual, torch.ones_like(actual), atol=0, rtol=0)


@pytest.mark.gpu
@pytest.mark.trt
def test_moe_ffn_isolates_unselected_overflowing_expert_and_preserves_fp32_routing():
    import numpy as np
    import tensorrt as trt
    import torch

    from families.dbrx.config import Config
    from families.dbrx.graph import _Network, _moe_ffn

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    settings = builder.create_builder_config()
    settings.builder_optimization_level = 1
    settings.clear_flag(trt.BuilderFlag.TF32)
    net = _Network(network, "bf16")
    cfg = Config(
        d_model=4,
        ffn_hidden_size=2,
        n_heads=2,
        kv_n_heads=1,
        head_dim=2,
        n_layers=1,
        vocab_size=16,
        capacity=4,
        moe_num_experts=2,
        moe_top_k=1,
        moe_normalize_expert_weights=1.0,
        clip_qkv=None,
        rope_theta=10000.0,
        eos_token_ids=(1,),
        precision="bf16",
    )
    x_gpu = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.bfloat16, device="cuda")
    x = network.add_input("x", trt.bfloat16, (1, 4))

    # Expert 0 is selected (logit +10); expert 1 is unselected (logit -10) and overflows to Inf.
    router = np.array([[10.0, 0.0, 0.0, 0.0], [-10.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    w1 = np.zeros((4, 4), dtype=np.float32)
    v1 = np.zeros((4, 4), dtype=np.float32)
    w2 = np.zeros((4, 4), dtype=np.float32)
    w1[0, 0] = 1.0
    v1[0, 0] = 2.0
    w2[0, 0] = 3.0
    w1[2, 0] = 1.0e20
    v1[2, 0] = 1.0e20
    w2[2, 0] = 1.0e20
    weights = {
        "ffn.router.layer.weight": router,
        "ffn.experts.mlp.w1": w1,
        "ffn.experts.mlp.v1": v1,
        "ffn.experts.mlp.w2": w2,
    }
    out = _moe_ffn(net, cfg, x, weights)
    actual = _execute(
        trt, torch, logger, builder, network, settings, [("out", out, (1, 4))], {"x": x_gpu}
    )["out"]

    # A naive 0 * Inf mask product from the unselected expert yields NaN.
    unselected_overflow = torch.tensor(1.0e20, dtype=torch.float32) * torch.tensor(
        1.0e20, dtype=torch.float32
    )
    assert torch.isnan(unselected_overflow * 0.0)

    expected_val = float(torch.nn.functional.silu(torch.tensor(1.0)) * 2.0 * 3.0)
    expected = torch.tensor([[expected_val, 0.0, 0.0, 0.0]], dtype=torch.float32, device="cuda")
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


@pytest.mark.gpu
@pytest.mark.trt
def test_moe_router_fp32_distinguishes_bf16_tied_logits():
    import numpy as np
    import tensorrt as trt
    import torch

    from families.dbrx.config import Config
    from families.dbrx.graph import _Network, _moe_ffn

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    settings = builder.create_builder_config()
    settings.builder_optimization_level = 1
    settings.clear_flag(trt.BuilderFlag.TF32)
    net = _Network(network, "bf16")
    cfg = Config(
        d_model=4,
        ffn_hidden_size=2,
        n_heads=2,
        kv_n_heads=1,
        head_dim=2,
        n_layers=1,
        vocab_size=16,
        capacity=4,
        moe_num_experts=2,
        moe_top_k=1,
        moe_normalize_expert_weights=1.0,
        clip_qkv=None,
        rope_theta=10000.0,
        eos_token_ids=(1,),
        precision="bf16",
    )
    # Expert 0 logit = 1.0, expert 1 logit = 1.0 + 2^-9 (= 1.001953125).
    # Casting logits to BF16 before softmax rounds both to 1.0 (tie -> expert 0),
    # whereas FP32 routing selects expert 1.
    x_gpu = torch.tensor([[1.0, 1.0, 0.0, 0.0]], dtype=torch.bfloat16, device="cuda")
    x = network.add_input("x", trt.bfloat16, (1, 4))
    router = np.array(
        [[1.0, 0.0, 0.0, 0.0], [1.0, 2.0**-9, 0.0, 0.0]],
        dtype=np.float32,
    )
    bf16_logits = (x_gpu.float() @ torch.tensor(router, device="cuda").T).to(torch.bfloat16)
    assert bf16_logits[0, 0].item() == bf16_logits[0, 1].item()
    assert int(torch.argmax(bf16_logits, dim=-1).item()) == 0

    w1 = np.zeros((4, 4), dtype=np.float32)
    v1 = np.zeros((4, 4), dtype=np.float32)
    w2 = np.zeros((4, 4), dtype=np.float32)
    # Expert 0 outputs silu(1) * 1 * 10; expert 1 outputs silu(1) * 1 * 20.
    w1[0, 0] = 1.0
    v1[0, 0] = 1.0
    w2[0, 0] = 10.0
    w1[2, 0] = 1.0
    v1[2, 0] = 1.0
    w2[2, 0] = 20.0
    weights = {
        "ffn.router.layer.weight": router,
        "ffn.experts.mlp.w1": w1,
        "ffn.experts.mlp.v1": v1,
        "ffn.experts.mlp.w2": w2,
    }
    out = _moe_ffn(net, cfg, x, weights)
    actual = _execute(
        trt, torch, logger, builder, network, settings, [("out", out, (1, 4))], {"x": x_gpu}
    )["out"]
    expected_expert1 = float(torch.nn.functional.silu(torch.tensor(1.0)) * 20.0)
    expected = torch.tensor([[expected_expert1, 0.0, 0.0, 0.0]], dtype=torch.float32, device="cuda")
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)


@pytest.mark.gpu
@pytest.mark.trt
def test_moe_topk_zero_weight_expert_does_not_produce_nan():
    import numpy as np
    import tensorrt as trt
    import torch

    from families.dbrx.config import Config
    from families.dbrx.graph import _Network, _moe_ffn

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    settings = builder.create_builder_config()
    settings.builder_optimization_level = 1
    settings.clear_flag(trt.BuilderFlag.TF32)
    net = _Network(network, "bf16")
    cfg = Config(
        d_model=4,
        ffn_hidden_size=2,
        n_heads=2,
        kv_n_heads=1,
        head_dim=2,
        n_layers=1,
        vocab_size=16,
        capacity=4,
        moe_num_experts=2,
        moe_top_k=2,
        moe_normalize_expert_weights=1.0,
        clip_qkv=None,
        rope_theta=10000.0,
        eos_token_ids=(1,),
        precision="bf16",
    )
    # Expert 0 has logit +1000, expert 1 has logit -1000 -> softmax weight underflows to 0.0
    # while expert 1's output overflows to Inf; zero-weight masking must avoid 0 * Inf = NaN.
    x_gpu = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.bfloat16, device="cuda")
    x = network.add_input("x", trt.bfloat16, (1, 4))
    router = np.array([[1000.0, 0.0, 0.0, 0.0], [-1000.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    w1 = np.zeros((4, 4), dtype=np.float32)
    v1 = np.zeros((4, 4), dtype=np.float32)
    w2 = np.zeros((4, 4), dtype=np.float32)
    w1[0, 0] = 1.0
    v1[0, 0] = 2.0
    w2[0, 0] = 3.0
    w1[2, 0] = 1.0e20
    v1[2, 0] = 1.0e20
    w2[2, 0] = 1.0e20
    weights = {
        "ffn.router.layer.weight": router,
        "ffn.experts.mlp.w1": w1,
        "ffn.experts.mlp.v1": v1,
        "ffn.experts.mlp.w2": w2,
    }
    out = _moe_ffn(net, cfg, x, weights)
    actual = _execute(
        trt, torch, logger, builder, network, settings, [("out", out, (1, 4))], {"x": x_gpu}
    )["out"]

    probs = torch.softmax(torch.tensor([1000.0, -1000.0], dtype=torch.float32), dim=-1)
    assert probs[1].item() == 0.0
    assert torch.isnan(probs[1] * torch.tensor(float("inf"), dtype=torch.float32))
    expected_val = float(torch.nn.functional.silu(torch.tensor(1.0)) * 2.0 * 3.0)
    expected = torch.tensor([[expected_val, 0.0, 0.0, 0.0]], dtype=torch.float32, device="cuda")
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


@pytest.mark.gpu
@pytest.mark.trt
def test_selected_expert_preserves_fp32_swiglu_and_small_channels():
    import numpy as np
    import tensorrt as trt
    import torch

    from families.dbrx.config import Config
    from families.dbrx.graph import _Network, _moe_ffn

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    settings = builder.create_builder_config()
    settings.builder_optimization_level = 1
    settings.clear_flag(trt.BuilderFlag.TF32)
    net = _Network(network, "bf16")
    x_gpu = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.bfloat16, device="cuda")
    x = network.add_input("x", trt.bfloat16, (1, 4))

    # Channel 0 has gate=up=4096 (overflows FP16 SwiGLU product 1.67e7 > 65504);
    # channel 1 has gate=up=1 with w2=1e-20 (preserved in FP32 without row scaling).
    router = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    w1 = np.zeros((2, 4), dtype=np.float32)
    v1 = np.zeros((2, 4), dtype=np.float32)
    w2 = np.zeros((2, 4), dtype=np.float32)
    cfg = Config(
        d_model=4,
        ffn_hidden_size=2,
        n_heads=2,
        kv_n_heads=1,
        head_dim=2,
        n_layers=1,
        vocab_size=16,
        capacity=4,
        moe_num_experts=1,
        moe_top_k=1,
        moe_normalize_expert_weights=1.0,
        clip_qkv=None,
        rope_theta=10000.0,
        eos_token_ids=(1,),
        precision="bf16",
    )
    w1[0, 0] = 4096.0
    v1[0, 0] = 4096.0
    w2[0, 0] = 1.0e-6
    w1[1, 0] = 1.0
    v1[1, 0] = 1.0
    w2[1, 1] = 1.0e-20
    weights = {
        "ffn.router.layer.weight": router,
        "ffn.experts.mlp.w1": w1,
        "ffn.experts.mlp.v1": v1,
        "ffn.experts.mlp.w2": w2,
    }
    out = _moe_ffn(net, cfg, x, weights)
    actual = _execute(
        trt, torch, logger, builder, network, settings, [("out", out, (1, 4))], {"x": x_gpu}
    )["out"]

    fp16_act = torch.nn.functional.silu(torch.tensor(4096.0, dtype=torch.float16)) * torch.tensor(
        4096.0, dtype=torch.float16
    )
    assert torch.isinf(fp16_act)
    c0 = float(torch.nn.functional.silu(torch.tensor(4096.0)) * 4096.0 * 1.0e-6)
    c1 = float(torch.nn.functional.silu(torch.tensor(1.0)) * 1.0 * 1.0e-20)
    expected = torch.tensor([[c0, c1, 0.0, 0.0]], dtype=torch.float32, device="cuda")
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=0.0)


@pytest.mark.gpu
@pytest.mark.trt
def test_chunked_prefill_and_decode_attention_mask_boundaries():
    import math

    import numpy as np
    import tensorrt as trt
    import torch

    from families.dbrx.config import Config
    from families.dbrx.graph import build_engine

    torch.manual_seed(0)
    # Two decoder layers ensure layer-0 earlier query rows flow into layer-1 KV cache and
    # affect the final logits, so removing the causal mask in _attention_masks fails this test.
    cfg = Config(
        d_model=8,
        ffn_hidden_size=8,
        n_heads=2,
        kv_n_heads=1,
        head_dim=4,
        n_layers=2,
        vocab_size=16,
        capacity=8,
        moe_num_experts=1,
        moe_top_k=1,
        moe_normalize_expert_weights=1.0,
        clip_qkv=8.0,
        rope_theta=10000.0,
        eos_token_ids=(1,),
        precision="bf16",
    )

    def rand_bf16(shape):
        t = (torch.randn(shape) * 0.2).to(torch.bfloat16)
        return t, t.contiguous().view(torch.int16).numpy().view(np.uint16)

    w_torch, w_np = {}, {}
    tensor_specs = [
        ("transformer.wte.weight", (16, 8)),
        ("transformer.norm_f.weight", (8,)),
        ("lm_head.weight", (16, 8)),
    ]
    for layer in range(cfg.n_layers):
        prefix = f"transformer.blocks.{layer}."
        tensor_specs.extend(
            [
                (prefix + "norm_attn_norm.norm_1.weight", (8,)),
                (prefix + "norm_attn_norm.norm_2.weight", (8,)),
                (prefix + "norm_attn_norm.attn.Wqkv.weight", (16, 8)),
                (prefix + "norm_attn_norm.attn.out_proj.weight", (8, 8)),
                (prefix + "ffn.router.layer.weight", (1, 8)),
                (prefix + "ffn.experts.mlp.w1", (8, 8)),
                (prefix + "ffn.experts.mlp.v1", (8, 8)),
                (prefix + "ffn.experts.mlp.w2", (8, 8)),
            ]
        )
    for name, shape in tensor_specs:
        t, n = rand_bf16(shape)
        w_torch[name] = t.float().cuda()
        w_np[name] = n

    def fp32_ref(token_ids, *, causal=True):
        seq = len(token_ids)
        h = w_torch["transformer.wte.weight"][token_ids]

        def ln(x, gamma):
            c = x - x.mean(-1, keepdim=True)
            return c * torch.rsqrt(c.square().mean(-1, keepdim=True) + 1e-5) * gamma

        inv = 1.0 / (10000.0 ** (torch.arange(0, 4, 2, device="cuda", dtype=torch.float32) / 4))
        ang = torch.arange(seq, device="cuda", dtype=torch.float32)[:, None] * inv[None, :]
        cos = torch.cat([ang.cos(), ang.cos()], dim=-1)
        sin = torch.cat([ang.sin(), ang.sin()], dim=-1)

        def rot(x):
            return torch.cat([-x[..., 2:], x[..., :2]], dim=-1)

        mask = (
            torch.tril(torch.ones((seq, seq), device="cuda", dtype=torch.bool))
            if causal
            else torch.ones((seq, seq), device="cuda", dtype=torch.bool)
        )
        for layer in range(cfg.n_layers):
            prefix = f"transformer.blocks.{layer}."
            n1 = ln(h, w_torch[prefix + "norm_attn_norm.norm_1.weight"])
            qkv = (n1 @ w_torch[prefix + "norm_attn_norm.attn.Wqkv.weight"].T).clamp(-8.0, 8.0)
            q, k, v = qkv.split([8, 4, 4], dim=-1)
            q = q.view(seq, 2, 4).transpose(0, 1)
            k = k.view(seq, 1, 4).transpose(0, 1)
            v = v.view(seq, 1, 4).transpose(0, 1)
            q = q * cos + rot(q) * sin
            k = k * cos + rot(k) * sin
            scores = (q / math.sqrt(4)) @ k.transpose(-1, -2)
            probs = torch.softmax(scores.masked_fill(~mask, float("-inf")), dim=-1)
            ctx = (probs @ v).transpose(0, 1).reshape(seq, 8)
            h = h + ctx @ w_torch[prefix + "norm_attn_norm.attn.out_proj.weight"].T
            n2 = ln(h, w_torch[prefix + "norm_attn_norm.norm_2.weight"])
            g = n2 @ w_torch[prefix + "ffn.experts.mlp.w1"].T
            u = n2 @ w_torch[prefix + "ffn.experts.mlp.v1"].T
            h = h + (torch.nn.functional.silu(g) * u) @ w_torch[prefix + "ffn.experts.mlp.w2"]
        normed_all = ln(h, w_torch["transformer.norm_f.weight"])
        return normed_all @ w_torch["lm_head.weight"].T

    plan = build_engine(cfg, w_np, False)
    logger = trt.Logger(trt.Logger.WARNING)
    engine = trt.Runtime(logger).deserialize_cuda_engine(plan)
    assert engine is not None

    def run_engine(chunks, *, offset_delta=0, write_shift=0, finite_fill=False):
        fill = 2.0 if finite_fill else float("nan")
        k_caches = [
            torch.full((1, 1, 8, 4), fill, dtype=torch.bfloat16, device="cuda")
            for _ in range(cfg.n_layers)
        ]
        v_caches = [
            torch.full((1, 1, 8, 4), fill, dtype=torch.bfloat16, device="cuda")
            for _ in range(cfg.n_layers)
        ]
        stream = torch.cuda.current_stream()
        pos_cursor = 0
        last_logits = None
        for idx, chunk in enumerate(chunks):
            ctx = engine.create_execution_context()
            profile = 1 if len(chunk) == 1 and idx == len(chunks) - 1 else 0
            assert ctx.set_optimization_profile_async(profile, stream.cuda_stream)
            n = len(chunk)
            tok = torch.tensor(chunk, dtype=torch.int32, device="cuda")
            pos = torch.arange(pos_cursor, pos_cursor + n, dtype=torch.int32, device="cuda")
            write_idx = torch.tensor([pos_cursor + write_shift], dtype=torch.int32, device="cuda")
            valid_len = torch.tensor(
                [max(1, min(8, pos_cursor + n + write_shift + offset_delta))],
                dtype=torch.int32,
                device="cuda",
            )
            key_pos = torch.arange(8, dtype=torch.int32, device="cuda")
            logits = torch.empty((1, 16), dtype=torch.float32, device="cuda")
            bindings = [
                ("token_id", tok),
                ("position_id", pos),
                ("cache_write_indices", write_idx),
                ("key_value_lengths", valid_len),
                ("key_positions", key_pos),
                ("logits", logits),
            ]
            for layer in range(cfg.n_layers):
                bindings.extend(
                    [
                        (f"cache_k_{layer}", k_caches[layer]),
                        (f"cache_v_{layer}", v_caches[layer]),
                        (f"present_k_{layer}", k_caches[layer]),
                        (f"present_v_{layer}", v_caches[layer]),
                    ]
                )
            for name, tensor in bindings:
                if name in ("token_id", "position_id", "key_positions"):
                    assert ctx.set_input_shape(name, tuple(tensor.shape))
                assert ctx.set_tensor_address(name, tensor.data_ptr())
            assert ctx.execute_async_v3(stream.cuda_stream)
            stream.synchronize()
            pos_cursor += n
            last_logits = logits.clone()
        return last_logits

    tokens = [2, 5, 7, 3, 9, 4]
    ref_all = fp32_ref(tokens, causal=True)
    # Verify non-causal layer-0 attention measurably alters the final logits of the 2-layer model.
    non_causal_last = fp32_ref(tokens, causal=False)[-1:]
    assert (non_causal_last - ref_all[-1:]).abs().max().item() > 5e-3
    # Check every row 0..5 across prefill and decode against FP32 on the same BF16 weights.
    for row in range(len(tokens)):
        prefix = tokens[: row + 1]
        row_logits = run_engine([prefix])
        torch.testing.assert_close(row_logits, ref_all[row : row + 1], atol=5e-3, rtol=5e-3)
        if row >= 2:
            chunks = (
                [prefix[:2], prefix[2:-1], prefix[-1:]] if row >= 3 else [prefix[:2], prefix[2:]]
            )
            split_logits = run_engine(chunks)
            torch.testing.assert_close(split_logits, ref_all[row : row + 1], atol=5e-3, rtol=5e-3)

    # Off-by-one boundaries: -1 drops the last key; +1 write shift attends to a stale +1 key slot.
    minus_one = run_engine([tokens[:3], tokens[3:5], tokens[5:]], offset_delta=-1)
    assert (minus_one - ref_all[-1:]).abs().max().item() > 1e-2
    plus_one = run_engine([tokens[:4]], write_shift=1, finite_fill=True)
    assert (plus_one - ref_all[3:4]).abs().max().item() > 1e-2

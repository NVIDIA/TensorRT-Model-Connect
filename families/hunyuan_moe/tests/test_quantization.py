# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FP8 weight-only quantization of the decoder linears."""

import ml_dtypes
import numpy as np
import pytest
import tensorrt as trt
import torch

from families.hunyuan_moe.model import compile_engine
from families.hunyuan_moe.quantization import (
    FP8_E4M3_MAX,
    expert_grid,
    is_quantized,
    quantize_weight,
)
from families.hunyuan_moe.tests.math_check import execute


def bf16(value):
    return np.asarray(value, dtype=np.float32).astype(ml_dtypes.bfloat16)


def decoded(codes, scale):
    return torch.from_numpy(codes).view(torch.float8_e4m3fn).float().numpy() * scale


def test_weight_scale_and_round_trip():
    weight = bf16(np.random.default_rng(347).standard_normal((64, 128)) * 0.05)
    codes, scale = quantize_weight(weight)
    wide = weight.astype(np.float32)
    assert codes.dtype == np.uint8 and codes.shape == weight.shape
    assert scale == pytest.approx(np.abs(wide).max() / FP8_E4M3_MAX, rel=1e-6)
    back = decoded(codes, scale)
    normal = np.abs(wide) >= scale * 2**-6
    # e4m3 keeps three mantissa bits: half a step is at most 1/16 of a normal value.
    assert np.all(np.abs(back - wide)[normal] <= np.abs(wide)[normal] / 16)
    assert np.abs(back).max() == pytest.approx(np.abs(wide).max(), rel=1e-6)


def test_quantization_rejects_zero_and_nonfinite_weights():
    with pytest.raises(ValueError):
        quantize_weight(bf16(np.zeros((4, 16))))
    weight = np.ones((4, 16), dtype=np.float32)
    weight[1, 2] = np.inf
    with pytest.raises(ValueError):
        quantize_weight(bf16(weight))


def test_routed_experts_share_one_exact_fp8_grid():
    rng = np.random.default_rng(11)
    experts = [bf16(rng.standard_normal((32, 64)) * s) for s in (0.01, 0.1, 0.03)]
    grid, scale = expert_grid(experts)
    assert grid.dtype == np.float16 and grid.shape == (3, 32, 64)
    amax = max(float(np.abs(e.astype(np.float32)).max()) for e in experts)
    assert scale == pytest.approx(amax / FP8_E4M3_MAX, rel=1e-6)
    values = torch.from_numpy(grid)
    # Quantize(1.0) in the plan is exact: every FP16 value is an e4m3 value.
    assert torch.equal(values.to(torch.float8_e4m3fn).to(torch.float16), values)
    assert float(values.abs().max()) == FP8_E4M3_MAX


def test_layer_list():
    for name in (
        "model.layers.0.self_attn.q_proj",
        "model.layers.0.self_attn.k_proj",
        "model.layers.0.self_attn.v_proj",
        "model.layers.0.self_attn.o_proj",
        "model.layers.31.mlp.shared_mlp.gate_proj",
        "model.layers.31.mlp.shared_mlp.up_proj",
        "model.layers.31.mlp.shared_mlp.down_proj",
        "model.layers.7.mlp.experts.63.down_proj",
    ):
        assert is_quantized(name)
    for name in ("model.layers.0.mlp.gate.wg", "lm_head"):
        assert not is_quantized(name)


def tiny_decoder():
    hidden, heads, kv, dim, inter, experts = 256, 4, 2, 64, 256, 16
    c = dict(
        hidden_size=hidden,
        num_attention_heads=heads,
        num_key_value_heads=kv,
        head_dim=dim,
        num_experts=experts,
        moe_topk=[8],
        rms_norm_eps=1e-5,
        rope_theta=10000.0,
        rope_scaling=dict(type="dynamic", alpha=1000.0, factor=1.0),
    )
    rng = np.random.default_rng(347)
    p = "model.layers.0"

    def normal(*shape):
        return bf16(rng.standard_normal(shape) * 0.05)

    w = {
        f"{p}.input_layernorm.weight": bf16(np.ones(hidden)),
        f"{p}.post_attention_layernorm.weight": bf16(np.ones(hidden)),
        f"{p}.self_attn.query_layernorm.weight": bf16(np.ones(dim)),
        f"{p}.self_attn.key_layernorm.weight": bf16(np.ones(dim)),
        f"{p}.self_attn.q_proj.weight": normal(heads * dim, hidden),
        f"{p}.self_attn.k_proj.weight": normal(kv * dim, hidden),
        f"{p}.self_attn.v_proj.weight": normal(kv * dim, hidden),
        f"{p}.self_attn.o_proj.weight": normal(hidden, heads * dim),
        f"{p}.mlp.gate.wg.weight": rng.standard_normal((experts, hidden)).astype(np.float32),
    }
    for name in ("gate_proj", "up_proj", "down_proj"):
        shape = (hidden, inter) if name == "down_proj" else (inter, hidden)
        w[f"{p}.mlp.shared_mlp.{name}.weight"] = normal(*shape)
        for e in range(experts):
            w[f"{p}.mlp.experts.{e}.{name}.weight"] = normal(*shape)
    return w, c


def test_fp8_decoder_plan_stores_fp8_weights_and_tracks_bf16():
    torch.manual_seed(347)
    weights, c = tiny_decoder()
    runtime = trt.Runtime(trt.Logger(trt.Logger.ERROR))
    plans = {fp8: compile_engine(weights, c, "decoder", capacity=24, fp8=fp8) for fp8 in (0, 1)}
    linear_bytes = sum(v.nbytes for k, v in weights.items() if is_quantized(k[: -len(".weight")]))
    # FP8 saves one byte per quantized BF16 weight value.
    assert plans[0].nbytes - plans[1].nbytes >= 0.9 * linear_bytes / 2
    engines = {}
    for fp8, plan in plans.items():
        engine = runtime.deserialize_cuda_engine(plan)
        assert engine
        engines[fp8] = (engine, engine.create_execution_context())
    for length in (1, 17, 5):
        hidden = (torch.randn(1, length, 256) * 0.5).bfloat16()
        inputs = dict(
            hidden=hidden,
            positions=torch.arange(length, dtype=torch.int32).reshape(1, -1),
            attention_bias=torch.full(
                (1, 1, length, length), torch.finfo(torch.bfloat16).min, dtype=torch.bfloat16
            ).triu(1),
            projection_unit=torch.ones((1, 1, 1), dtype=torch.float32),
        )
        reference, actual = [
            execute(*engines[fp8], inputs)["next_hidden"].float() - hidden.float() for fp8 in (0, 1)
        ]
        assert torch.isfinite(actual).all()
        error = (actual - reference).norm() / reference.norm()
        assert error < 0.08, error

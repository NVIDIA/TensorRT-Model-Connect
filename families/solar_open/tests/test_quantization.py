# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FP8 weight-only routed experts: scales, round trip and a tiny MoE engine."""

from dataclasses import replace

import ml_dtypes
import numpy as np
import pytest
import tensorrt as trt
import torch

from tensorrt_model_connect import BuildRequest
from families.solar_open.decoder import moe
from families.solar_open.graph import Graph
from families.solar_open.quantization import (
    FP8_E4M3_MAX,
    dequantize_expert_stack,
    quantize_expert_stack,
)
from families.solar_open.tests.math_check import execute

C = dict(
    hidden_size=256,
    moe_intermediate_size=128,
    n_routed_experts=32,
    num_experts_per_tok=8,
    routed_scaling_factor=1.0,
)


def random_stack(seed, shape):
    values = np.random.default_rng(seed).standard_normal(shape).astype(np.float32)
    # Experts with different ranges must get different scales.
    values *= np.geomspace(0.01, 1.0, shape[0], dtype=np.float32).reshape(-1, 1, 1)
    return values.astype(ml_dtypes.bfloat16)


def test_one_scale_per_expert_and_bounded_round_trip():
    stack = random_stack(0, (8, 32, 64))
    packed, scales = quantize_expert_stack(stack)
    assert packed.dtype == np.uint8 and packed.shape == stack.shape
    assert scales.dtype == np.float32 and scales.shape == (8,)
    values = stack.astype(np.float32)
    np.testing.assert_allclose(scales, np.abs(values).max(axis=(1, 2)) / FP8_E4M3_MAX, rtol=1e-6)
    restored = dequantize_expert_stack(packed, scales)
    # e4m3 keeps 3 mantissa bits: relative error 2^-4 for normals, 2^-10 x scale below them.
    bound = np.maximum(np.abs(values) * 2.0**-4, scales.reshape(-1, 1, 1) * 2.0**-10)
    assert (np.abs(restored - values) <= bound * 1.0001).all()
    # The largest weight of each expert maps to the largest finite e4m3 value.
    np.testing.assert_allclose(
        np.abs(restored).max(axis=(1, 2)), np.abs(values).max(axis=(1, 2)), rtol=1e-6
    )


def test_zero_or_nonfinite_expert_is_rejected():
    stack = random_stack(1, (4, 16, 16))
    stack[2] = 0
    with pytest.raises(ValueError, match="expert 2"):
        quantize_expert_stack(stack)
    stack = random_stack(1, (4, 16, 16))
    stack[1, 0, 0] = np.inf
    with pytest.raises(ValueError, match="expert 1"):
        quantize_expert_stack(stack)


def test_only_fp8_is_accepted(tmp_path):
    from families.solar_open.model import build

    request = BuildRequest(
        tmp_path, tmp_path / "solar.bundle", "solar_open", "text_generation", "bf16"
    )
    for name in ("nvfp4", "int8", "int4_awq"):
        with pytest.raises(NotImplementedError, match="quantization"):
            build(replace(request, quantization=name), None)


def weights_for_moe(seed, experts):
    rng = np.random.default_rng(seed)
    hidden, inner = C["hidden_size"], C["moe_intermediate_size"]
    p = "moe"
    weights = {
        p + ".gate.weight": (rng.standard_normal((experts, hidden)) * 0.1).astype(np.float32),
        p + ".gate.e_score_correction_bias": np.linspace(-0.1, 0.1, experts, dtype=np.float32),
    }
    for name, shape in (
        ("gate_proj", (inner, hidden)),
        ("up_proj", (inner, hidden)),
        ("down_proj", (hidden, inner)),
    ):
        stack = random_stack(seed + len(name), (experts, *shape)).astype(np.float32) * 0.2
        for e in range(experts):
            weights[f"{p}.experts.{e}.{name}.weight"] = stack[e].astype(ml_dtypes.bfloat16)
    for name, shape in (
        ("gate_proj", (inner, hidden)),
        ("up_proj", (inner, hidden)),
        ("down_proj", (hidden, inner)),
    ):
        weights[f"{p}.shared_experts.{name}.weight"] = (rng.standard_normal(shape) * 0.05).astype(
            ml_dtypes.bfloat16
        )
    return weights


def engine_for(weights, quantization):
    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    graph = Graph(network, weights, quantization)
    hidden = network.add_input("hidden", trt.bfloat16, (1, -1, C["hidden_size"]))
    graph.output(moe(graph, hidden, "moe", C, debug=True), "mixed_hidden")
    profile = builder.create_optimization_profile()
    shape = C["hidden_size"]
    profile.set_shape("hidden", (1, 1, shape), (1, 11, shape), (1, 16, shape))
    options = builder.create_builder_config()
    options.clear_flag(trt.BuilderFlag.TF32)
    options.add_optimization_profile(profile)
    plan = builder.build_serialized_network(network, options)
    assert plan is not None
    engine = trt.Runtime(logger).deserialize_cuda_engine(plan)
    assert engine
    return plan, engine, engine.create_execution_context()


def test_fp8_experts_engine_matches_dequantized_weights_and_stays_8_bit():
    experts = C["n_routed_experts"]
    weights = weights_for_moe(3, experts)
    # Reference: the BF16 graph fed with the values the FP8 bytes stand for.
    dequantized = dict(weights)
    for name in ("gate_proj", "up_proj", "down_proj"):
        keys = [f"moe.experts.{e}.{name}.weight" for e in range(experts)]
        packed, scales = quantize_expert_stack(np.stack([weights[k] for k in keys]))
        restored = dequantize_expert_stack(packed, scales).astype(ml_dtypes.bfloat16)
        dequantized.update(zip(keys, restored))
    fp8_plan, fp8_engine, fp8_context = engine_for(weights, "fp8")
    bf16_plan, bf16_engine, bf16_context = engine_for(dequantized, None)
    expert_bytes = 3 * experts * C["hidden_size"] * C["moe_intermediate_size"]
    # BF16 experts take 2 bytes per weight, FP8 experts 1.
    assert bf16_plan.nbytes - fp8_plan.nbytes > 0.6 * expert_bytes
    generator = torch.Generator().manual_seed(5)
    for length in (1, 11, 16, 3):
        hidden = torch.randn((1, length, C["hidden_size"]), generator=generator).bfloat16()
        actual = execute(fp8_engine, fp8_context, dict(hidden=hidden))
        expected = execute(bf16_engine, bf16_context, dict(hidden=hidden))
        assert torch.equal(actual["expert_ids"], expected["expert_ids"])
        assert torch.isfinite(actual["mixed_hidden"].float()).all()
        # Same FP8 values; only the BF16 rounding points differ (scale after the matmul).
        error = (actual["routed_sum"] - expected["routed_sum"]).norm()
        assert error <= 2e-2 * expected["routed_sum"].norm()

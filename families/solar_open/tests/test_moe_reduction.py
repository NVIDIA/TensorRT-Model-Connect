# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Eight active experts retain the original grouped backend's FP32 reduction."""

import sys
import tensorrt as trt
import torch

from transformers import SolarOpenConfig as Config
from transformers.models.solar_open.modeling_solar_open import SolarOpenMoE as MoE
from families.solar_open.decoder import moe
from families.solar_open.graph import Graph
from families.solar_open.tests.math_check import execute, numpy


def test_grouped_expert_reduction_stays_fp32():
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    c = dict(
        hidden_size=64,
        intermediate_size=32,
        moe_intermediate_size=32,
        n_routed_experts=16,
        num_experts_per_tok=8,
        n_shared_experts=1,
        n_group=1,
        topk_group=1,
        norm_topk_prob=True,
        routed_scaling_factor=1.0,
    )
    config = Config(**c)
    config._experts_implementation = "grouped_mm"
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        original = MoE(config)
    finally:
        torch.set_default_dtype(previous)
    original = original.eval().cuda()
    with torch.no_grad():
        for parameter in original.parameters():
            parameter.zero_()
        router = original.gate.wg.weight if hasattr(original.gate, "wg") else original.gate.weight
        router[:, 0] = torch.linspace(-0.5, 0.5, 16, device="cuda", dtype=router.dtype)
        if hasattr(original.gate, "e_score_correction_bias"):
            original.gate.e_score_correction_bias = torch.linspace(
                -0.02, 0.03, 16, device="cuda", dtype=torch.float32
            )
        eye = torch.eye(32, device="cuda", dtype=torch.bfloat16)
        for expert in range(16):
            original.experts.gate_up_proj[expert, :32, :32] = eye
            original.experts.gate_up_proj[expert, 32:, :32] = eye
            original.experts.down_proj[expert, :32, :] = eye * (1 + expert / 8)
    p = "moe"
    weights = {
        p + "." + key: numpy(value)
        for key, value in original.state_dict().items()
        if not key.startswith("experts.")
    }
    for expert in range(16):
        gate, up = original.experts.gate_up_proj[expert].chunk(2, dim=0)
        for name, value in (
            ("gate_proj", gate),
            ("up_proj", up),
            ("down_proj", original.experts.down_proj[expert]),
        ):
            weights[f"{p}.experts.{expert}.{name}.weight"] = numpy(value)
    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    graph = Graph(network, weights)
    hidden = network.add_input("hidden", trt.bfloat16, (1, -1, 64))
    graph.output(moe(graph, hidden, p, c, debug=True), "mixed_hidden")
    profile = builder.create_optimization_profile()
    profile.set_shape("hidden", (1, 1, 64), (1, 11, 64), (1, 16, 64))
    options = builder.create_builder_config()
    options.clear_flag(trt.BuilderFlag.TF32)
    options.add_optimization_profile(profile)
    plan = builder.build_serialized_network(network, options)
    assert plan is not None
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    assert engine
    context = engine.create_execution_context()
    captured = {}

    previous_profile = None

    def observe(frame, event, result):
        if previous_profile is not None:
            previous_profile(frame, event, result)
        if event == "return" and frame.f_code.co_name == "grouped_mm_experts_forward":
            value = frame.f_locals["final_hidden_states"]
            assert value.dtype == torch.float32
            captured["sum"] = value.detach().cpu().clone()

    for length in (1, 11, 3, 1):
        inputs = (
            torch.linspace(0.25, 2.25, 64).reshape(1, 1, 64)
            + torch.arange(length).reshape(1, length, 1) / 32
        ).bfloat16()
        captured.clear()
        previous_profile = sys.getprofile()
        sys.setprofile(observe)
        try:
            with torch.inference_mode():
                expected = original(inputs.cuda()).cpu()
        finally:
            sys.setprofile(previous_profile)
        assert set(captured) == {"sum"}
        actual = execute(engine, context, dict(hidden=inputs))
        torch.testing.assert_close(
            actual["routed_sum"].reshape(length, 64), captured["sum"], atol=5e-5, rtol=5e-5
        )
        torch.testing.assert_close(
            actual["mixed_hidden"].float(), expected.float(), atol=0.015625, rtol=0.015625
        )


def test_varying_experts_and_asymmetric_weights_match_reference():
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    c = dict(
        hidden_size=64,
        intermediate_size=32,
        moe_intermediate_size=32,
        n_routed_experts=16,
        num_experts_per_tok=8,
        n_shared_experts=1,
        n_group=1,
        topk_group=1,
        norm_topk_prob=True,
        routed_scaling_factor=1.0,
    )
    config = Config(**c)
    config._experts_implementation = "grouped_mm"
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        original = MoE(config)
    finally:
        torch.set_default_dtype(previous)
    original = original.eval().cuda()
    generator = torch.Generator(device="cuda").manual_seed(42)
    with torch.no_grad():
        for parameter in original.parameters():
            parameter.copy_(
                torch.randn(
                    parameter.shape, generator=generator, device="cuda", dtype=parameter.dtype
                )
                * 0.2
            )
        if hasattr(original.gate, "e_score_correction_bias"):
            original.gate.e_score_correction_bias.copy_(
                torch.linspace(-0.1, 0.1, 16, device="cuda", dtype=torch.float32)
            )
    p = "moe"
    weights = {
        p + "." + key: numpy(value)
        for key, value in original.state_dict().items()
        if not key.startswith("experts.")
    }
    for expert in range(16):
        gate, up = original.experts.gate_up_proj[expert].chunk(2, dim=0)
        for name, value in (
            ("gate_proj", gate),
            ("up_proj", up),
            ("down_proj", original.experts.down_proj[expert]),
        ):
            weights[f"{p}.experts.{expert}.{name}.weight"] = numpy(value)
    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    graph = Graph(network, weights)
    hidden = network.add_input("hidden", trt.bfloat16, (1, -1, 64))
    graph.output(moe(graph, hidden, p, c, debug=True), "mixed_hidden")
    profile = builder.create_optimization_profile()
    profile.set_shape("hidden", (1, 1, 64), (1, 11, 64), (1, 16, 64))
    options = builder.create_builder_config()
    options.clear_flag(trt.BuilderFlag.TF32)
    options.add_optimization_profile(profile)
    plan = builder.build_serialized_network(network, options)
    assert plan is not None
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    assert engine
    context = engine.create_execution_context()

    for length in (1, 11, 16, 3, 1):
        inputs = (
            torch.randn((1, length, 64), generator=generator, device="cuda", dtype=torch.bfloat16)
            * 0.5
        )
        with torch.inference_mode():
            expected = original(inputs).cpu()
        actual = execute(engine, context, dict(hidden=inputs.cpu()))
        if length > 1:
            assert not torch.equal(actual["expert_ids"][0], actual["expert_ids"][1])
        torch.testing.assert_close(
            actual["mixed_hidden"].float(), expected.float(), atol=0.05, rtol=0.05
        )

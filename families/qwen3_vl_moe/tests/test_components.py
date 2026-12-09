# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Small real TensorRT graphs against the official Qwen3-VL MoE modules."""

import gc
import ml_dtypes
import numpy as np
import pytest

pytestmark = [pytest.mark.gpu, pytest.mark.trt]


@pytest.mark.parametrize("per_head", [False, True])
def test_bf16_rms_norm_rounds_before_gamma(per_head):
    import torch
    import tensorrt as trt
    from transformers.models.qwen3_vl_moe.modeling_qwen3_vl_moe import Qwen3VLMoeTextRMSNorm
    from families.qwen3_vl_moe import graph_ops

    torch.manual_seed(531)
    rows, heads, dimension = 3, 4 if per_head else 1, 8 if per_head else 32
    source = torch.randn(rows, heads * dimension, device="cuda", dtype=torch.bfloat16)
    reference = Qwen3VLMoeTextRMSNorm(dimension).to(device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        reference.weight.uniform_(0.2, 2)
        expected = reference(source.reshape(rows, heads, dimension)).reshape_as(source)
    gamma = reference.weight.detach().float().cpu().numpy()
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    config = builder.create_builder_config()
    config.builder_optimization_level = 1
    inp = net.add_input("input", trt.bfloat16, (rows, heads * dimension))
    eps = graph_ops.add_constant(net, (1, 1), np.array([[1e-6]], np.float32))
    if per_head:
        out = graph_ops.add_rms_norm_per_head(
            net, inp, heads, dimension, gamma, eps, dtype=ml_dtypes.bfloat16, sequence_length=rows
        )
    else:
        out = graph_ops.add_rms_norm(net, inp, dimension, gamma, eps, dtype=ml_dtypes.bfloat16)
    out.name = "output"
    net.mark_output(out)
    plan = builder.build_serialized_network(net, config)
    assert plan is not None
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    actual = torch.empty_like(source)
    context.set_tensor_address("input", source.data_ptr())
    context.set_tensor_address("output", actual.data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    np.testing.assert_array_equal(actual.float().cpu().numpy(), expected.float().cpu().numpy())


def test_bf16_constants_preserve_checkpoint_range_and_storage_lifetime():
    import torch
    import tensorrt as trt
    from families.qwen3_vl_moe.graph_ops import add_constant

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    config = builder.create_builder_config()
    config.builder_optimization_level = 1
    expected = np.array([1, 2**-25, -(2**-25), 65536], dtype=np.float32)
    constant = add_constant(net, (4,), expected.copy(), dtype=ml_dtypes.bfloat16)
    assert constant.dtype == trt.bfloat16
    output = net.add_cast(constant, trt.float32).get_output(0)
    output.name = "output"
    net.mark_output(output)
    gc.collect()
    plan = builder.build_serialized_network(net, config)
    assert plan is not None
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    actual = torch.empty(4, device="cuda", dtype=torch.float32)
    context.set_tensor_address("output", actual.data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    np.testing.assert_array_equal(actual.cpu().numpy(), expected)


@pytest.mark.parametrize("precision", ["fp32", "bf16"])
@pytest.mark.parametrize("experts,top_k", [(4, 2), (12, 8)])
# The batched layout serves prefill chunks, which have at least two rows.
@pytest.mark.parametrize(
    "layout,rows",
    [
        ("gathered", 1),
        ("gathered", 3),
        ("gathered_inputs", 1),
        ("batched", 2),
        ("batched", 3),
        ("batched_inputs", 2),
        ("batched_inputs", 3),
    ],
)
def test_routed_experts_against_official_module(precision, experts, top_k, layout, rows):
    import torch
    import tensorrt as trt
    from transformers.models.qwen3_vl_moe.configuration_qwen3_vl_moe import Qwen3VLMoeTextConfig
    from transformers.models.qwen3_vl_moe.modeling_qwen3_vl_moe import Qwen3VLMoeTextSparseMoeBlock
    from families.qwen3_vl_moe.moe import add_moe

    assert torch.cuda.is_available()
    torch.manual_seed(813)
    torch.backends.cuda.matmul.allow_tf32 = False
    dtype = torch.bfloat16 if precision == "bf16" else torch.float32
    storage = ml_dtypes.bfloat16 if precision == "bf16" else np.float32
    cfg = Qwen3VLMoeTextConfig(
        hidden_size=16,
        intermediate_size=32,
        moe_intermediate_size=12,
        num_experts=experts,
        num_experts_per_tok=top_k,
    )
    reference = Qwen3VLMoeTextSparseMoeBlock(cfg).eval()
    with torch.no_grad():
        for p in reference.parameters():
            p.normal_(0, 0.15)
    reference = reference.to(device="cuda", dtype=dtype)
    source = torch.randn(rows, 16, device="cuda", dtype=dtype)
    with torch.inference_mode():
        expected = reference(source.unsqueeze(0))[0].float().cpu().numpy()
    packed = reference.experts.gate_up_proj.float().cpu().detach().numpy()
    weights = {
        "layer.0.router": reference.gate.weight.float().cpu().detach().numpy().T,
        "layer.0.experts.w_gate": packed[:, :12].transpose(0, 2, 1),
        "layer.0.experts.w_up": packed[:, 12:].transpose(0, 2, 1),
        "layer.0.experts.w_down": reference.experts.down_proj.float()
        .cpu()
        .detach()
        .numpy()
        .transpose(0, 2, 1),
    }
    weights = {k: np.ascontiguousarray(v, dtype=storage) for k, v in weights.items()}
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    config = builder.create_builder_config()
    config.builder_optimization_level = 1
    config.clear_flag(trt.BuilderFlag.TF32)
    work = trt.bfloat16 if precision == "bf16" else trt.float32
    hidden = net.add_input("hidden", work, (rows, 16))
    stems = ("w_gate", "w_up", "w_down")
    stacks = None
    if layout.endswith("_inputs"):
        stacks = [
            net.add_input(stem, work, weights[f"layer.0.experts.{stem}"].shape) for stem in stems
        ]
    output = add_moe(
        net,
        hidden,
        weights,
        "layer.0",
        top_k=top_k,
        dtype=storage,
        batched=layout.startswith("batched"),
        experts=stacks,
    )
    output.name = "output"
    net.mark_output(output)
    plan = builder.build_serialized_network(net, config)
    assert plan is not None
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    out = torch.empty_like(source)
    context.set_tensor_address("hidden", source.data_ptr())
    context.set_tensor_address("output", out.data_ptr())
    bound = {
        stem: torch.from_numpy(weights[f"layer.0.experts.{stem}"].view(np.uint16))
        .cuda()
        .view(dtype)
        if precision == "bf16"
        else torch.from_numpy(weights[f"layer.0.experts.{stem}"]).cuda()
        for stem in stems
    }
    if stacks is not None:
        for stem, tensor in bound.items():
            context.set_tensor_address(stem, tensor.data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    actual = out.float().cpu().numpy()
    if precision == "fp32":
        np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=1e-4)
    else:
        np.testing.assert_allclose(actual, expected, atol=0.005, rtol=0.02)

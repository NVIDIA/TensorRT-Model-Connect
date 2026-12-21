# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import onnx
import torch
from diffusers.models.transformers.transformer_ltx2 import LTX2AdaLayerNormSingle
from onnx import TensorProto, helper

from families.ltx2.export import (
    ConditioningLinear,
    FixedTimestepEmbedding,
    preserve_bf16_elementwise_rounding,
)


def test_conditioning_projection_rounds_after_accumulating_partial_products():
    generator = torch.Generator().manual_seed(42)
    x = torch.randint(-32, 33, (2, 3, 513), generator=generator).bfloat16()
    layer = torch.nn.Linear(513, 7, dtype=torch.bfloat16)
    with torch.no_grad():
        layer.weight.copy_(torch.randint(-32, 33, layer.weight.shape, generator=generator))
        layer.bias.copy_(torch.arange(1, 8) / 4)
        expected = torch.nn.functional.linear(x.double(), layer.weight.double(), layer.bias.double())
        actual = ConditioningLinear(layer)(x)
    torch.testing.assert_close(actual, expected.bfloat16(), rtol=0, atol=0)


def test_fixed_timestep_embedding_preserves_bf16_conditioning():
    torch.manual_seed(42)
    original = LTX2AdaLayerNormSingle(16, num_mod_params=4).to(torch.bfloat16).eval()
    timesteps = torch.linspace(1000, 25, 40)
    fixed = FixedTimestepEmbedding(original, timesteps, batch_size=2)

    with torch.inference_mode():
        for timestep in timesteps:
            batch = timestep.repeat(2)
            expected = original(batch, batch_size=2, hidden_dtype=torch.bfloat16)
            actual = fixed(batch, batch_size=2, hidden_dtype=torch.bfloat16)
            for observed, reference in zip(actual, expected, strict=True):
                torch.testing.assert_close(observed, reference, rtol=0, atol=0)


def test_joint_onnx_preserves_bf16_multiply_and_add_rounding(tmp_path):
    bf16 = TensorProto.BFLOAT16
    fp32 = TensorProto.FLOAT
    graph = helper.make_graph(
        [
            helper.make_node("Mul", ["hidden", "scale"], ["scaled"], name="multiply"),
            helper.make_node("Add", ["scaled", "shift"], ["modulated"], name="add"),
            helper.make_node("Add", ["residual", "residual"], ["sum"], name="fp32_add"),
            helper.make_node("MatMul", ["modulated", "weight"], ["product"], name="linear"),
            helper.make_node("Add", ["product", "bias"], ["projection"], name="bias"),
        ],
        "joint_modulation",
        [
            helper.make_tensor_value_info("hidden", bf16, [2]),
            helper.make_tensor_value_info("scale", bf16, [2]),
            helper.make_tensor_value_info("shift", bf16, [2]),
            helper.make_tensor_value_info("residual", fp32, [2]),
            helper.make_tensor_value_info("weight", bf16, [2, 2]),
            helper.make_tensor_value_info("bias", bf16, [2]),
        ],
        [
            helper.make_tensor_value_info("modulated", bf16, [2]),
            helper.make_tensor_value_info("sum", fp32, [2]),
            helper.make_tensor_value_info("projection", bf16, [2]),
        ],
    )
    path = tmp_path / "modulation.onnx"
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)]), path)

    preserve_bf16_elementwise_rounding(path)

    model = onnx.load(path)
    onnx.checker.check_model(model, full_check=True)
    nodes = model.graph.node
    assert [node.op_type for node in nodes] == [
        "Cast",
        "Cast",
        "Mul",
        "Cast",
        "Cast",
        "Cast",
        "Add",
        "Cast",
        "Add",
        "MatMul",
        "Add",
    ]
    assert [node.attribute[0].i for node in nodes if node.op_type == "Cast"] == [
        fp32,
        fp32,
        bf16,
        fp32,
        fp32,
        bf16,
    ]
    assert list(nodes[3].output) == ["scaled"]
    assert list(nodes[4].input) == ["scaled"]
    assert list(nodes[7].output) == ["modulated"]
    assert list(nodes[8:]) == list(graph.node[2:])

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check family graph export and prompt preprocessing contracts."""

import pytest


@pytest.mark.parametrize("affine", [False, True])
@pytest.mark.parametrize("epsilon", [None, 1e-6])
def test_explicit_rms_matches_pytorch(affine, epsilon):
    import torch
    from families.kandinsky5.graph import RootMeanSquareNorm

    torch.manual_seed(42)
    original = torch.nn.RMSNorm(128, eps=epsilon, elementwise_affine=affine)
    with torch.inference_mode():
        if affine:
            original.weight.uniform_(0.5, 1.5)
        values = torch.randn(1, 1024, 20, 128)
        torch.testing.assert_close(
            RootMeanSquareNorm(original)(values), original(values), atol=2e-6, rtol=1e-5
        )


def test_prompt_tables_preserve_html5_edge_cases(tmp_path):
    from families.kandinsky5.runtime.generate_prompt_tables import main

    header = tmp_path / "prompt_tables.h"
    main(header)
    named, remainder = (
        header.read_text(encoding="utf-8").split("kNamedReferences[] = {\n", 1)[1].split("};", 1)
    )
    names = [line.split('"')[1] for line in named.splitlines()]
    assert names == sorted(set(names))
    assert r'{"amp", "\x26"}' in named
    assert r'{"amp;", "\x26"}' in named
    assert r'{"NotEqualTilde;", "\xe2\x89\x82\xcc\xb8"}' in named
    assert r'{0x80, "\xe2\x82\xac"}' in remainder
    assert '{0xfdd0, ""}' in remainder
    whitespace = remainder.split("kWhitespace[] = {\n", 1)[1].split("};", 1)[0]
    assert {int(line.strip().rstrip(","), 16) for line in whitespace.splitlines()} == {
        codepoint for codepoint in range(0x110000) if chr(codepoint).isspace()
    }


def test_rotary_export_retains_publisher_precision(tmp_path, monkeypatch):
    import sys
    from unittest.mock import Mock

    import onnx
    import torch

    diffusers = pytest.importorskip("diffusers")
    from families.kandinsky5.graph import DenoisingGraph, export_plan

    torch.manual_seed(53)
    source = diffusers.Kandinsky5Transformer3DModel(
        in_visual_dim=4,
        in_text_dim=8,
        in_text_dim2=8,
        time_dim=16,
        model_dim=16,
        ff_dim=32,
        num_text_blocks=1,
        num_visual_blocks=2,
        axes_dims=(2, 2, 4),
    ).eval()
    graph = DenoisingGraph(source)
    graph.visual_grid = (1, 2, 2)
    inputs = (torch.randn(1, 4, 4, 4), torch.randn(1, 3, 8), torch.randn(1, 8), torch.ones(1))

    class OnnxReady(Exception):
        pass

    tensorrt = Mock()
    tensorrt.NetworkDefinitionCreationFlag.STRONGLY_TYPED = 0
    tensorrt.OnnxParser.return_value.parse_from_file.side_effect = OnnxReady
    monkeypatch.setitem(sys.modules, "tensorrt", tensorrt)
    with pytest.raises(OnnxReady):
        export_plan(
            graph,
            inputs,
            ("sample", "conditioning", "pooled", "timestep"),
            "prediction",
            tmp_path,
            mode="denoiser",
        )

    model = onnx.shape_inference.infer_shapes(onnx.load(tmp_path / "graph.onnx"))
    producers = {output: node for node in model.graph.node for output in node.output}
    tensors = {x.name: x.type.tensor_type.elem_type for x in model.graph.value_info}
    rotary_products = []
    for cast in model.graph.node:
        if cast.op_type != "Cast" or not any(
            attr.name == "to" and attr.i == onnx.TensorProto.BFLOAT16 for attr in cast.attribute
        ):
            continue
        reshape = producers[cast.input[0]]
        if reshape.op_type != "Reshape":
            continue
        reduction = producers[reshape.input[0]]
        if reduction.op_type != "ReduceSum":
            continue
        product = producers[reduction.input[0]]
        assert product.op_type == "Mul"
        assert tensors[product.output[0]] == tensors[reduction.output[0]] == onnx.TensorProto.FLOAT
        rotary_products.append(product)

    # Query and key rotations for each text and visual block.
    assert len(rotary_products) == 2 * (
        source.config.num_text_blocks + source.config.num_visual_blocks
    )

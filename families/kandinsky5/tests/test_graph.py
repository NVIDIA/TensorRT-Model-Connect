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
    inputs = (
        torch.randn(1, 4, 4, 4),
        torch.randn(1, 3, 8),
        torch.randn(1, 8),
        torch.ones(1),
        torch.arange(2, dtype=torch.int32),
    )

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
            ("sample", "conditioning", "pooled", "timestep", "visual_positions"),
            "prediction",
            tmp_path,
            mode="denoiser",
        )

    model = onnx.shape_inference.infer_shapes(onnx.load(tmp_path / "graph.onnx"))
    depends_on_visual_positions = {"visual_positions"}
    visual_trigonometry = set()
    for node in model.graph.node:
        if depends_on_visual_positions.intersection(node.input):
            depends_on_visual_positions.update(node.output)
            visual_trigonometry.add(node.op_type)
    assert {"Sin", "Cos"} <= visual_trigonometry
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


@pytest.mark.gpu
@pytest.mark.parametrize("dynamic", [False, True], ids=["visual", "text"])
def test_rotary_tensor_rt_matches_separate_fp32_products(tmp_path, dynamic):
    import tensorrt as trt
    import torch
    from diffusers.models.transformers.transformer_kandinsky import (
        Kandinsky5RoPE1D,
        Kandinsky5RoPE3D,
    )

    from families.kandinsky5.rotary import bind_rotary

    class Rotation(torch.nn.Module):
        def forward(self, table, values):
            rotated = (table * values).sum(-1)
            return rotated.reshape(*values.shape[:4], 2).to(torch.bfloat16).float()

    generator = torch.Generator().manual_seed(53)
    if dynamic:
        table = Kandinsky5RoPE1D(64)(torch.arange(512)).unsqueeze(0)
    else:
        sizes = (1, 64, 64)
        table = Kandinsky5RoPE3D((16, 24, 24))(
            (1, *sizes), [torch.arange(size) for size in sizes]
        ).flatten(1, 3)
    values = torch.randn(1, table.shape[1], 4, 32, 1, 2, generator=generator)
    rotation = Rotation()
    export_inputs = (table[:, :32], values[:, :32]) if dynamic else (table, values)
    path = tmp_path / "rotation.onnx"
    with torch.inference_mode():
        torch.onnx.export(
            rotation,
            export_inputs,
            str(path),
            opset_version=17,
            dynamo=False,
            input_names=["table", "values"],
            output_names=["rotation"],
            dynamic_axes={name: {1: "sequence"} for name in ("table", "values", "rotation")}
            if dynamic
            else None,
        )

    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(network, logger)
    assert parser.parse_from_file(str(path))
    bind_rotary(network, path, 1)
    config = builder.create_builder_config()
    config.clear_flag(trt.BuilderFlag.TF32)
    if dynamic:
        profile = builder.create_optimization_profile()
        profile.set_shape("table", (1, 1, 1, 32, 2, 2), (1, 32, 1, 32, 2, 2), table.shape)
        profile.set_shape("values", (1, 1, 4, 32, 1, 2), (1, 32, 4, 32, 1, 2), values.shape)
        assert config.add_optimization_profile(profile) == 0
    serialized = builder.build_serialized_network(network, config)
    assert serialized is not None
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(serialized)
    assert engine is not None
    context = engine.create_execution_context()
    table, values = table.cuda(), values.cuda()
    expected = rotation(table, values)
    actual = torch.empty_like(expected)
    for name, tensor in (("table", table), ("values", values)):
        assert context.set_input_shape(name, tensor.shape)
        assert context.set_tensor_address(name, tensor.data_ptr())
    assert context.set_tensor_address("rotation", actual.data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_bf16_denoiser_keeps_the_publisher_fp32_modules():
    import torch

    from families.kandinsky5.graph import BFloat16DenoisingGraph, RootMeanSquareNorm

    class Transformer(torch.nn.Module):
        _keep_in_fp32_modules = ["time_embeddings"]

        def __init__(self):
            super().__init__()
            self.time_embeddings = torch.nn.Linear(2, 2)
            self.visual_embeddings = torch.nn.Linear(2, 2)
            self.norm = torch.nn.RMSNorm(2)

    model = Transformer()
    wrapper = BFloat16DenoisingGraph(model)
    assert model.time_embeddings.weight.dtype == torch.float32
    assert model.visual_embeddings.weight.dtype == torch.bfloat16
    assert isinstance(model.norm, RootMeanSquareNorm)
    assert model.norm.weight.dtype == torch.bfloat16

    seen = []

    class Graph(torch.nn.Module):
        def forward(self, *inputs):
            seen.extend(value.dtype for value in inputs)
            return inputs[0]

    wrapper.graph = Graph()
    positions = torch.arange(4, dtype=torch.int32)
    prediction = wrapper(
        torch.ones(1, 2), torch.ones(1, 2), torch.ones(1, 2), torch.ones(1), positions
    )
    assert seen == [torch.bfloat16] * 4 + [torch.int32]
    assert prediction.dtype == torch.float32

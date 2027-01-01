# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP32 MLA and expert math with explicit interchangeable BF16 weight inputs."""

import gc
from pathlib import Path
import torch


class GatherExperts(torch.nn.Module):
    """Evaluate selected experts and retain the source's expert-ID sum order."""

    def __init__(self, original, topk):
        super().__init__()
        self.gate_up_proj = original.gate_up_proj
        self.down_proj = original.down_proj
        self.topk = topk

    def forward(self, hidden, indices, weights):
        indices, order = torch.sort(indices, dim=-1)
        weights = weights.gather(-1, order)
        result = torch.zeros_like(hidden)
        for slot in range(self.topk):
            selected = indices[:, slot]
            gate, up = torch.bmm(
                hidden[:, None, :], self.gate_up_proj[selected].transpose(-1, -2)
            ).chunk(2, dim=-1)
            projected = torch.bmm(
                torch.nn.functional.silu(gate) * up,
                self.down_proj[selected].transpose(-1, -2),
            )[:, 0]
            result = result + projected * weights[:, slot, None]
        return result


class LayerGraph(torch.nn.Module):
    def __init__(self, original, topk):
        super().__init__()
        self.model = original
        original.mlp.experts = GatherExperts(original.mlp.experts, topk)

    def forward(self, hidden, cos, sin):
        positions = torch.arange(hidden.shape[1], device=hidden.device)
        mask = torch.where(
            positions[None, :] <= positions[:, None], 0.0, torch.finfo(torch.float32).min
        )[None, None]
        return self.model(
            hidden,
            attention_mask=mask,
            position_ids=positions[None],
            use_cache=False,
            position_embeddings=(cos, sin),
        )


class EmbeddingGraph(torch.nn.Module):
    def __init__(self, config):
        super().__init__()
        self.embedding = torch.nn.Embedding(config.vocab_size, config.hidden_size)

    def forward(self, input_ids):
        return self.embedding(input_ids.long())


class HeadGraph(torch.nn.Module):
    def __init__(self, config):
        super().__init__()
        from transformers.models.mistral4.modeling_mistral4 import Mistral4RMSNorm

        self.norm = Mistral4RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.head = torch.nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    def forward(self, hidden):
        return self.head(self.norm(hidden[:, hidden.shape[1] - 1]))[0]


def store_weight_inputs(path: Path, weight_names):
    """Type parameter inputs as their stored BF16 values and widen them to FP32 in the graph."""
    import onnx

    model = onnx.load(str(path))
    graph = model.graph
    weights = set(weight_names)
    widened = {}
    casts = []
    for value in graph.input:
        if value.name not in weights:
            continue
        if value.type.tensor_type.elem_type != onnx.TensorProto.FLOAT:
            raise RuntimeError("mistral4 parameter input is not FP32: " + value.name)
        value.type.tensor_type.elem_type = onnx.TensorProto.BFLOAT16
        widened[value.name] = value.name + "_fp32"
        casts.append(
            onnx.helper.make_node(
                "Cast", [value.name], [widened[value.name]], to=onnx.TensorProto.FLOAT
            )
        )
    if set(widened) != weights:
        raise RuntimeError("mistral4 parameter inputs changed during ONNX export")
    nodes = list(graph.node)
    for node in nodes:
        node.input[:] = [widened.get(name, name) for name in node.input]
    del graph.node[:]
    graph.node.extend(casts + nodes)
    onnx.save(model, str(path))


def export_plan(
    module, inputs, input_names, output_name, directory: Path, widths, *, verbose=False
):
    """Export parameters as BF16 inputs; one layer engine serves every layer."""
    import tensorrt as trt

    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "graph.onnx"
    parameters = list(module.state_dict().items())
    weight_names = ["w" + str(i) for i in range(len(parameters))]
    names = list(input_names) + weight_names
    dynamic = {name: {1: "sequence"} for name in input_names}
    if output_name in ("hidden", "next_hidden"):
        dynamic[output_name] = {1: "sequence"}
    with torch.inference_mode():
        torch.onnx.export(
            module.cpu().eval(),
            inputs,
            str(path),
            input_names=names,
            output_names=[output_name],
            dynamic_axes=dynamic,
            opset_version=17,
            dynamo=False,
            export_params=False,
            do_constant_folding=False,
            keep_initializers_as_inputs=True,
        )
    metadata = [(name, list(value.shape)) for name, value in parameters]
    del module, parameters
    gc.collect()
    store_weight_inputs(path, weight_names)
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(path)):
        raise RuntimeError("\n".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    if [network.get_input(i).name for i in range(network.num_inputs)] != names:
        raise RuntimeError("mistral4 parameter inputs changed during ONNX export")
    config = builder.create_builder_config()
    config.builder_optimization_level = 3
    config.clear_flag(trt.BuilderFlag.TF32)
    profile = builder.create_optimization_profile()
    for name, width in zip(input_names, widths):

        def shape(length):
            return (1, length) if width is None else (1, length, width)

        profile.set_shape(name, shape(1), shape(32), shape(64))
    config.add_optimization_profile(profile)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("mistral4 TensorRT engine build failed")
    return memoryview(plan), metadata

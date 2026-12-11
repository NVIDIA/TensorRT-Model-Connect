# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The three mathematical components of Sana; TensorRT owns GPU lowering."""
from pathlib import Path
import torch
import tensorrt as trt


class TextGraph(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):
        return self.model(input_ids=input_ids.to(torch.int64),
            attention_mask=attention_mask.to(torch.int64), use_cache=False, return_dict=False)[0]


class DenoisingGraph(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, sample, timestep, encoder_hidden_states, encoder_attention_mask):
        return self.model(sample, encoder_hidden_states=encoder_hidden_states,
            encoder_attention_mask=encoder_attention_mask.to(torch.int64),
            timestep=timestep, return_dict=False)[0]


class DecodeGraph(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, latents):
        return self.model.decode(latents, return_dict=False)[0]


def export_plan(module, inputs, names, output, directory: Path, *, text_lengths=None, verbose=False):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "graph.onnx"
    axes = None if text_lengths is None else {
        "input_ids": {1: "text_length"}, "attention_mask": {1: "text_length"},
        "hidden_states": {1: "text_length"}}
    with torch.inference_mode():
        torch.onnx.export(module.cpu().eval(), inputs, str(path), input_names=list(names),
            output_names=[output], dynamic_axes=axes, opset_version=17, dynamo=False,
            external_data=True, do_constant_folding=True)
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(path)):
        raise RuntimeError("sana graph import failed: " + "\n".join(
            str(parser.get_error(index)) for index in range(parser.num_errors)))
    if [network.get_input(index).name for index in range(network.num_inputs)] != list(names):
        raise ValueError("sana graph inputs disagree with the native component contract")
    config = builder.create_builder_config()
    config.builder_optimization_level = 3
    config.clear_flag(trt.BuilderFlag.TF32)
    if text_lengths is not None:
        minimum, maximum = text_lengths
        profile = builder.create_optimization_profile()
        for name in names:
            profile.set_shape(name, (1, minimum), (1, maximum), (1, maximum))
        config.add_optimization_profile(profile)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("sana TensorRT component build failed")
    return bytes(plan)

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Export the checkpoint's mathematical components; TensorRT owns execution lowering."""

import gc
from pathlib import Path

import torch
import tensorrt as trt


class TextGraph(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids):
        return self.model(input_ids=input_ids.to(torch.int64))[0]


class DenoisingGraph(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, sample, timestep, encoder_hidden_states):
        return self.model(sample, timestep, encoder_hidden_states=encoder_hidden_states,
                          return_dict=False)[0]


class DecodeGraph(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, latents):
        return self.model.decode(latents, return_dict=False)[0]


def export_plan(module, inputs, names, output, directory: Path, *, verbose=False):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "graph.onnx"
    with torch.inference_mode():
        torch.onnx.export(module.cpu().eval(), inputs, str(path), input_names=list(names),
                          output_names=[output], opset_version=17, dynamo=False,
                          external_data=True, do_constant_folding=True)
    gc.collect()
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(path)):
        raise RuntimeError("ldm_text2im graph import failed: " + "\n".join(
            str(parser.get_error(index)) for index in range(parser.num_errors)))
    if [network.get_input(index).name for index in range(network.num_inputs)] != list(names):
        raise ValueError("ldm_text2im graph inputs disagree with the native component contract")
    config = builder.create_builder_config()
    config.builder_optimization_level = 3
    config.clear_flag(trt.BuilderFlag.TF32)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("ldm_text2im TensorRT component build failed")
    return bytes(plan)

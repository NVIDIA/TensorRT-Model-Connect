# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The convolutional, squeezed transformer and learned upsampling graph."""
import torch
import tensorrt as trt


class FeatureGraph(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_values):
        return self.model(input_values=input_values, return_dict=False)[0]


def export_plan(model, directory, *, verbose=False):
    path = directory / "features.onnx"
    graph = FeatureGraph(model.cpu().eval()).eval()
    example = torch.zeros(1, 16000)
    with torch.inference_mode():
        shape = graph(example).shape
        torch.onnx.export(graph, (example,), str(path), input_names=["input_values"],
            output_names=["features"], opset_version=17, dynamo=False,
            external_data=True, do_constant_folding=True)
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(path)):
        raise RuntimeError("sew graph import failed: " + "\n".join(
            str(parser.get_error(index)) for index in range(parser.num_errors)))
    config = builder.create_builder_config()
    config.builder_optimization_level = 3
    config.clear_flag(trt.BuilderFlag.TF32)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("sew TensorRT build failed")
    return bytes(plan), int(shape[1]), int(shape[2])

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compile CWM graph stages with weights supplied as TensorRT inputs."""

from pathlib import Path

import torch


class DecoderGraph(torch.nn.Module):
    def __init__(self, decoder):
        super().__init__()
        self.decoder = decoder

    def forward(self, hidden, mask, cos, sin):
        return self.decoder(
            hidden,
            attention_mask=mask,
            position_embeddings=(cos, sin),
            use_cache=False,
        )


class OutputGraph(torch.nn.Module):
    def __init__(self, norm, head):
        super().__init__()
        self.norm = norm
        self.head = head

    def forward(self, hidden):
        return self.head(self.norm(hidden[:, -1, :]))


def export_plan(module, inputs, names, axes, output, max_length, directory: Path, *, verbose):
    """Export one dynamic sequence profile with a stable parameter binding order."""
    import tensorrt as trt

    directory.mkdir()
    model_path = directory / "graph.onnx"
    weights = list(module.state_dict())
    parameters = [f"w{i}" for i in range(len(weights))]
    input_names = [*names, *parameters]
    dynamic = {
        name: {axis: "sequence" for axis in dimensions}
        for name, dimensions in axes.items()
    }
    if output != "logits":
        dynamic[output] = {1: "sequence"}
    with torch.inference_mode():
        torch.onnx.export(
            module.eval(),
            inputs,
            str(model_path),
            input_names=input_names,
            output_names=[output],
            dynamic_axes=dynamic,
            opset_version=17,
            dynamo=False,
            export_params=False,
            do_constant_folding=False,
            keep_initializers_as_inputs=True,
        )

    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(model_path)):
        raise RuntimeError("\n".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    if [network.get_input(i).name for i in range(network.num_inputs)] != input_names:
        raise RuntimeError("CWM ONNX exporter changed the engine input order")
    profile = builder.create_optimization_profile()
    for name, example in zip(names, inputs, strict=True):
        shapes = [
            tuple(length if axis in axes[name] else size for axis, size in enumerate(example.shape))
            for length in (1, min(32, max_length), max_length)
        ]
        profile.set_shape(name, *shapes)
    config = builder.create_builder_config()
    config.builder_optimization_level = 3
    config.clear_flag(trt.BuilderFlag.TF32)
    if config.add_optimization_profile(profile) < 0:
        raise RuntimeError("CWM could not add the TensorRT sequence profile")
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError(f"CWM could not build the TensorRT engine for {output}")
    return memoryview(plan), weights

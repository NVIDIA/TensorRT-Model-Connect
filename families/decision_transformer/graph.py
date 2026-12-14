# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Export the upstream causal mathematical graph with explicit trajectory inputs."""
from pathlib import Path
import torch
import tensorrt as trt


class TrajectoryGraph(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, states, actions, returns_to_go, timesteps, attention_mask):
        output = self.model(states=states, actions=actions, returns_to_go=returns_to_go,
            timesteps=timesteps.to(torch.int64), attention_mask=attention_mask.to(torch.int64),
            return_dict=False)
        return output[0], output[1], output[2]


def export_plan(module, steps, directory: Path, *, verbose=False):
    path = directory / "graph.onnx"
    names = ["states", "actions", "returns_to_go", "timesteps", "attention_mask"]
    outputs = ["state_predictions", "action_predictions", "return_predictions"]
    inputs = (torch.zeros(1, steps, module.model.config.state_dim),
        torch.zeros(1, steps, module.model.config.act_dim), torch.zeros(1, steps, 1),
        torch.zeros((1, steps), dtype=torch.int32), torch.ones((1, steps), dtype=torch.int32))
    with torch.inference_mode():
        torch.onnx.export(module.cpu().eval(), inputs, str(path), input_names=names,
            output_names=outputs, opset_version=17, dynamo=False, external_data=True,
            do_constant_folding=True)
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(path)):
        raise RuntimeError("decision_transformer graph import failed: " + "\n".join(
            str(parser.get_error(index)) for index in range(parser.num_errors)))
    if [network.get_input(index).name for index in range(network.num_inputs)] != names:
        raise ValueError("decision_transformer graph inputs disagree with its native contract")
    config = builder.create_builder_config()
    config.builder_optimization_level = 3
    config.clear_flag(trt.BuilderFlag.TF32)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("decision_transformer TensorRT build failed")
    return bytes(plan)

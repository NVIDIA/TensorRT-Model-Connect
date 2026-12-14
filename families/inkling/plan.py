# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Export typed ONNX graphs to TensorRT plans with bounded profiles."""

from dataclasses import dataclass
from pathlib import Path

import torch

BF16 = torch.bfloat16
PREFILL_ROWS = 32

@dataclass(frozen=True)
class Input:
    shape: tuple[int, ...]
    dtype: torch.dtype = BF16
    dynamic: dict[int, str] | None = None


@dataclass(frozen=True)
class Plan:
    graph: torch.nn.Module
    inputs: dict[str, Input]
    outputs: tuple[str, ...]
    cache_min: int = 1
    cache_max: int = 1


def compile_plan(plan, destination, folder, *, verbose=False):
    import tensorrt as trt

    class StreamWriter(trt.IStreamWriter):
        def __init__(self, output):
            super().__init__()
            self.output = output

        def write(self, data):
            return self.output.write(data)

    onnx = Path(folder) / "network.onnx"
    axes = {name: spec.dynamic for name, spec in plan.inputs.items() if spec.dynamic}
    with torch.inference_mode():
        torch.onnx.export(
            plan.graph.eval(), tuple(torch.zeros(spec.shape, dtype=spec.dtype) for spec in plan.inputs.values()),
            str(onnx), input_names=list(plan.inputs), output_names=list(plan.outputs),
            dynamic_axes=axes, opset_version=18, dynamo=False,
        )
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(onnx)):
        raise RuntimeError("\n".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    options = builder.create_builder_config()
    options.builder_optimization_level = 1
    options.clear_flag(trt.BuilderFlag.TF32)
    if axes:
        profile = builder.create_optimization_profile()
        for name, dimensions in axes.items():
            optimum = plan.inputs[name].shape
            lower = list(optimum)
            upper = list(optimum)
            for dim, symbol in dimensions.items():
                if symbol == "samples":
                    lower[dim], upper[dim] = plan.cache_min, plan.cache_max
                elif symbol == "total":
                    lower[dim], upper[dim] = plan.cache_min + 1, plan.cache_max + PREFILL_ROWS
                elif symbol == "cache":
                    lower[dim], upper[dim] = plan.cache_min, plan.cache_max
                else:
                    lower[dim], upper[dim] = 1, PREFILL_ROWS
            profile.set_shape(name, tuple(lower), optimum, tuple(upper))
        options.add_optimization_profile(profile)
    if not builder.build_serialized_network_to_stream(network, options, StreamWriter(destination)):
        raise RuntimeError("Inkling TensorRT plan compilation failed")

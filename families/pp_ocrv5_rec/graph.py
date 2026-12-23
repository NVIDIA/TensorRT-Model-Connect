# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Export the reference's mathematical graph; TensorRT owns lowering.

The engine computes in fp16 (the default) or fp32. Its input pixels and output
probabilities are fp32 in both cases; the fp16 engine casts at both ends.
"""
import torch
import tensorrt as trt


_DTYPES = {"fp16": torch.float16, "fp32": torch.float32}


class RecognitionGraph(torch.nn.Module):
    def __init__(self, model, dtype):
        super().__init__()
        self.model = model.to(dtype)
        self.dtype = dtype

    def forward(self, pixel_values):
        probabilities = self.model(pixel_values=pixel_values.to(self.dtype)).last_hidden_state
        return probabilities.float()


def export_plan(model, directory, *, precision="fp16", verbose=False):
    if precision not in _DTYPES:
        raise ValueError(f"pp_ocrv5_rec builds in fp16 or fp32, not {precision!r}")
    path = directory / "recognition.onnx"
    graph = RecognitionGraph(model.cpu().eval(), _DTYPES[precision])
    example = torch.zeros(1, 3, 48, 320)
    with torch.inference_mode():
        sequence_length = graph(example).shape[1]
        torch.onnx.export(graph, (example,), str(path), input_names=["pixel_values"],
            output_names=["probabilities"], opset_version=17, dynamo=False,
            external_data=True, do_constant_folding=True)
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(path)):
        raise RuntimeError("pp_ocrv5_rec graph import failed: " + "\n".join(
            str(parser.get_error(index)) for index in range(parser.num_errors)))
    config = builder.create_builder_config()
    config.builder_optimization_level = 3
    config.clear_flag(trt.BuilderFlag.TF32)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("pp_ocrv5_rec TensorRT build failed")
    return bytes(plan), int(sequence_length)

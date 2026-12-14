# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Export the reference's mathematical graph; TensorRT owns lowering."""
import torch


def nearest_expand(values, scale):
    """Integer nearest-neighbor expansion preserves each source pixel's full block."""
    return values.repeat_interleave(scale, dim=-2).repeat_interleave(scale, dim=-1)


class DetectionGraph(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, pixel_values):
        features = self.model.model.backbone(pixel_values).feature_maps
        projected = [layer(value) for layer, value in zip(self.model.model.layer, features)]
        neck = self.model.model.neck
        fused = [layer(value) for layer, value in zip(neck.insert_conv, projected)]
        for index in (2, 1, 0):
            fused[index] = fused[index] + nearest_expand(fused[index + 1], 2)
        convolved = [layer(value) for layer, value in zip(neck.input_conv, fused)]
        expanded = [nearest_expand(value, scale) for value, scale in zip(convolved, (1, 2, 4, 8))]
        return self.model.head(torch.cat(expanded[::-1], dim=1))


def export_plan(model, directory, *, verbose=False):
    import tensorrt as trt

    path = directory / "detection.onnx"
    graph = DetectionGraph(model.cpu().eval())
    example = torch.zeros(1, 3, 960, 960)
    with torch.inference_mode():
        torch.onnx.export(graph, (example,), str(path), input_names=["pixel_values"],
            output_names=["probabilities"], opset_version=17, dynamo=False,
            external_data=True, do_constant_folding=True)
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(path)):
        raise RuntimeError("pp_ocrv5_det graph import failed: " + "\n".join(
            str(parser.get_error(index)) for index in range(parser.num_errors)))
    config = builder.create_builder_config()
    config.builder_optimization_level = 3
    config.clear_flag(trt.BuilderFlag.TF32)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("pp_ocrv5_det TensorRT build failed")
    return bytes(plan)

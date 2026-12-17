# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Export the detector's graph with raw focal logits and normalized boxes."""
import torch


def bilinear_sample(values, grid):
    """Zero-padded sampling with half-pixel coordinates, expressed as scalar math and gathers."""
    batch, channels, height, width = values.shape
    rows, columns = grid.shape[1:3]
    x = (grid[..., 0] + 1) * (width / 2) - 0.5
    y = (grid[..., 1] + 1) * (height / 2) - 0.5
    x0, y0 = x.floor(), y.floor()
    dx, dy = x - x0, y - y0
    flattened = values.flatten(2)

    def at(px, py):
        valid = (px >= 0) & (px < width) & (py >= 0) & (py < height)
        indices = (py.clamp(0, height - 1).to(torch.int64) * width
                   + px.clamp(0, width - 1).to(torch.int64))
        indices = indices.reshape(batch, 1, rows * columns).expand(batch, channels, rows * columns)
        samples = flattened.gather(2, indices).reshape(batch, channels, rows, columns)
        return samples * valid.unsqueeze(1).to(values.dtype)

    top = at(x0, y0) * (1 - dx).unsqueeze(1) + at(x0 + 1, y0) * dx.unsqueeze(1)
    bottom = at(x0, y0 + 1) * (1 - dx).unsqueeze(1) + at(x0 + 1, y0 + 1) * dx.unsqueeze(1)
    return top * (1 - dy).unsqueeze(1) + bottom * dy.unsqueeze(1)


def deformable_attention(value, spatial_shapes, locations, weights, num_points, method="default"):
    if method != "default":
        raise NotImplementedError("deimv2 implements bilinear deformable attention")
    batch, _, heads, width = value.shape
    queries = locations.shape[1]
    levels = value.permute(0, 2, 3, 1).flatten(0, 1).split(
        [height * columns for height, columns in spatial_shapes], dim=-1)
    grids = (2 * locations - 1).permute(0, 2, 1, 3, 4).flatten(0, 1).split(num_points, dim=-2)
    samples = []
    for level, (height, columns) in enumerate(spatial_shapes):
        image = levels[level].reshape(batch * heads, width, height, columns)
        samples.append(bilinear_sample(image, grids[level]))
    weights = weights.permute(0, 2, 1, 3).reshape(batch * heads, 1, queries, sum(num_points))
    output = (torch.cat(samples, dim=-1) * weights).sum(-1).reshape(batch, heads * width, queries)
    return output.transpose(1, 2).contiguous()


class DetectionGraph(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, pixel_values):
        result = self.model(pixel_values=pixel_values)
        return result.logits, result.pred_boxes


def export_plan(model, directory, *, verbose=False):
    import tensorrt as trt

    from transformers.models.deimv2.modeling_deimv2 import Deimv2MultiscaleDeformableAttention

    for layer in model.modules():
        if isinstance(layer, Deimv2MultiscaleDeformableAttention):
            layer.ms_deformable_attn_core = deformable_attention
    path = directory / "detection.onnx"
    with torch.inference_mode():
        torch.onnx.export(DetectionGraph(model.cpu().eval()).eval(), (torch.zeros(1, 3, 640, 640),),
            str(path), input_names=["pixel_values"], output_names=["logits", "boxes"],
            opset_version=17, dynamo=False, external_data=True, do_constant_folding=True)
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(path)):
        raise RuntimeError("deimv2 graph import failed: " + "\n".join(
            str(parser.get_error(index)) for index in range(parser.num_errors)))
    config = builder.create_builder_config()
    config.builder_optimization_level = 3
    config.clear_flag(trt.BuilderFlag.TF32)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("deimv2 TensorRT build failed")
    return bytes(plan)

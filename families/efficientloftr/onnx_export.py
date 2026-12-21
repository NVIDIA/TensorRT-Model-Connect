# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Export the fixed EfficientLoFTR image-pair graph to ONNX."""

import io

HEIGHT, WIDTH = 480, 640
PRECISIONS = ("fp16", "fp32")


def _fold_batch_norm(weight, norm):
    import torch

    scale = norm.weight / torch.sqrt(norm.running_var + norm.eps)
    return weight * scale.reshape(-1, 1, 1, 1), norm.bias - norm.running_mean * scale


def fuse_repvgg_blocks(model):
    """Replace every backbone RepVGG block by one 3x3 convolution with bias.

    A block sums a 3x3 convolution, a 1x1 convolution (each with a batch norm) and,
    when the shape allows, a batch norm of its input. All three are linear in the
    input, so they fold into one 3x3 kernel (the 1x1 kernel and the identity sit in
    its center tap) and one bias; the activation follows. Returns the block count.
    """
    import torch

    class FusedBlock(torch.nn.Module):
        def __init__(self, convolution, activation):
            super().__init__()
            self.fused = convolution
            self.activation = activation

        def forward(self, hidden_states):
            return self.activation(self.fused(hidden_states))

    count = 0
    with torch.no_grad():
        for stage in model.efficientloftr.backbone.stages:
            for index, block in enumerate(stage.blocks):
                spatial = block.conv1.conv
                pointwise = block.conv2.conv
                if (
                    spatial.kernel_size != (3, 3)
                    or spatial.padding != (1, 1)
                    or pointwise.kernel_size != (1, 1)
                    or pointwise.padding != (0, 0)
                    or spatial.stride != pointwise.stride
                    or spatial.groups != 1
                    or pointwise.groups != 1
                    or spatial.dilation != (1, 1)
                ):
                    raise ValueError("EfficientLoFTR RepVGG block has an unsupported layout")
                weight, bias = _fold_batch_norm(spatial.weight, block.conv1.norm)
                center, center_bias = _fold_batch_norm(pointwise.weight, block.conv2.norm)
                weight = weight.clone()
                weight[:, :, 1:2, 1:2] += center
                bias = bias + center_bias
                if block.identity is not None:
                    eye = torch.zeros_like(weight)
                    channels = torch.arange(weight.shape[0])
                    eye[channels, channels, 1, 1] = 1
                    identity, identity_bias = _fold_batch_norm(eye, block.identity)
                    weight = weight + identity
                    bias = bias + identity_bias
                fused = torch.nn.Conv2d(
                    spatial.in_channels, spatial.out_channels, 3, spatial.stride, 1, bias=True
                )
                fused.weight.copy_(weight)
                fused.bias.copy_(bias)
                stage.blocks[index] = FusedBlock(fused.eval(), block.activation)
                count += 1
    return count


def to_fp16(model):
    """Run the backbone, the attention layers and the fine fusion in fp16.

    The image input, the rotary position tables and the coarse and fine matching
    (similarity, dual softmax, thresholds and coordinate regression) stay fp32.
    """
    import torch
    from transformers.modeling_outputs import BackboneOutput

    class HalfFeatures(torch.nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module
            module.backbone.half()
            module.local_feature_transformer.half()

        def forward(self, pixel_values, **kwargs):
            maps = self.module(pixel_values.half(), **kwargs).feature_maps
            return BackboneOutput(feature_maps=tuple(value.float() for value in maps))

    class HalfRefinement(torch.nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module.half()

        def forward(self, coarse_features, residual_features):
            fine = self.module(
                coarse_features.half(), [value.half() for value in residual_features]
            )
            return tuple(value.float() for value in fine)

    model.efficientloftr = HalfFeatures(model.efficientloftr)
    model.refinement_layer = HalfRefinement(model.refinement_layer)
    return model


def prepare(model, precision):
    """The PyTorch module that is exported for ``precision``.

    fp32 exports the checkpoint graph as is. fp16 first fuses the RepVGG blocks
    (in fp32), then runs the feature networks in fp16 (``to_fp16``).
    """
    if precision not in PRECISIONS:
        raise ValueError(f"EfficientLoFTR precision must be fp16 or fp32, got {precision!r}")
    if precision == "fp16":
        fuse_repvgg_blocks(model)
        to_fp16(model)
    return model


def export_graph(model, precision="fp32"):
    import torch

    class Pair(torch.nn.Module):
        def __init__(self, matching_model):
            super().__init__()
            self.matching_model = matching_model

        def forward(self, pixel_values):
            output = self.matching_model(pixel_values)
            return output.keypoints, output.matches.to(torch.int32), output.matching_scores

    model = prepare(model, precision)
    # Static image geometry keeps the two dense matching grids fixed. Neither
    # the build input nor the reference fixture supplies matching indices.
    inputs = torch.zeros((1, 2, 1, HEIGHT, WIDTH), dtype=torch.float32)
    graph = io.BytesIO()
    with torch.inference_mode():
        torch.onnx.export(
            Pair(model).eval(),
            (inputs,),
            graph,
            input_names=["pixel_values"],
            output_names=["keypoints", "matches", "scores"],
            opset_version=18,
            dynamo=True,
            external_data=False,
        )
    return graph.getvalue()

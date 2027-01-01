# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Export SuperGlue's detector and matcher to ONNX."""

import io

HEIGHT, WIDTH, MAX_POINTS = 480, 640, 2048
PRECISIONS = ("fp16", "fp32")


def to_fp16(model):
    """Run the keypoint encoder, the attentional GNN and the final projection in fp16.

    The keypoint inputs, the descriptor similarity, the Sinkhorn optimal transport and
    the match selection stay fp32. The detector stays fp32 too: its 0.005 score cutoff
    and non-maximum suppression make the keypoint set sensitive to fp16 rounding.
    """
    import torch

    half_min = torch.finfo(torch.float16).min

    class HalfEncoder(torch.nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module.half()

        def forward(self, keypoints, scores, output_hidden_states=False):
            return self.module(keypoints.half(), scores.half())[0].float(), None

    class HalfAttention(torch.nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module.half()

        def forward(
            self, descriptors, mask=None, output_attentions=False, output_hidden_states=False
        ):
            # The extended mask holds the fp32 minimum; clamp it into the fp16 range.
            mask = mask.clamp(min=half_min).half()
            return self.module(descriptors.half(), mask=mask)[0].float(), None, None

    class HalfProjection(torch.nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module.half()

        def forward(self, descriptors):
            return self.module(descriptors.half()).float()

    model.keypoint_encoder = HalfEncoder(model.keypoint_encoder)
    model.gnn = HalfAttention(model.gnn)
    model.final_projection = HalfProjection(model.final_projection)
    return model


def _networks(model, precision="fp32"):
    import torch

    if precision not in PRECISIONS:
        raise ValueError(f"SuperGlue precision must be fp16 or fp32, got {precision!r}")

    class Detector(torch.nn.Module):
        def __init__(self, detector):
            super().__init__()
            self.detector = detector

        def forward(self, images):
            features = self.detector.encoder(images)[0]
            heatmap = self.detector.keypoint_decoder._get_pixel_scores(features)
            decoder = self.detector.descriptor_decoder
            dense = decoder.conv_descriptor_b(
                torch.nn.functional.relu(decoder.conv_descriptor_a(features))
            )
            return heatmap, torch.nn.functional.normalize(dense, p=2, dim=1)

    class Matcher(torch.nn.Module):
        def __init__(self, matching_model):
            super().__init__()
            self.model = matching_model

        def forward(self, points, descriptors, scores, mask):
            matches, confidence, _, _ = self.model._match_image_pair(
                points,
                descriptors,
                scores,
                HEIGHT,
                WIDTH,
                mask=mask.to(torch.bool),
            )
            return matches.to(torch.int32), confidence

    def export(module, inputs, names, outputs, shapes=None):
        graph = io.BytesIO()
        with torch.inference_mode():
            torch.onnx.export(
                module.eval(),
                inputs,
                graph,
                input_names=names,
                output_names=outputs,
                opset_version=18,
                dynamo=True,
                external_data=False,
                dynamic_shapes=shapes,
            )
        return graph.getvalue()

    detector = export(
        Detector(model.keypoint_detector),
        (torch.zeros((2, 1, HEIGHT, WIDTH)),),
        ["images"],
        ["heatmap", "grid"],
    )
    if precision == "fp16":
        to_fp16(model)
    names = ["points", "descriptors", "scores", "mask"]
    count = torch.export.Dim("points", min=1, max=MAX_POINTS)
    sizes = (1, 2, 40)
    return (
        detector,
        export(
            Matcher(model),
            (
                torch.zeros((*sizes, 2)),
                torch.zeros((*sizes, 256)),
                torch.zeros(sizes),
                torch.ones(sizes, dtype=torch.int32),
            ),
            names,
            ["matches", "confidence"],
            tuple({2: count} for _ in names),
        ),
    )

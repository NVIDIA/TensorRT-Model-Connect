# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Export the fixed EfficientLoFTR image-pair graph to ONNX."""

import io

HEIGHT, WIDTH = 480, 640


def export_graph(model):
    import torch

    class Pair(torch.nn.Module):
        def __init__(self, matching_model):
            super().__init__()
            self.matching_model = matching_model

        def forward(self, pixel_values):
            output = self.matching_model(pixel_values)
            return output.keypoints, output.matches.to(torch.int32), output.matching_scores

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

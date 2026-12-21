# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from families.pp_ocrv5_server_det.weights import expected_shapes, validate_weight_shapes


def test_server_backbone_and_progressive_head_shapes():
    shapes = expected_shapes()
    assert shapes["model.backbone.embedder.stem1.convolution.weight"] == (32, 3, 3, 3)
    assert shapes["model.backbone.encoder.stages.2.blocks.2.layers.5.conv2.convolution.weight"] == (
        192,
        1,
        5,
        5,
    )
    assert shapes["head.local_refinement_module.convolution_backbone.convolution.weight"] == (
        64,
        65,
        3,
        3,
    )
    assert shapes["head.binarize_head.conv_final.weight"] == (64, 1, 2, 2)


def test_rejects_wrong_progressive_head_shape():
    shapes = expected_shapes()
    shapes["head.binarize_head.conv_final.weight"] = (1, 64, 2, 2)
    with pytest.raises(ValueError, match="head.binarize_head.conv_final.weight"):
        validate_weight_shapes(shapes)

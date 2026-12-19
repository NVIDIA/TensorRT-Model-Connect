# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math

from families.lightglue.weights import checkpoint_shapes


def test_checkpoint_schema_matches_the_pinned_metadata():
    shapes = checkpoint_shapes()
    assert shapes["keypoint_detector.encoder.conv_blocks.0.conv_a.weight"] == (64, 1, 3, 3)
    assert shapes["keypoint_detector.keypoint_decoder.conv_score_b.weight"] == (65, 256, 1, 1)
    assert shapes["positional_encoder.projector.weight"] == (32, 2)
    assert shapes["transformer_layers.8.cross_attention.o_proj.weight"] == (256, 256)
    assert "token_confidence.8.token.weight" not in shapes
    assert sum(math.prod(shape) for shape in shapes.values()) == 13_744_594

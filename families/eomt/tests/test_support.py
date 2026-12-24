# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dependency-free checkpoint identity and default task tests for EoMT."""

import pytest

from families.eomt.support import describe
from tensorrt_model_connect.model_support import ModelMetadata, Variant


@pytest.mark.parametrize(
    "model_type,architecture",
    [
        ("eomt", "EomtForUniversalSegmentation"),
        ("eomt_dinov3", "EomtDinov3ForUniversalSegmentation"),
    ],
)
def test_checkpoint_identity_selects_semantic_segmentation(model_type, architecture):
    support = describe(
        ModelMetadata(
            config={
                "model_type": model_type,
                "architectures": [architecture],
            },
            model_index={},
        )
    )
    assert support is not None
    assert support.tasks == ("image_to_semantic_segmentation",)
    assert support.default_task == "image_to_semantic_segmentation"
    assert support.default_precision == "fp16"
    assert support.variants == (Variant(precision="fp16"), Variant(precision="fp32"))


def test_related_segmentation_checkpoints_are_not_claimed():
    for config in (
        {"model_type": "videomt", "architectures": ["VideomtForUniversalSegmentation"]},
        {"model_type": "mask2former", "architectures": ["Mask2FormerForUniversalSegmentation"]},
        {"model_type": "oneformer", "architectures": ["OneFormerForUniversalSegmentation"]},
        {"model_type": "segformer", "architectures": ["SegformerForSemanticSegmentation"]},
    ):
        assert describe(ModelMetadata(config=config, model_index={})) is None

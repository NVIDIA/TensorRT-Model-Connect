# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dependency-free checkpoint identity and default task tests for EoMT."""

from families.eomt.support import describe
from tensorrt_model_connect.model_support import ModelMetadata, Variant


def test_checkpoint_identity_selects_semantic_segmentation():
    support = describe(
        ModelMetadata(
            config={
                "model_type": "eomt",
                "architectures": ["EomtForUniversalSegmentation"],
            },
            model_index={},
        )
    )
    assert support is not None
    assert support.tasks == ("image_to_semantic_segmentation",)
    assert support.default_task == "image_to_semantic_segmentation"
    assert support.default_precision == "fp32"
    assert support.variants == (Variant(precision="fp32"),)


def test_related_segmentation_checkpoints_are_not_claimed():
    for config in (
        {"model_type": "eomt_dinov3", "architectures": ["EomtDinov3ForUniversalSegmentation"]},
        {"model_type": "videomt", "architectures": ["VideomtForUniversalSegmentation"]},
        {"model_type": "mask2former", "architectures": ["Mask2FormerForUniversalSegmentation"]},
        {"model_type": "oneformer", "architectures": ["OneFormerForUniversalSegmentation"]},
        {"model_type": "segformer", "architectures": ["SegformerForSemanticSegmentation"]},
    ):
        assert describe(ModelMetadata(config=config, model_index={})) is None

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from families.mm_grounding_dino import config
from families.mm_grounding_dino.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


@pytest.mark.parametrize("metadata", [
    {"model_type": "mm-grounding-dino"},
    {"architectures": ["MMGroundingDinoForObjectDetection"]},
])
def test_mm_detector_owns_image_text_to_boxes(metadata):
    support = describe(ModelMetadata(config=metadata, model_index={}))
    assert support.tasks == ("image_text_to_boxes",)
    assert support.default_task == "image_text_to_boxes"


def test_original_grounding_dino_retains_its_owner():
    metadata = ModelMetadata(
        config={
            "model_type": "grounding-dino",
            "architectures": ["GroundingDinoForObjectDetection"],
        },
        model_index={},
    )
    assert describe(metadata) is None


def test_large_pyramid_includes_the_stride_four_feature(tmp_path):
    raw = {
        "model_type": "mm-grounding-dino",
        "d_model": 256,
        "num_feature_levels": 5,
        "positional_embedding_temperature": 20,
        "decoder_bbox_embed_share": False,
        "backbone_config": {
            "model_type": "swin",
            "depths": [2, 2, 18, 2],
            "num_heads": [6, 12, 24, 48],
            "out_indices": [1, 2, 3, 4],
            "patch_size": 4,
            "window_size": 12,
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(raw), encoding="utf-8")
    resolved = config.resolve(tmp_path, image_size=800)
    assert resolved["shapes"] == [(200, 200), (100, 100), (50, 50), (25, 25), (13, 13)]
    assert resolved["swin"]["window_size"] == 12
    assert resolved["position_temperature"] == 20
    assert resolved["decoder_bbox_embed_share"] is False

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.superglue.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


def test_supported_checkpoint():
    metadata = ModelMetadata(
        config={
            "model_type": "superglue",
            "architectures": ["SuperGlueForKeypointMatching"],
        },
        model_index={},
    )
    result = describe(metadata)
    assert result.tasks == ("images_to_keypoint_matches",)
    assert result.default_task == "images_to_keypoint_matches"
    assert result.default_precision == "fp32"


def test_other_checkpoint_is_not_claimed():
    for config in (
        {"model_type": "lightglue", "architectures": ["SuperGlueForKeypointMatching"]},
        {"model_type": "superglue", "architectures": ["LightGlueForKeypointMatching"]},
    ):
        assert describe(ModelMetadata(config=config, model_index={})) is None

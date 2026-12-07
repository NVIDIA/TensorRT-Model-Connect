# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.lightglue.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


def test_supported_checkpoint():
    metadata = ModelMetadata(
        config={
            "model_type": "lightglue",
            "architectures": ["LightGlueForKeypointMatching"],
            "keypoint_detector_config": {"model_type": "superpoint"},
        },
        model_index={},
    )
    result = describe(metadata)
    assert result.tasks == ("images_to_keypoint_matches",)
    assert result.default_task == "images_to_keypoint_matches"
    assert result.default_precision == "fp32"


def test_another_detector_is_not_claimed():
    metadata = ModelMetadata(
        config={
            "model_type": "lightglue",
            "architectures": ["LightGlueForKeypointMatching"],
            "keypoint_detector_config": {"model_type": "disk"},
        },
        model_index={},
    )
    assert describe(metadata) is None

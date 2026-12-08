# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family
from families.sapiens2.support import describe


def test_pose_owner():
    family, support = resolve_family(
        ModelMetadata(
            config={"model_type": "sapiens2", "architectures": ["Sapiens2ForPoseEstimation"]},
            model_index={},
        )
    )
    assert family == "sapiens2" and support.default_task == "keypoint_detection"
    assert (
        describe(
            ModelMetadata(
                config={
                    "model_type": "sapiens2",
                    "architectures": ["Sapiens2ForSemanticSegmentation"],
                },
                model_index={},
            )
        )
        is None
    )

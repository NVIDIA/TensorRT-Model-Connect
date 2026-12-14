# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


from families.efficientloftr.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


def test_supported_checkpoint():
    metadata = ModelMetadata(
        config={"model_type": "efficientloftr", "architectures": ["EfficientLoFTRForKeypointMatching"]},
        model_index={},
    )
    support = describe(metadata)
    assert support.tasks == ("images_to_keypoint_matches",)
    assert support.default_task == "images_to_keypoint_matches"
    assert support.default_precision == "fp32"


def test_other_architecture_is_not_claimed():
    metadata = ModelMetadata(
        config={"model_type": "efficientloftr", "architectures": ["OtherModel"]},
        model_index={},
    )
    assert describe(metadata) is None

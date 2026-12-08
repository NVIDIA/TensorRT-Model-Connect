# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


from families.bit.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


def test_support_admits_only_the_classification_head():
    assert describe(ModelMetadata({"model_type": "bit", "architectures": ["BitModel"]}, {})) is None
    assert (
        describe(
            ModelMetadata(
                {
                    "model_type": "resnet",
                    "architectures": ["BitForImageClassification"],
                },
                {},
            )
        )
        is None
    )
    match = describe(
        ModelMetadata({"model_type": "bit", "architectures": ["BitForImageClassification"]}, {})
    )
    assert match.tasks == ("image_to_class_scores",)
    assert match.default_task == "image_to_class_scores"

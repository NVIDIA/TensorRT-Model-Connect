# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from families.mobilevitv2.support import describe
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


@pytest.mark.parametrize(
    "architecture", ["MobileViTv2ForImageClassification", "MobileViTV2ForImageClassification"]
)
def test_classifier_resolves_to_its_own_task(architecture):
    metadata = ModelMetadata({"model_type": "mobilevitv2", "architectures": [architecture]}, {})
    family, support = resolve_family(metadata)
    assert family == "mobilevitv2"
    assert support.default_task == "image_to_class_scores"
    assert support.default_precision == "fp32"


def test_mobilevit_and_segmentation_are_not_claimed():
    assert (
        describe(
            ModelMetadata(
                {"model_type": "mobilevit", "architectures": ["MobileViTForImageClassification"]},
                {},
            )
        )
        is None
    )
    assert (
        describe(
            ModelMetadata(
                {
                    "model_type": "mobilevitv2",
                    "architectures": ["MobileViTV2ForSemanticSegmentation"],
                },
                {},
            )
        )
        is None
    )

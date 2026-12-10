# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from families.mobilenet_v1.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


def test_transformers_classifier_owns_class_scores():
    support = describe(
        ModelMetadata(
            {"model_type": "mobilenet_v1", "architectures": ["MobileNetV1ForImageClassification"]},
            {},
        )
    )
    assert support is not None
    assert support.tasks == ("image_to_class_scores",)
    assert support.default_task == "image_to_class_scores"
    assert support.default_precision == "fp32"
    assert [(variant.precision, variant.quantization) for variant in support.variants] == [
        ("fp32", None),
    ]


@pytest.mark.parametrize(
    ("model_type", "architecture"),
    [
        ("mobilenet_v1", "MobileNetV1Model"),
        ("mobilenet_v2", "MobileNetV2ForImageClassification"),
        ("mobilenet_v2", "MobileNetV1ForImageClassification"),
        ("convnextv2", "ConvNextV2ForImageClassification"),
    ],
)
def test_other_tasks_and_backbones_are_not_claimed(model_type, architecture):
    assert (
        describe(
            ModelMetadata(
                {"model_type": model_type, "architectures": [architecture]},
                {},
            )
        )
        is None
    )

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
from tensorrt_model_connect.model_support import ModelMetadata

from families.focalnet.support import describe


def test_transformers_classifier_owns_class_scores():
    support = describe(
        ModelMetadata(
            {
                "model_type": "focalnet",
                "architectures": ["FocalNetForImageClassification"],
            },
            {},
        )
    )
    assert support is not None
    assert support.tasks == ("image_to_class_scores",)
    assert support.default_task == "image_to_class_scores"
    assert support.default_precision == "fp16"
    assert [(variant.precision, variant.quantization) for variant in support.variants] == [
        ("fp16", None),
        ("fp32", None),
        ("fp16", "fp8"),
    ]


@pytest.mark.parametrize(
    ("model_type", "architecture"),
    [
        ("convnext", "ConvNextForImageClassification"),
        ("focalnet", "FocalNetModel"),
        ("focalnet", "FocalNetBackbone"),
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

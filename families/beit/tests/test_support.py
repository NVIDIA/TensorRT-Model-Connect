# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.beit.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


def test_classification_ownership():
    result = describe(
        ModelMetadata({"model_type": "beit", "architectures": ["BeitForImageClassification"]}, {})
    )
    assert result is not None
    assert result.tasks == ("image_to_class_scores",)
    assert result.default_task == "image_to_class_scores"
    assert result.default_precision == "fp16"
    assert [(variant.precision, variant.quantization) for variant in result.variants] == [
        ("fp16", None),
        ("fp32", None),
        ("fp16", "fp8"),
    ]
    assert (
        describe(ModelMetadata({"model_type": "beit", "architectures": ["BeitModel"]}, {})) is None
    )
    assert (
        describe(
            ModelMetadata(
                {"model_type": "vit", "architectures": ["BeitForImageClassification"]}, {}
            )
        )
        is None
    )

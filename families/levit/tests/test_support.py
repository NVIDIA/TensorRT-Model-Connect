# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.levit.support import describe
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def test_teacher_classifier_has_its_own_task():
    metadata = ModelMetadata(
        {"model_type": "levit", "architectures": ["LevitForImageClassificationWithTeacher"]}, {}
    )
    family, support = resolve_family(metadata)
    assert family == "levit"
    assert support.default_task == "image_to_class_scores"
    assert support.default_precision == "fp32"


def test_other_heads_are_not_claimed():
    for architecture in ("LevitModel", "LevitForImageClassification"):
        assert (
            describe(ModelMetadata({"model_type": "levit", "architectures": [architecture]}, {}))
            is None
        )

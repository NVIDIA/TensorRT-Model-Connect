# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.cvt.support import describe
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def test_classifier_resolves_to_its_own_task():
    metadata = ModelMetadata(
        {"model_type": "cvt", "architectures": ["CvtForImageClassification"]}, {}
    )
    family, support = resolve_family(metadata)
    assert family == "cvt"
    assert support.default_task == "image_to_class_scores"
    assert support.tasks == ("image_to_class_scores",)


def test_backbone_is_not_claimed_as_a_classifier():
    assert describe(ModelMetadata({"model_type": "cvt", "architectures": ["CvtModel"]}, {})) is None

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.dinat.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


def test_exact_owner_and_meaningful_default():
    support=describe(ModelMetadata(config={"architectures":["DinatForImageClassification"]},model_index={}))
    assert support.tasks == ("image_to_class_scores",)
    assert support.default_task == "image_to_class_scores"


def test_other_models_are_not_claimed():
    for name in ["DinatModel","NatForImageClassification","ViTForImageClassification"]:
        assert describe(ModelMetadata(config={"architectures":[name]},model_index={})) is None

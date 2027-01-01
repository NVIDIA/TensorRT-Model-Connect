# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dependency-free ownership of the Pixio feature model."""

from families.pixio.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


def test_pixio_model_exposes_its_joint_feature_task():
    support = describe(ModelMetadata(config={"model_type": "pixio", "architectures": ["PixioModel"]},
                                     model_index={}))
    assert support.tasks == ("image_to_token_and_pooled_features",)
    assert support.default_task == "image_to_token_and_pooled_features"
    assert support.default_precision == "fp16"


def test_other_vision_owners_are_not_claimed():
    for architecture in ("Dinov2Model", "ViTModel", "PixioBackbone"):
        assert describe(ModelMetadata(config={"architectures": [architecture]}, model_index={})) is None

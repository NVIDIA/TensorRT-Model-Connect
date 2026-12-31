# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


from families.superpoint.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


def test_supported_checkpoint():
    metadata = ModelMetadata(
        config={"model_type": "superpoint", "architectures": ["SuperPointModel"]},
        model_index={},
    )
    support = describe(metadata)
    assert support.tasks == ("image_to_spatial_features",)
    assert support.default_task == "image_to_spatial_features"
    assert support.default_precision == "fp16"
    assert [variant.precision for variant in support.variants] == ["fp16", "fp32"]


def test_other_architecture_is_not_claimed():
    metadata = ModelMetadata(
        config={"model_type": "superpoint", "architectures": ["OtherModel"]},
        model_index={},
    )
    assert describe(metadata) is None

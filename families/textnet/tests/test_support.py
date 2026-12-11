# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.textnet.support import describe
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def test_backbone_resolves_to_spatial_features():
    family, support = resolve_family(
        ModelMetadata({"model_type": "textnet", "architectures": ["TextNetBackbone"]}, {})
    )
    assert family == "textnet"
    assert support.default_task == "image_to_spatial_features"
    assert support.default_precision == "fp32"
    assert (
        describe(
            ModelMetadata(
                {"model_type": "textnet", "architectures": ["TextNetForImageClassification"]}, {}
            )
        )
        is None
    )

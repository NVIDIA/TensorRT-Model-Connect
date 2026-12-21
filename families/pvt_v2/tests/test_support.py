# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def test_pvt_v2_classification_owner():
    metadata = ModelMetadata(
        config={"model_type": "pvt_v2", "architectures": ["PvtV2ForImageClassification"]},
        model_index={},
    )
    family, support = resolve_family(metadata)
    assert family == "pvt_v2"
    assert support.default_task == "image_to_class_scores"


def test_pvt_v2_does_not_claim_the_backbone():
    from families.pvt_v2.support import describe

    metadata = ModelMetadata(
        config={"model_type": "pvt_v2", "architectures": ["PvtV2Backbone"]},
        model_index={},
    )
    assert describe(metadata) is None

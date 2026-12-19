# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def test_resolves_standalone_hgnet_backbone():
    metadata = ModelMetadata(
        config={"model_type": "hgnet_v2", "architectures": ["HGNetV2Backbone"]},
        model_index={},
    )
    family, support = resolve_family(metadata)
    assert family == "hgnet_v2"
    assert support.tasks == ("image_to_spatial_features",)
    assert support.default_task == "image_to_spatial_features"
    assert support.default_precision == "fp32"


def test_does_not_claim_classification():
    metadata = ModelMetadata(
        config={"model_type": "hgnet_v2", "architectures": ["HGNetV2ForImageClassification"]},
        model_index={},
    )
    with pytest.raises(ValueError, match="no family supports model"):
        resolve_family(metadata)


def test_processor_size_rejects_float_dimension():
    from families.hgnet_v2.model import _validate_fields

    with pytest.raises(ValueError, match="unsupported size"):
        _validate_fields(
            {"size": {"height": 640.0, "width": 640}},
            {"size": {"height": 640, "width": 640}},
        )

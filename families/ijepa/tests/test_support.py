# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dependency-free semantic Task discovery for I-JEPA."""

import pytest

from families.ijepa.support import describe
from tensorrt_model_connect.model_support import ModelMetadata


def test_ijepa_model_owns_image_feature_tasks():
    support = describe(
        ModelMetadata(
            config={"model_type": "ijepa", "architectures": ["IJepaModel"]},
            model_index={},
        )
    )
    assert support is not None
    assert support.tasks == (
        "image_to_token_and_pooled_features",
        "image_to_token_features",
        "image_to_pooled_features",
    )
    assert support.default_task == "image_to_token_and_pooled_features"
    assert support.default_precision == "fp16"
    assert [(variant.precision, variant.quantization) for variant in support.variants] == [
        ("fp16", None),
        ("fp32", None),
        ("fp16", "fp8"),
    ]


def test_model_type_or_architecture_alone_resolves():
    for config in (
        {"model_type": "ijepa"},
        {"architectures": ["IJepaModel"]},
    ):
        support = describe(ModelMetadata(config=config, model_index={}))
        assert support is not None
        assert support.default_task == "image_to_token_and_pooled_features"


@pytest.mark.parametrize(
    ("model_type", "architectures"),
    [
        ("ijepa", ["IJepaForImageClassification"]),
        ("vjepa2", ["VJEPA2Model"]),
        ("vit", ["ViTModel"]),
        ("dinov2", ["Dinov2Model"]),
        ("siglip", ["SiglipModel"]),
    ],
)
def test_other_heads_and_backbones_are_not_claimed(model_type, architectures):
    assert (
        describe(
            ModelMetadata(
                config={"model_type": model_type, "architectures": architectures},
                model_index={},
            )
        )
        is None
    )

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dependency-free identity and default-task tests for PoolFormer."""

from __future__ import annotations

import pytest

from families.poolformer import support as poolformer_support
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def test_poolformer_support_resolves_classifier_checkpoint() -> None:
    metadata = ModelMetadata(
        config={
            "model_type": "poolformer",
            "architectures": ["PoolFormerForImageClassification"],
        },
        model_index={},
    )
    family, support = resolve_family(metadata)
    assert family == "poolformer"
    assert support.tasks == ("image_to_class_scores",)
    assert support.default_task == "image_to_class_scores"
    assert support.default_precision == "fp16"
    assert [(variant.precision, variant.quantization) for variant in support.variants] == [
        ("fp16", None),
        ("fp32", None),
        ("fp16", "fp8"),
    ]


@pytest.mark.parametrize(
    "config",
    [
        {"model_type": "poolformer", "architectures": ["PoolFormerModel"]},
        {
            "model_type": "poolformer",
            "architectures": ["PoolFormerForImageClassification", "Other"],
        },
        {"model_type": "poolformer", "architectures": "PoolFormerForImageClassification"},
        {
            "model_type": "poolformer",
            "architectures": ["PoolFormerForImageClassification"],
            "architecture": "Other",
        },
        {"model_type": "vit", "architectures": ["PoolFormerForImageClassification"]},
        {"model_type": "convnext", "architectures": ["ConvNextForImageClassification"]},
        {},
    ],
)
def test_poolformer_support_rejects_other_models(config: dict) -> None:
    assert poolformer_support.describe(ModelMetadata(config=config, model_index={})) is None

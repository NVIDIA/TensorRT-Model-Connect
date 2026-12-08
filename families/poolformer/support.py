# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exact checkpoint identity and task support for PoolFormer image classification."""

from tensorrt_model_connect.model_support import ModelMetadata, Variant, family_support

_describe_classifier = family_support(
    architectures=("PoolFormerForImageClassification",),
    tasks=("image_to_class_scores",),
    default_task="image_to_class_scores",
    default_precision="fp32",
    variants=(Variant(precision="fp32"),),
)


def describe(metadata: ModelMetadata):
    if (
        metadata.model_type == "poolformer"
        and metadata.config.get("architectures") == ["PoolFormerForImageClassification"]
        and metadata.architectures == ("PoolFormerForImageClassification",)
    ):
        return _describe_classifier(metadata)
    return None

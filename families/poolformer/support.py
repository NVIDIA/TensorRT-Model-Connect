# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exact checkpoint identity and task support for PoolFormer image classification."""

from tensorrt_model_connect.model_support import ModelMetadata, Variant, family_support

_describe_classifier = family_support(
    architectures=("PoolFormerForImageClassification",),
    tasks=("image_to_class_scores",),
    default_task="image_to_class_scores",
    default_precision="fp16",
    variants=(
        Variant(precision="fp16"),
        Variant(precision="fp32"),
        Variant(precision="fp16", quantization="fp8"),
    ),
)


def matches_checkpoint(config: dict) -> bool:
    name = "PoolFormerForImageClassification"
    singular = config.get("architecture")
    return (
        config.get("model_type") == "poolformer"
        and config.get("architectures") == [name]
        and (not isinstance(singular, str) or singular == name)
    )


def describe(metadata: ModelMetadata):
    if matches_checkpoint(metadata.config):
        return _describe_classifier(metadata)
    return None

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exact ownership of ShieldGemma 2 image safety classification checkpoints."""

from tensorrt_model_connect.model_support import ModelMetadata, Variant, family_support

SUPPORTED_TASKS = ("image_to_class_scores",)

_classification = family_support(
    model_types=("shieldgemma2",),
    architectures=("ShieldGemma2ForImageClassification",),
    tasks=SUPPORTED_TASKS,
    default_task="image_to_class_scores",
    default_precision="bf16",
    variants=(
        Variant(precision="bf16"),
        Variant(precision="fp32", status="experimental"),
    ),
)


def describe(metadata: ModelMetadata):
    if (
        metadata.model_type == "shieldgemma2"
        and "ShieldGemma2ForImageClassification" in metadata.architectures
    ):
        return _classification(metadata)
    return None

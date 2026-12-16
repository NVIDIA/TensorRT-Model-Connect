# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Support for DeiT checkpoints with both classification heads."""

from tensorrt_model_connect.model_support import ModelMetadata, Variant, family_support

_describe_teacher = family_support(
    architectures=("DeiTForImageClassificationWithTeacher",),
    tasks=("image_to_class_scores",),
    default_task="image_to_class_scores",
    variants=(Variant(precision="fp32"),),
)


def describe(metadata: ModelMetadata):
    if metadata.model_type == "deit":
        return _describe_teacher(metadata)
    return None

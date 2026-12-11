# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Family-owned model and task support for Lance."""

from tensorrt_model_connect.model_support import FamilySupport, ModelMetadata, family_support


_STATIC = family_support(
    model_types=("lance",),
    tasks=("images_text_to_text", "text_continuation", "vision_language_generation"),
    default_task="images_text_to_text",
)
_SUPPORT = FamilySupport(
    tasks=("images_text_to_text", "text_continuation", "vision_language_generation"),
    default_task="images_text_to_text",
)


def describe(metadata: ModelMetadata) -> FamilySupport | None:
    if support := _STATIC(metadata):
        return support
    config = metadata.config
    if config.get("model_name") == "Lance" and config.get("organization") == (
        "bytedance-research"
    ):
        return _SUPPORT
    return None

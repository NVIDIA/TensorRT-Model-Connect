# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint ownership for Mirage vision-language models."""

from tensorrt_model_connect.model_support import FamilySupport, ModelMetadata, Variant

_SUPPORT = FamilySupport(
    tasks=("images_text_to_text",),
    default_task="images_text_to_text",
    default_precision="fp32",
    variants=(Variant(precision="fp32"),),
)


def describe(metadata: ModelMetadata) -> FamilySupport | None:
    if "model_type" in metadata.config:
        return _SUPPORT if metadata.model_type == "mirage" else None
    if "mirage.cact" in metadata.files:
        return _SUPPORT
    return None

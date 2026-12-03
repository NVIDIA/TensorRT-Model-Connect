# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Family-owned model and task support for the ERNIE base encoder."""

from tensorrt_model_connect.model_support import (
    FamilySupport,
    ModelMetadata,
    Variant,
    family_support,
)

TASKS = ("text_to_embedding", "text_to_pooled_features", "text_to_token_features")

_ERNIE = family_support(
    architectures=("ErnieModel",),
    tasks=TASKS,
    default_task="text_to_embedding",
    default_precision="fp32",
    variants=(Variant(precision="fp32"),),
)


def describe(metadata: ModelMetadata) -> FamilySupport | None:
    """Match only ERNIE base encoder checkpoints."""
    if metadata.model_type.lower() != "ernie":
        return None
    return _ERNIE(metadata)

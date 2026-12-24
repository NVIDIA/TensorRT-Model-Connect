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
    default_precision="fp16",
    variants=(
        Variant(precision="fp16"),
        Variant(precision="fp32"),
        Variant(precision="fp16", quantization="fp8"),
    ),
)


def is_ernie_model_config(config: dict[str, object]) -> bool:
    """Return True when config declares the canonical ERNIE base encoder identity."""
    if config.get("model_type") != "ernie":
        return False
    architectures = config.get("architectures")
    return (
        isinstance(architectures, list)
        and all(isinstance(item, str) for item in architectures)
        and "ErnieModel" in architectures
    )


def describe(metadata: ModelMetadata) -> FamilySupport | None:
    """Match only ERNIE base encoder checkpoints."""
    if not is_ernie_model_config(metadata.config):
        return None
    return _ERNIE(metadata)

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Identify ModernVBERT checkpoints with the V-SPLADE retrieval head."""

from tensorrt_model_connect.model_support import FamilySupport, ModelMetadata, Variant

_TASKS = ("image_to_embedding", "image_text_to_embedding", "text_to_embedding")
_SUPPORT = FamilySupport(
    tasks=_TASKS,
    default_task=_TASKS[0],
    default_precision="bf16",
    variants=(Variant(precision="bf16"),),
)


def describe(metadata: ModelMetadata) -> FamilySupport | None:
    auto_map = metadata.config.get("auto_map")
    if (
        metadata.model_type == "modernvbert"
        and isinstance(auto_map, dict)
        and auto_map.get("AutoModelForMaskedLM") == "modeling_vsplade.VSPLADEForMaskedLM"
    ):
        return _SUPPORT
    return None

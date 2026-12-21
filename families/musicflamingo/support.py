# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exact checkpoint ownership and native task."""

from tensorrt_model_connect.model_support import FamilySupport, ModelMetadata

ARCHITECTURE = "MusicFlamingoForConditionalGeneration"
MODEL_TYPE = "musicflamingo"

_SUPPORT = FamilySupport(
    tasks=("audio_text_to_text",),
    default_task="audio_text_to_text",
    default_precision="bf16",
)



def describe(metadata: ModelMetadata) -> FamilySupport | None:
    if metadata.model_type == MODEL_TYPE and metadata.config.get("architectures") == [ARCHITECTURE]:
        return _SUPPORT
    return None

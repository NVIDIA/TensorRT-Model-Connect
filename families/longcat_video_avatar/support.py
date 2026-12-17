# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Family-owned checkpoint identity and task support for LongCat-Video-Avatar 1.6."""

from tensorrt_model_connect.model_support import FamilySupport, ModelMetadata, Variant

_REQUIRED_AVATAR_FILES = frozenset(
    {
        "base_model/config.json",
        "loraA/lora.safetensors",
        "loraB/lora.safetensors",
        "whisper-large-v3/config.json",
    }
)

_SUPPORT = FamilySupport(
    tasks=("audio_image_text_to_video",),
    default_task="audio_image_text_to_video",
    default_precision="bf16",
    variants=(Variant(precision="bf16"),),
)


def describe(metadata: ModelMetadata) -> FamilySupport | None:
    """Identify a LongCat-Video-Avatar 1.6 checkpoint."""
    model_name = metadata.config.get("model_name") or metadata.model_index.get("model_name")
    if model_name is not None and model_name != "":
        return _SUPPORT if model_name == "LongCat-Video-Avatar-1.6" else None
    if _REQUIRED_AVATAR_FILES.issubset(metadata.files):
        return _SUPPORT
    return None

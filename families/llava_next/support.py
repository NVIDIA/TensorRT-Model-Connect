# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint ownership for Mistral-backed LLaVA-NeXT."""

from tensorrt_model_connect.model_support import FamilySupport


def describe(metadata):
    text = metadata.config.get("text_config")
    vision = metadata.config.get("vision_config")
    if (
        metadata.model_type == "llava_next"
        and metadata.architectures == ("LlavaNextForConditionalGeneration",)
        and isinstance(text, dict)
        and text.get("model_type") == "mistral"
        and isinstance(vision, dict)
        and vision.get("model_type") == "clip_vision_model"
    ):
        return FamilySupport(
            tasks=("images_text_to_text",),
            default_task="images_text_to_text",
            default_precision="fp16",
        )
    return None

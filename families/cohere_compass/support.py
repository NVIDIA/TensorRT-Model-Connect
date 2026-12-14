# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Declare the Cohere Compass image-to-text checkpoint architecture."""

from tensorrt_model_connect.model_support import FamilySupport


def describe(metadata):
    if metadata.model_type != "cohere_compass" or metadata.architectures != (
        "CohereCompassForConditionalGeneration",
    ):
        return None
    return FamilySupport(
        tasks=("images_text_to_text",), default_task="images_text_to_text", default_precision="bf16"
    )

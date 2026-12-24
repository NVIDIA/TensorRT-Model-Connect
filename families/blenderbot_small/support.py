# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Support declaration for BlenderBot Small conditional text generation checkpoints."""

from tensorrt_model_connect.model_support import FamilySupport, ModelMetadata, Variant


_SUPPORT = FamilySupport(
    tasks=("conditional_text_generation",),
    default_task="conditional_text_generation",
    default_precision="fp16",
    variants=(Variant("fp16"), Variant("fp32")),
)


def describe(metadata: ModelMetadata) -> FamilySupport | None:
    if metadata.model_type == "blenderbot-small" and metadata.architectures == (
        "BlenderbotSmallForConditionalGeneration",
    ):
        return _SUPPORT
    return None

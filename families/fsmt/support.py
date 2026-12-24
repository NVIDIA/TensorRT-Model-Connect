# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Support for English-to-German FSMT conditional generation."""

from tensorrt_model_connect.model_support import FamilySupport, ModelMetadata, Variant


_SUPPORT = FamilySupport(
    tasks=("conditional_text_generation",),
    default_task="conditional_text_generation",
    default_precision="fp16",
    variants=(Variant("fp16"), Variant("fp32"), Variant("fp16", quantization="fp8")),
)


def describe(metadata: ModelMetadata) -> FamilySupport | None:
    if (
        metadata.model_type == "fsmt"
        and metadata.architectures == ("FSMTForConditionalGeneration",)
        and metadata.config.get("langs", ["en", "de"]) == ["en", "de"]
    ):
        return _SUPPORT
    return None

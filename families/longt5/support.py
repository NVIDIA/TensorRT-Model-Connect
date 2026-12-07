# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import FamilySupport, ModelMetadata, Variant


_SUPPORT = FamilySupport(
    tasks=("conditional_text_generation",),
    default_task="conditional_text_generation",
    default_precision="bf16",
    variants=(Variant("bf16"), Variant("fp32"), Variant("bf16", "fp8")),
)


def describe(metadata: ModelMetadata) -> FamilySupport | None:
    if (
        metadata.model_type == "longt5"
        and metadata.architectures == ("LongT5ForConditionalGeneration",)
        and metadata.config.get("encoder_attention_type") == "transient-global"
    ):
        return _SUPPORT
    return None

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Support declaration for the ProphetNet conditional generation head."""

from tensorrt_model_connect.model_support import FamilySupport, ModelMetadata, Variant


def describe(metadata: ModelMetadata) -> FamilySupport | None:
    if metadata.model_type != "prophetnet" or metadata.architectures != (
        "ProphetNetForConditionalGeneration",
    ):
        return None
    return FamilySupport(
        tasks=("conditional_text_generation",),
        default_task="conditional_text_generation",
        default_precision="fp16",
        variants=(Variant("fp16"), Variant("fp32")),
    )

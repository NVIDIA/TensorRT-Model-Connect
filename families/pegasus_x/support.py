# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public Task for the PEGASUS-X conditional-generation head."""

from tensorrt_model_connect.model_support import FamilySupport, ModelMetadata, Variant


def describe(metadata: ModelMetadata) -> FamilySupport | None:
    if metadata.model_type == "pegasus_x" and metadata.architectures == (
        "PegasusXForConditionalGeneration",
    ):
        return FamilySupport(
            tasks=("conditional_text_generation",),
            default_task="conditional_text_generation",
            default_precision="fp16",
            variants=(Variant("fp16"), Variant("fp32")),
        )
    return None

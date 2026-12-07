# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Support for the pretrained BigBird masked-token head."""

from tensorrt_model_connect.model_support import FamilySupport, ModelMetadata, Variant


def describe(metadata: ModelMetadata) -> FamilySupport | None:
    if metadata.model_type != "big_bird" or metadata.architectures != ("BigBirdForPreTraining",):
        return None
    return FamilySupport(
        tasks=("text_prediction_positions_to_token_scores",),
        default_task="text_prediction_positions_to_token_scores",
        default_precision="fp16",
        variants=(Variant("fp16"), Variant("fp32"), Variant("fp16", "fp8")),
    )

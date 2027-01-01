# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.model_support import FamilySupport


def describe(metadata):
    if metadata.model_type != "timesformer" or metadata.architectures != (
        "TimesformerForVideoClassification",
    ):
        return None
    return FamilySupport(
        tasks=("video_classification",),
        default_task="video_classification",
        default_precision="fp16",
    )

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Model and Task discovery for the bidirectional AnyFlow family."""

from tensorrt_model_connect.model_support import family_support

describe = family_support(
    pipeline_classes=("AnyFlowPipeline",),
    tasks=("video_text_to_video_edit", "text_to_video"),
    default_task="video_text_to_video_edit",
    default_precision="bf16",
)
